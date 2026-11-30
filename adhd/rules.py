"""Règles automatiques du cycle de vie des modèles, sans accès réseau ni base.

Ces fonctions décident ; elles n'agissent pas. Elles sont testées seules
(tests/test_automation.py) et réutilisées par l'API, l'automatisation et Kaggle.
"""
import hashlib
import math

RESERVE_SEED = "adhd200-retraining-reserve-v1"
TRAINING_SITES = {"KKI", "NYU", "OHSU", "PEK", "Pittsburgh"}


def validate_candidate(metrics, policy):
    """Seuils minimaux d'une version (validation) avant tout service."""
    for name in ("roc_auc", "balanced_accuracy"):
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Mesure de validation absente ou invalide")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Mesure de validation non finie ou hors limites")
    if (metrics["roc_auc"] < policy["minimum_auc"]
        or metrics["balanced_accuracy"] < policy["minimum_balanced_accuracy"]):
        raise ValueError("Validation insuffisante")
    confusion = metrics.get("confusion", {})
    keys = ("true_negatives", "false_positives",
            "false_negatives", "true_positives")
    counts = [confusion.get(key) for key in keys]
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError("Matrice de confusion invalide")
    tn, fp, fn, tp = counts
    if tn + fp == 0 or fn + tp == 0:
        raise ValueError("Deux classes réelles requises pour la validation")
    if tp + fp == 0 or tn + fn == 0:
        raise ValueError("Toutes les prédictions appartiennent à la même classe")


def choose_version(candidates, policy):
    """Choisir, sans intervention humaine, la version à étiqueter.

    candidates : [{'version': '5', 'validation': {...}}, ...]
    Règle : parmi les versions qui passent les seuils, la meilleure ROC-AUC
    de validation (puis la meilleure exactitude équilibrée, puis la plus
    ancienne). Les tests ne servent jamais à ce choix.
    """
    eligible = []
    for candidate in candidates:
        try:
            validate_candidate(candidate["validation"], policy)
        except ValueError:
            continue
        eligible.append(candidate)
    if not eligible:
        return None
    return max(eligible, key=lambda c: (c["validation"]["roc_auc"],
                                        c["validation"]["balanced_accuracy"],
                                        -int(c["version"])))


def alias_for_new_version(aliases):
    """Le premier modèle devient champion ; les suivants deviennent challenger."""
    return "challenger" if aliases.get("champion") else "champion"


def training_decision(history, identifier, now, policy):
    """Faut-il lancer un entraînement ? Retourne 'submit' ou la raison du refus.

    history : événements 'training' [{'stage', 'identifier', 'at'}], 'at' en secondes.
    - jamais deux fois la même demande (même lot de nouveaux patients) ;
    - jamais pendant qu'un entraînement est en cours (délai maximal compris) ;
    - au plus N demandes sur sept jours (quota GPU Kaggle).
    """
    requested = [h for h in history if h.get("stage") == "requested"]
    if any(h.get("identifier") == identifier for h in requested):
        return "already_requested"
    finished = {h.get("identifier") for h in history
                if h.get("stage") in ("completed", "timeout", "failed")}
    timeout = policy["training_timeout_hours"] * 3600
    if any(h.get("identifier") not in finished and now - h["at"] < timeout
           for h in requested):
        return "training_in_progress"
    recent = [h for h in requested if now - h["at"] < 7 * 86400]
    if len(recent) >= policy["maximum_trainings_per_week"]:
        return "weekly_limit"
    return "submit"


def retraining_due(new_subjects, last_requested_subjects, policy):
    """Assez de nouveaux patients diagnostiqués depuis la dernière demande ?"""
    return new_subjects - last_requested_subjects >= policy["minimum_new_training_subjects"]


def select_reserve(records, size):
    """Réserve de réentraînement : une part du test interne, tirée de façon stable.

    La proportion témoins/ADHD du test interne est conservée. Ces patients
    jouent le rôle de « nouveaux patients diagnostiqués » envoyés par les
    hôpitaux ; ils sont ensuite exclus de l'évaluation sur les tests.
    """
    pool = [r for r in records if r["split"] == "test_internal"]
    groups = {0: [], 1: []}
    for record in pool:
        groups[int(record["target_binary"])].append(record)
    if not pool or size > len(pool):
        raise ValueError("Réserve impossible : test interne insuffisant")
    adhd = round(size * len(groups[1]) / len(pool))
    order = lambda r: hashlib.sha256((RESERVE_SEED + r["pseudo_id"]).encode()).hexdigest()
    chosen = sorted(groups[0], key=order)[:size - adhd] + sorted(groups[1], key=order)[:adhd]
    return sorted(chosen, key=order)


def compare_packages(base_rows, base_info, new_rows, new_info):
    """Contrôle RGPD et contrat : le nouveau paquet garde les propriétés du paquet revu.

    Retourne la liste des problèmes (vide = conforme).
    """
    problems = []
    base = {r["image_id"]: r for r in base_rows}
    new = {r["image_id"]: r for r in new_rows}
    if any(new.get(identifier) != row for identifier, row in base.items()):
        problems.append("ancienne_image_modifiee_ou_absente")
    added = [row for identifier, row in new.items() if identifier not in base]
    if not added:
        problems.append("aucune_nouvelle_image")
    if any(row["split"] != "train" for row in added):
        problems.append("validation_modifiee")
    if any(row["site"] not in TRAINING_SITES for row in added):
        problems.append("hopital_non_autorise")
    if new_info.get("preprocessing") != base_info.get("preprocessing"):
        problems.append("recette_differente")
    if (new_info.get("compatibility", {}).get("recipe_hash")
            != base_info.get("compatibility", {}).get("recipe_hash")):
        problems.append("contrat_de_preparation_different")
    if new_info.get("contains_test_data") is not False:
        problems.append("donnees_de_test")
    return sorted(set(problems))


def training_progress(history, latest_registry_version, now, policy):
    """Repérer les entraînements terminés (nouvelle version au registre) ou trop longs."""
    finished = {h.get("identifier") for h in history
                if h.get("stage") in ("completed", "timeout", "failed")}
    updates = []
    for h in history:
        if h.get("stage") != "requested" or h.get("identifier") in finished:
            continue
        if latest_registry_version > int(h.get("registry_max_version") or 0):
            updates.append((h["identifier"], "completed"))
        elif now - h["at"] >= policy["training_timeout_hours"] * 3600:
            updates.append((h["identifier"], "timeout"))
    return updates


def latency_summary(durations, images_per_call):
    """Temps par image (médiane et 95e centile) à partir des durées d'appels mesurées."""
    import numpy as np
    if not durations or images_per_call < 1:
        raise ValueError("Mesures absentes")
    per_image = np.asarray(durations, dtype=float) / images_per_call
    return {"calls": len(durations), "images_per_call": images_per_call,
            "median_seconds_per_image": float(np.median(per_image)),
            "p95_seconds_per_image": float(np.percentile(per_image, 95))}


def benchmark_needed(latest, champion):
    """Mesurer le modèle servi une fois, puis à chaque nouveau champion."""
    return bool(champion) and (not latest or latest.get("version") != champion)
