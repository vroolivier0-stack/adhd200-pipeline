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
    if metrics["roc_auc"] < policy["minimum_auc"] or metrics["balanced_accuracy"] < policy["minimum_balanced_accuracy"]:
        raise ValueError("Validation insuffisante")
    confusion = metrics.get("confusion", {})
    keys = ("true_negatives", "false_positives", "false_negatives", "true_positives")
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
    return max(
        eligible, key=lambda c: (c["validation"]["roc_auc"], c["validation"]["balanced_accuracy"], -int(c["version"]))
    )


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
    finished = {h.get("identifier") for h in history if h.get("stage") in ("completed", "timeout", "failed")}
    timeout = policy["training_timeout_hours"] * 3600
    if any(h.get("identifier") not in finished and now - h["at"] < timeout for h in requested):
        return "training_in_progress"
    recent = [h for h in requested if now - h["at"] < 7 * 86400]
    if len(recent) >= policy["maximum_trainings_per_week"]:
        return "weekly_limit"
    return "submit"


def retraining_due(new_subjects, last_requested_subjects, policy, problem=False):
    """Réentraîner ? Deux déclencheurs (consigne du Final Project) :
    - de nouvelles données : 20 nouveaux patients diagnostiqués depuis la dernière demande ;
    - une dérive ou une baisse de performance détectée : le seuil descend à 10, pour réagir plus tôt.
    Jamais sans nouveaux patients diagnostiqués : on ne réentraîne pas sur les mêmes données."""
    minimum = (
        policy.get("minimum_new_training_subjects_on_alert", policy["minimum_new_training_subjects"])
        if problem
        else policy["minimum_new_training_subjects"]
    )
    return new_subjects - last_requested_subjects >= minimum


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

    def order(r):
        return hashlib.sha256((RESERVE_SEED + r["pseudo_id"]).encode()).hexdigest()

    chosen = sorted(groups[0], key=order)[: size - adhd] + sorted(groups[1], key=order)[:adhd]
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
    if new_info.get("compatibility", {}).get("recipe_hash") != base_info.get("compatibility", {}).get("recipe_hash"):
        problems.append("contrat_de_preparation_different")
    if new_info.get("contains_test_data") is not False:
        problems.append("donnees_de_test")
    return sorted(set(problems))


def learned_subjects(history, trained_hashes):
    """Nombre de patients diagnostiqués déjà appris par un réentraînement réussi.

    Une demande ne compte que si une version du registre a été entraînée sur le paquet envoyé
    (même empreinte du dataset.csv). Registre illisible (None) : ancien comptage, par prudence."""
    requests = [h for h in history if h.get("stage") == "requested" and h.get("reason") == "retraining"]
    if trained_hashes is None:
        return max((h.get("subjects", 0) for h in requests), default=0)
    sent = {h.get("identifier"): h.get("package_csv_sha256") for h in history if h.get("stage") == "submitted"}
    learned = [h.get("subjects", 0) for h in requests if sent.get(h.get("identifier")) in trained_hashes]
    return max(learned, default=0)


def trained_on_sent_package(history, trained_on):
    """Le challenger a-t-il été entraîné sur le dernier paquet envoyé à Kaggle ? (empreinte du dataset.csv)"""
    sent = [
        h.get("package_csv_sha256") for h in history if h.get("stage") == "submitted" and h.get("package_csv_sha256")
    ]
    if not sent:
        return True  # aucun envoi automatique enregistré (premier modèle du bloc 3) : rien à comparer
    return trained_on == sent[-1]


def training_progress(history, latest_registry_version, now, policy):
    """Repérer les entraînements terminés (nouvelle version au registre) ou trop longs."""
    finished = {h.get("identifier") for h in history if h.get("stage") in ("completed", "timeout", "failed")}
    updates = []
    for h in history:
        if h.get("stage") != "requested" or h.get("identifier") in finished:
            continue
        if latest_registry_version > int(h.get("registry_max_version") or 0):
            updates.append((h["identifier"], "completed"))
        elif now - h["at"] >= policy["training_timeout_hours"] * 3600:
            updates.append((h["identifier"], "timeout"))
    return updates


def kaggle_retry_due(history, identifier, now, status, policy):
    """Relancer le notebook Kaggle ? Oui s'il s'est arrêté en erreur (par exemple sur le garde-fou du paquet :
    Kaggle peut encore servir l'ancienne version du dataset), après un délai, et un nombre limité de fois."""
    if "error" not in (status or "").lower():
        return False
    if any(h.get("identifier") == identifier and h.get("stage") in ("completed", "timeout") for h in history):
        return False
    pushes = [
        h for h in history if h.get("identifier") == identifier and h.get("stage") in ("submitted", "resubmitted")
    ]
    if not pushes or sum(h.get("stage") == "resubmitted" for h in pushes) >= policy["kaggle_max_relaunches"]:
        return False
    return now - max(h["at"] for h in pushes) >= policy["kaggle_relaunch_delay_minutes"] * 60


def latency_summary(durations, images_per_call):
    """Temps par image (médiane et 95e centile) à partir des durées d'appels mesurées."""
    import numpy as np

    if not durations or images_per_call < 1:
        raise ValueError("Mesures absentes")
    per_image = np.asarray(durations, dtype=float) / images_per_call
    return {
        "calls": len(durations),
        "images_per_call": images_per_call,
        "median_seconds_per_image": float(np.median(per_image)),
        "p95_seconds_per_image": float(np.percentile(per_image, 95)),
    }


def benchmark_needed(latest, champion):
    """Mesurer le modèle servi une fois, puis à chaque nouveau champion."""
    return bool(champion) and (not latest or latest.get("version") != champion)


# ---------- Stratégies de déploiement : canary (sécurité) puis A/B testing (qualité) ----------


def roc_auc(targets, scores):
    """ROC-AUC (probabilité qu'un patient ADHD ait un score plus haut qu'un témoin)."""
    import numpy as np

    t = np.asarray(targets)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[t == 1], s[t == 0]
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def canary_safety(calls, policy):
    """Canary : le nouveau modèle casse-t-il quelque chose ? (erreurs, lenteur)"""
    import numpy as np

    images = sum(int(c.get("images", 1)) for c in calls)
    result = {"images": images, "calls": len(calls)}
    if not calls or images < policy["minimum_canary_images"]:
        return {**result, "status": "wait"}
    errors = sum(not c["success"] for c in calls) / len(calls)
    p95 = float(np.percentile([c["seconds"] for c in calls], 95))
    refused = errors > policy["maximum_error_fraction"] or p95 > policy["maximum_p95_seconds"]
    return {**result, "error_fraction": errors, "p95_seconds": p95, "status": "refuse" if refused else "pass"}


def ab_quality(arms, policy):
    """A/B testing : lequel des deux est meilleur, sur des patients diagnostiqués partagés à égalité ?

    arms : {'champion': [(cible, score), ...], 'challenger': [...]}, chaque patient ne voit qu'une version.
    """
    counts = {arm: {str(c): sum(1 for t, _ in rows if t == c) for c in (0, 1)} for arm, rows in arms.items()}
    if any(
        counts[arm][c] < policy["ab_minimum_labeled_each_class"]
        for arm in ("champion", "challenger")
        for c in ("0", "1")
    ):
        return {"status": "wait", "counts": counts}
    auc = {arm: roc_auc([t for t, _ in rows], [s for _, s in rows]) for arm, rows in arms.items()}
    return {
        "status": "measured",
        "counts": counts,
        "champion_auc": auc["champion"],
        "challenger_auc": auc["challenger"],
        "winner": "challenger" if auc["challenger"] >= auc["champion"] else "champion",
    }


def strategy_action(phase, safety, quality, elapsed_hours, validation, policy):
    """Décision automatique, étape par étape : canary → A/B → promotion ou retour arrière."""
    if safety["status"] == "refuse":
        return {"action": "rollback", "reason": "sécurité : erreurs ou lenteur du challenger"}
    if phase == "canary":
        if safety["status"] == "pass":
            return {"action": "start_ab", "reason": "canary sans erreur ni lenteur : passage à l'A/B testing"}
        return {"action": "wait", "reason": "canary : pas encore assez d'images confiées au challenger"}
    if safety["status"] != "pass":
        return {"action": "wait", "reason": "A/B : sécurité en cours de mesure"}
    if quality and quality["status"] == "measured":
        if quality["winner"] == "challenger":
            return {"action": "promote", "reason": "A/B : le challenger fait au moins aussi bien que le champion"}
        return {"action": "rollback", "reason": "A/B : le champion reste meilleur"}
    if elapsed_hours >= policy["ab_maximum_hours"]:
        if validation["challenger"] >= validation["champion"]:
            return {"action": "promote", "reason": "repli après délai : AUC de validation du challenger au moins égale"}
        return {"action": "rollback", "reason": "repli après délai : AUC de validation du challenger inférieure"}
    return {"action": "wait", "reason": "A/B : pas encore assez de patients diagnostiqués dans chaque groupe"}


def canary_should_start(state):
    """Démarrer un canary : un challenger choisi par la règle, jamais encore décidé, rien en cours."""
    candidate = state.get("catalog_challenger")
    return bool(
        candidate
        and not state.get("challenger")
        and state.get("catalog_challenger_selected")
        and candidate not in state.get("decided", [])
        and candidate != state.get("champion")
    )


# ---------- FinOps : piloter les coûts avant de dépenser ----------


def training_spend(history, now, rates):
    """GPU consommé cette semaine et dépense du mois (équivalent cloud), d'après les entraînements envoyés."""
    from datetime import datetime, timezone

    sent = [h for h in history if h.get("stage") == "submitted"]
    per = float(rates["gpu_hours_per_training"])
    month = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m")
    week_hours = per * sum(1 for h in sent if now - h["at"] < 7 * 86400)
    month_count = sum(1 for h in sent if datetime.fromtimestamp(h["at"], timezone.utc).strftime("%Y-%m") == month)
    return {
        "trainings_sent": len(sent),
        "gpu_hours_week": week_hours,
        "gpu_quota_hours_week": float(rates["kaggle_gpu_quota_hours_per_week"]),
        "month_eur": round(month_count * per * rates["cloud_gpu_eur_per_hour"], 2),
        "monthly_budget_eur": float(rates["monthly_budget_eur"]),
    }


def budget_decision(spend, rates):
    """Refuser un entraînement qui dépasserait le quota GPU de la semaine ou le budget du mois."""
    per = float(rates["gpu_hours_per_training"])
    if spend["gpu_hours_week"] + per > spend["gpu_quota_hours_week"]:
        return "gpu_quota"
    if spend["month_eur"] + per * rates["cloud_gpu_eur_per_hour"] > spend["monthly_budget_eur"]:
        return "monthly_budget"
    return "ok"


# ---------- Hors distribution ----------


def out_of_distribution(features, reference, threshold):
    """Équivalent des « hallucinations » pour ce modèle : il donne toujours un score, même pour
    une image très différente de l'entraînement. On marque alors la réponse comme hors distribution."""
    import numpy as np

    values = np.asarray([float(features[k]) for k in reference["keys"]])
    z = np.abs(values - np.asarray(reference["mean"])) / np.maximum(np.asarray(reference["std"]), 1e-4)
    return bool(np.any(z > threshold)), float(z.max())
