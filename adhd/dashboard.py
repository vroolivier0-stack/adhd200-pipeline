"""Tableau de bord : suivre le trajet des IRM et la vie du modèle.

Il lit uniquement l'API (/summary). Il n'affiche ni numéro de dossier ni IRM
brute : seulement des compteurs, des empreintes raccourcies et des scores.
"""

import numpy as np
import pandas as pd
import streamlit as st
from adhd.utils import http

REASONS = {
    "ImageFileError": "fichier illisible ou corrompu",
    "ValueError": "contenu non conforme (format, géométrie ou valeurs)",
    "OSError": "fichier illisible",
    "EOFError": "fichier tronqué",
    "BadGzipFile": "archive compressée invalide",
}
ALERTS = {
    "invalid_batch": "lot refusé à la collecte (manifeste, empreinte ou identifiant non conforme)",
    "batch_delay": "lot non terminé dans le délai prévu",
    "failed_job": "tâche en échec après ses relances",
    "drift_or_performance_drop": "dérive des images ou baisse de performance",
    "registry_mismatch": "le modèle servi ne correspond plus à l’étiquette du registre",
    "transfer_refused": "envoi vers Kaggle refusé par le contrôle automatique (RGPD, contrat)",
    "training_submission_failed": "envoi de l’entraînement vers Kaggle en échec",
    "training_timeout": "entraînement Kaggle trop long : considéré en échec",
    "automatic_deploy_refused": "nouvelle version du registre refusée au déploiement : modèle servi conservé",
    "holdout_inputs_missing": "évaluation sur les tests impossible : rapport des tests introuvable",
    "evidently_drift": "rapport Evidently du jour : dérive des images reçues",
    "deployment_strategy_failed": "canary / A/B testing : étape automatique en échec",
    "budget_limit": "entraînement non lancé : quota GPU de la semaine ou budget du mois atteint",
    "bias_risk": "biais : le champion se trompe nettement plus dans un hôpital (voir onglet Explication)",
}
STAGES = {
    "requested": "demandé",
    "submitted": "envoyé à Kaggle",
    "completed": "terminé : nouvelle version au registre",
    "timeout": "délai dépassé",
    "failed": "échec de l’envoi",
}
REASONS = {"initial": "premier modèle (aucun champion)", "retraining": "nouveaux patients diagnostiqués"}
ROLES = (
    ("champion", "Champion (en service)"),
    ("catalog_challenger", "Challenger (inscrit au registre)"),
    ("previous", "Version précédente"),
)


def short(value):
    return str(value)[:8] if value else "—"


def when(value):
    try:
        return pd.to_datetime(value, utc=True).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")
    except Exception:
        return str(value)


def model_name(version, versions):
    info = versions.get(version) or {}
    number = info.get("registry_version")
    label = f"version {number}" if number else short(version)
    return f"{label} · {info['architecture']}" if info.get("architecture") else label


def overlay(anatomy, heat):
    """Superposer la sensibilité (en rouge) sur la coupe du cerveau (en gris)."""
    grey = np.clip(np.asarray(anatomy, dtype=float), 0, 1)
    heat = np.asarray(heat, dtype=float)
    top = np.percentile(heat, 99.5) if heat.size else 0
    heat = np.clip(heat / top, 0, 1) ** 0.5 if top > 0 else np.zeros_like(heat)
    image = np.stack([np.clip(grey + 0.9 * heat, 0, 1), grey * (1 - 0.6 * heat), grey * (1 - 0.6 * heat)], axis=-1)
    image = np.rot90(image)
    return np.kron(image, np.ones((6, 6, 1)))  # agrandissement : 64 points -> 384 pixels


# Accessibilité : un état ne passe jamais par la couleur seule ; une icône et un mot l'accompagnent.
def alerte(text):
    st.error("Alerte : " + text, icon="⚠️")


def ok(text):
    st.success("OK : " + text, icon="✅")


st.set_page_config(page_title="ADHD200 — démonstration", layout="wide")
st.title("ADHD200 — pipeline de recherche")
st.warning("Démonstration technique : les scores ne sont pas des diagnostics médicaux.", icon="ℹ️")
if st.button("Actualiser"):
    st.rerun()
try:
    report = http("/summary")
except Exception:
    alerte("API indisponible : vérifier les services et les journaux.")
    st.stop()

versions = report.get("versions") or {}
deployment = report.get("deployment") or {}
predictions = report.get("predictions") or []
status = {row["status"]: row["n"] for row in report.get("items") or []}
journey, results, lineage, models, supervision, explanation = st.tabs(
    ["Trajet des IRM", "Résultats", "Suivre une image", "Modèles", "Supervision", "Explication"]
)

with journey:
    st.caption(
        "Boîte de réception → collecte → préparation → prédiction → base de données. Lancé par Airflow toutes les 5 minutes."
    )
    a, b, c, d, e = st.columns(5)
    a.metric("Lots reçus", report.get("batch_count", "—"))
    b.metric("Images reçues", sum(status.values()))
    c.metric("Prédites", status.get("predicted", 0))
    d.metric("En quarantaine", status.get("quarantined", 0))
    e.metric("En cours", status.get("received", 0) + status.get("prepared", 0))
    if report.get("sites"):
        st.subheader("Par hôpital")
        table = pd.DataFrame(report["sites"]).pivot_table(
            index="site", columns="status", values="n", aggfunc="sum", fill_value=0
        )
        table = table.rename(
            columns={
                "predicted": "Prédites",
                "quarantined": "En quarantaine",
                "received": "Reçues",
                "prepared": "Préparées",
            }
        )
        table.index.name = "Hôpital"
        st.dataframe(table.reset_index(), hide_index=True)
    if report.get("batches"):
        st.subheader("Derniers lots")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Lot": short(row["id"]),
                        "Reçu le": when(row["created_at"]),
                        "Hôpital": row.get("site") or "—",
                        "Images": row["images"],
                        "Prédites": row["predicted"],
                        "En quarantaine": row["quarantined"],
                        "État": {"complete": "terminé", "received": "en cours"}.get(row["status"], row["status"]),
                        "Arrivée simulée": "oui" if row.get("simulation") == "true" else "non",
                    }
                    for row in report["batches"]
                ]
            ),
            hide_index=True,
        )
    st.subheader("Fichiers écartés (quarantaine)")
    if report.get("quarantine"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Fichier": short(row["id"]),
                        "Lot": short(row["batch_id"]),
                        "Reçu le": when(row["created_at"]),
                        "Hôpital": row["site"],
                        "Motif": REASONS.get(row["reason"], row["reason"] or "non précisé"),
                    }
                    for row in report["quarantine"]
                ]
            ),
            hide_index=True,
        )
        st.caption("Un fichier écarté ne bloque pas les autres images de son lot.")
    else:
        st.info("Aucun fichier en quarantaine.")
    st.caption("Arrivées simulées à partir d’IRM réelles. Brown : diagnostics inconnus. Aucune performance inventée.")

with results:
    if predictions:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Date": when(row["created_at"]),
                        "Hôpital": row["site"],
                        "Image": short(row["item_id"]),
                        "Score": round(row["score"], 3),
                        "Position": "au-dessus du seuil"
                        if row["score"] >= ((versions.get(row["version"]) or {}).get("threshold") or 0.5)
                        else "sous le seuil",
                        "Modèle": model_name(row["version"], versions),
                        "Parcours": {"champion": "champion", "canary": "challenger (essai progressif)"}.get(
                            row["route"], row["route"]
                        ),
                        "Fiabilité": "hors distribution : score peu fiable"
                        if row.get("out_of_distribution")
                        else "image comparable à l’entraînement",
                    }
                    for row in predictions
                ]
            ),
            hide_index=True,
        )
        flagged = sum(1 for row in predictions if row.get("out_of_distribution"))
        st.caption(
            f"{flagged} prédiction(s) marquée(s) « hors distribution » : le modèle répond toujours, "
            "mais ces images diffèrent trop de celles de l’entraînement (garde-fou automatique)."
        )
        st.subheader("Répartition des scores")
        scores = pd.Series([row["score"] for row in predictions])
        bins = pd.cut(scores, bins=[i / 10 for i in range(11)], include_lowest=True).value_counts().sort_index()
        st.bar_chart(
            pd.DataFrame(
                {"Nombre d’images": bins.values}, index=[f"{i / 10:.1f} à {(i + 1) / 10:.1f}" for i in range(10)]
            )
        )
        st.caption(
            "Score entre 0 et 1. Des scores très tranchés sur un hôpital jamais vu signalent un modèle trop sûr de lui, pas une certitude."
        )
    else:
        st.info("Aucune prédiction pour l’instant.")

with lineage:
    st.caption("Retrouver l’origine d’un résultat : du fichier reçu jusqu’au score.")
    if predictions:
        labels = [f"{short(row['item_id'])} · {row['site']} · {when(row['created_at'])}" for row in predictions]
        row = predictions[labels.index(st.selectbox("Image", labels))]
        st.dataframe(
            pd.DataFrame(
                [
                    ("1. Lot d’arrivée", short(row.get("batch_id"))),
                    ("2. Fichier d’origine (empreinte)", short(row["item_id"])),
                    ("3. Patient (code brouillé)", short(row.get("subject"))),
                    ("4. Recette de préparation (version)", short(row.get("recipe"))),
                    ("5. Volume préparé (empreinte)", short(row.get("prepared_sha"))),
                    ("6. Modèle", model_name(row["version"], versions)),
                    ("7. Score", f"{row['score']:.3f}"),
                    ("8. Enregistré le", when(row["created_at"])),
                ],
                columns=["Étape", "Valeur"],
            ),
            hide_index=True,
        )
        st.caption("Les empreintes sont raccourcies à 8 caractères. Aucun numéro de dossier n’est conservé en base.")
    else:
        st.info("Aucune prédiction pour l’instant.")

with models:
    rows = []
    for key, label in ROLES:
        version = deployment.get(key)
        if not version:
            continue
        info = versions.get(version) or {}
        auc = info.get("validation_roc_auc")
        rows.append(
            {
                "Rôle": label,
                "Version du registre": info.get("registry_version") or "—",
                "Architecture": info.get("architecture") or "—",
                "AUC de validation": round(auc, 3) if isinstance(auc, (int, float)) else "—",
                "Seuil": info.get("threshold", "—"),
                "Empreinte": short(version),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Aucun modèle déployé.")
    fraction = float(deployment.get("fraction") or 0)
    if deployment.get("challenger"):
        phase = {"canary": "canary (sécurité)", "ab": "A/B testing (qualité)"}.get(deployment.get("phase"), "canary")
        st.write(f"Stratégie en cours : **{phase}** — **{fraction:.0%}** des IRM sont confiées au challenger.")
    else:
        st.write("Stratégie : aucun challenger en essai actuellement (0 %).")
    st.caption(
        "Automatique : un nouveau challenger choisi par la règle reçoit 10 % des IRM (canary : erreurs, lenteur). "
        "Sans problème, le partage passe à 50 / 50 (A/B testing : AUC sur les patients diagnostiqués de chaque groupe). "
        "Le meilleur est gardé ; sinon retour arrière. Chaque version n’est essayée qu’une fois."
    )
    strategy = ((report.get("automation") or {}).get("body") or {}).get("strategy") or {}
    if strategy.get("safety") or strategy.get("quality"):
        safety, quality = strategy.get("safety") or {}, strategy.get("quality") or {}
        rows = [
            {"Mesure": "Images confiées au challenger", "Valeur": safety.get("images", "—")},
            {
                "Mesure": "Part d’erreurs",
                "Valeur": f"{safety['error_fraction']:.0%}" if "error_fraction" in safety else "—",
            },
            {
                "Mesure": "Temps de réponse p95 (s)",
                "Valeur": round(safety["p95_seconds"], 2) if "p95_seconds" in safety else "—",
            },
        ]
        if quality:
            counts = quality.get("counts", {})
            rows += [
                {
                    "Mesure": "Patients diagnostiqués (témoins / ADHD) — champion",
                    "Valeur": f"{counts.get('champion', {}).get('0', 0)} / {counts.get('champion', {}).get('1', 0)}",
                },
                {
                    "Mesure": "Patients diagnostiqués (témoins / ADHD) — challenger",
                    "Valeur": f"{counts.get('challenger', {}).get('0', 0)} / {counts.get('challenger', {}).get('1', 0)}",
                },
            ]
            if quality.get("status") == "measured":
                rows += [
                    {"Mesure": "AUC du champion (A/B)", "Valeur": round(quality["champion_auc"], 3)},
                    {"Mesure": "AUC du challenger (A/B)", "Valeur": round(quality["challenger_auc"], 3)},
                ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if strategy.get("decision"):
            st.caption(
                "Dernière décision automatique : "
                + strategy["decision"].get("reason", strategy["decision"].get("action", ""))
            )
    if deployment.get("registry_checked_at"):
        checked = report.get("automation")
        st.caption(
            f"Étiquettes du registre MLflow (DagsHub) appliquées le {when(deployment['registry_checked_at'])}"
            + (f" ; registre revérifié le {when(checked['created_at'])} (tâche automate)." if checked else ".")
        )
    if report.get("deployments"):
        st.subheader("Journal des changements de modèle")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Date": when(row["created_at"]),
                        "Champion": model_name(row["body"].get("champion"), versions)
                        if row["body"].get("champion")
                        else "—",
                        "Challenger actif": model_name(row["body"].get("challenger"), versions)
                        if row["body"].get("challenger")
                        else "aucun",
                        "Part du challenger": f"{float(row['body'].get('fraction') or 0):.0%}",
                        "Origine": "étiquettes du registre"
                        if row["body"].get("source") == "registry_aliases"
                        else "action locale",
                        "Motif": row["body"].get("reason") or "—",
                    }
                    for row in report["deployments"]
                ]
            ),
            hide_index=True,
        )
    st.caption("Champion et challenger sont de véritables versions entraînées. Aucun modèle n’est créé au démarrage.")
    with st.expander("Fiche du modèle en service (produite automatiquement)"):
        try:
            st.markdown(http("/model-card")["markdown"])
        except Exception:
            st.info("Fiche en cours de production : elle se crée seule dès qu’un champion est servi.")
    st.subheader("Architecture de déploiement : mesures automatiques")
    st.caption(
        "Choix : traitement par lots (Airflow, toutes les 5 minutes, paquets de 4) sur la machine de l’hôpital ; "
        "réponse à la demande disponible (/predict, /explain). Edge écarté : surveillance, canary et réentraînement "
        "doivent rester centralisés. Mesures refaites seules pour chaque nouveau champion."
    )
    bench = report.get("benchmark")
    if bench:
        names = {
            "cold_start": "à froid (modèle rechargé à chaque appel)",
            "real_time": "temps réel (1 image, modèle en mémoire)",
            "batch_of_4": "lot (4 images par appel) — mode choisi",
            "edge_simulated": "edge simulé (1 seul cœur)",
        }
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Mode": names.get(key, key),
                        "Cœurs": value["threads"],
                        "Images par appel": value["images_per_call"],
                        "Temps médian par image (s)": round(value["median_seconds_per_image"], 3),
                        "Temps p95 par image (s)": round(value["p95_seconds_per_image"], 3),
                    }
                    for key, value in bench["profiles"].items()
                ]
            ),
            hide_index=True,
        )
        parameters = f"{bench['parameters']:,}".replace(",", " ")
        st.caption(
            f"Modèle {bench['architecture']} : {parameters} paramètres, {bench['weights_mib']} Mio ; "
            f"mesuré le {when(bench['measured_at'])} sur {bench['machine']['cpu_count']} cœurs. {bench['limit']}"
        )
    else:
        st.info("Mesure en attente : elle se lance seule dès qu’un champion est servi et qu’une IRM préparée existe.")
    if report.get("serving_latency"):
        st.write("Temps de réponse réels de l’API (production, par appel) :")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Route": {"champion": "champion", "canary": "challenger (essai progressif)"}.get(
                            row["route"], row["route"]
                        ),
                        "Appels": row["calls"],
                        "Médiane (s)": round(row["median"], 3),
                        "p95 (s)": round(row["p95"], 3),
                    }
                    for row in report["serving_latency"]
                ]
            ),
            hide_index=True,
        )
    st.subheader("Cycle de vie automatique")
    st.caption(
        "Toutes les 5 minutes : la tâche automate (Airflow) suit les entraînements et déploie les étiquettes MLflow ; "
        "monitor lance un réentraînement dès que assez de nouveaux patients diagnostiqués sont arrivés. Aucune décision humaine."
    )
    last_monitoring = (report.get("monitoring") or {}).get("body") or {}
    new_labeled = last_monitoring.get("new_labeled_subjects")
    a, b = st.columns(2)
    a.metric(
        "Nouveaux patients diagnostiqués",
        "—" if new_labeled is None else new_labeled,
        help=f"Un réentraînement est lancé tous les {report.get('minimum_new_training_subjects')} nouveaux patients diagnostiqués.",
    )
    automation = report.get("automation")
    b.metric(
        "Dernier passage de la tâche automate",
        when(automation["created_at"]) if automation else "—",
        (automation["body"].get("status") if automation else None),
    )
    if report.get("trainings"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Date": when(row["created_at"]),
                        "Étape": STAGES.get(row["body"].get("stage"), row["body"].get("stage")),
                        "Motif": REASONS.get(row["body"].get("reason"), "—"),
                        "Patients": row["body"].get("subjects") or "—",
                        "Lot": short(row["body"].get("identifier")),
                    }
                    for row in report["trainings"]
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("Aucun entraînement demandé pour l’instant.")

with supervision:
    st.subheader("Alertes")
    if report.get("alerts"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Date": when(row["created_at"]),
                        "Alerte": ALERTS.get(row["body"].get("code"), row["body"].get("code")),
                        "Objet": short(row["body"].get("batch") or row["body"].get("job") or ""),
                    }
                    for row in report["alerts"]
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("Aucune alerte.")
    st.subheader("Dernier contrôle de dérive")
    last = report.get("monitoring")
    if last:
        body = last["body"]
        minimum = report.get("monitoring_minimum_subjects")
        if body.get("input_drift") is None:
            st.info(
                f"Contrôle du {when(last['created_at'])} : {body.get('subjects', 0)} patient(s) comparé(s). "
                f"Pas assez pour conclure (minimum : {minimum})."
            )
        elif body["input_drift"]:
            alerte(f"Contrôle du {when(last['created_at'])} : les images reçues diffèrent de celles de l’entraînement.")
        else:
            ok(
                f"Contrôle du {when(last['created_at'])} : pas de dérive détectée sur {body.get('subjects')} patient(s)."
            )
        performance = (body.get("performance") or {}).get("global") or {}
        if performance.get("roc_auc") is not None:
            auc, reference = performance["roc_auc"], body.get("validation_auc")
            text = (
                f"Performance du champion sur {body.get('labeled_subjects', '—')} patient(s) diagnostiqué(s) : "
                f"AUC {auc:.3f} (validation : {reference:.3f})."
            )
            (alerte if reference is not None and auc < reference - 0.10 else ok)(text)
        else:
            st.info("Performance : pas encore assez de patients diagnostiqués (5 témoins et 5 ADHD minimum).")
        if body.get("limit"):
            st.caption(body["limit"])
    else:
        st.info("Aucun contrôle enregistré.")
    st.subheader("Rapport de dérive Evidently")
    evidently = report.get("evidently")
    if evidently:
        text = (
            f"Rapport du {when(evidently['created_at'])} ({evidently['tool']}) : "
            f"{evidently['drifted_columns']} mesure(s) sur {len(evidently['columns'])} en dérive, "
            f"en comparant {evidently['current_images']} images reçues à {evidently['reference_images']} images d’entraînement."
        )
        (alerte if evidently["drift_detected"] else ok)(text)
        st.caption(
            "Images reçues par hôpital : "
            + ", ".join(f"{k} {v}" for k, v in evidently["current_by_hospital"].items())
            + f". Fichier : reports/compact/evidently/{evidently['html']}. "
            + evidently["limit"]
        )
    else:
        st.info(
            "Aucun rapport Evidently pour l’instant : il est produit automatiquement une fois par jour (au moins 5 images reçues)."
        )
    costs = report.get("costs")
    if costs:
        st.subheader("Durées mesurées et coûts estimés")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Tâche": row["task"],
                        "Exécutions": row["runs"],
                        "Durée totale (s)": row["seconds_total"],
                        "Durée moyenne (s)": row["seconds_mean"],
                        "Mémoire max (Mio)": row["peak_memory_mib"],
                    }
                    for row in costs["tasks"]
                ]
            ),
            hide_index=True,
        )
        a, b, c, d = st.columns(4)
        a.metric("Calcul local", f"{costs['compute_hours']} h")
        b.metric("Coût local estimé", f"{costs['local_cost_eur']} €")
        c.metric("Équivalent cloud", f"{costs['cloud_cpu_equivalent_eur']} €")
        d.metric("CO2 estimé", f"{costs['local_co2_g']} g")
        st.caption(
            f"Entraînement : {costs['training_gpu_hours']} h de carte graphique (équivalent cloud {costs['training_cloud_equivalent_eur']} €). "
            "Durées mesurées par le pipeline ; tarifs = hypothèses réglables dans configs/service.yaml."
        )
        pilot = costs.get("pilotage")
        if pilot:
            st.write("Pilotage automatique, vérifié avant chaque entraînement :")
            e, f = st.columns(2)
            e.metric("GPU Kaggle cette semaine", f"{pilot['gpu_hours_week']} h / {pilot['gpu_quota_hours_week']} h")
            f.metric(
                "Entraînements du mois (équivalent cloud)", f"{pilot['month_eur']} € / {pilot['monthly_budget_eur']} €"
            )
            st.caption(
                "Au-delà, l’entraînement n’est pas lancé et une alerte apparaît. Un rapport complet (stockage compris) est écrit chaque jour."
            )

with explanation:
    st.caption(
        "Quelles zones de l’image ont le plus pesé dans le score ? "
        "En rouge vif (les zones les plus claires) : les plus influentes ; chaque vue porte son nom sous l’image."
    )
    try:
        automatic = http("/explanations")
    except Exception:
        automatic = {}
    risks = (automatic or {}).get("risks")
    st.subheader("Risques du champion (contrôlés automatiquement)")
    if risks:
        if risks["bias_findings"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Groupe de test": f["group"],
                            "Hôpital": f["site"],
                            "Mesure": {
                                "specificity": "spécificité (témoins bien reconnus)",
                                "sensitivity": "sensibilité (ADHD bien reconnus)",
                            }[f["measure"]],
                            "Valeur": f["value"],
                            "Minimum": f["minimum"],
                            "Patients": f["patients"],
                        }
                        for f in risks["bias_findings"]
                    ]
                ),
                hide_index=True,
            )
        else:
            ok("Aucun biais marqué par hôpital sur les tests réservés.")
        st.caption(
            f"Garde-fou : {risks['out_of_distribution_guard']}. Hallucinations : {risks['hallucinations']}. Usage : {risks['usage']}."
        )
    else:
        st.info(
            "Fiche de risques en attente : elle est produite seule pour chaque champion (tests réservés, biais par hôpital)."
        )
    stored = ((automatic or {}).get("explanations") or {}).get("items") or []
    if stored:
        st.subheader("Explication automatique du champion")
        first = stored[0]
        for column, name, anatomy, heat in zip(
            st.columns(3), ("Vue de côté", "Vue de face", "Vue de dessus"), first["anatomy"], first["heat"]
        ):
            column.image(overlay(anatomy, heat), caption=name, clamp=True)
        st.caption(
            f"Produite automatiquement pour {len(stored)} image(s) dès la mise en service du champion. {first['limit']}"
        )
    st.subheader("Explication à la demande")
    ids = list(dict.fromkeys(row["item_id"] for row in predictions))
    if ids:
        labels = {f"{short(i)} · {next(r['site'] for r in predictions if r['item_id'] == i)}": i for i in ids}
        selected = labels[st.selectbox("Volume préparé", list(labels))]
        if st.button("Calculer la sensibilité"):
            try:
                result = http("/explain", {"ids": [selected]})
                names = ("Vue de côté", "Vue de face", "Vue de dessus")
                if result.get("anatomy") and result.get("heat"):
                    for column, name, anatomy, heat in zip(st.columns(3), names, result["anatomy"], result["heat"]):
                        column.image(overlay(anatomy, heat), caption=name, clamp=True)
                else:  # ancienne API : carte seule, agrandie
                    for column, name, plane in zip(st.columns(3), names, result["planes"]):
                        column.image(
                            np.kron(np.asarray(plane, dtype=float) ** 0.5, np.ones((12, 12))), caption=name, clamp=True
                        )
                st.caption(result["limit"])
            except Exception:
                alerte("Explication indisponible. Consulter les journaux.")
    else:
        st.info("Une prédiction réelle est nécessaire pour afficher une explication.")
