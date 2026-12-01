"""Fiche du modèle (model card), produite automatiquement et écrite simplement.

- À l'entraînement (Kaggle, publish) : fiche de base, jointe au paquet de la version.
- En service (tâche automate) : fiche complète du champion, avec ses résultats sur les tests,
  ses biais, ses temps de réponse. Visible au tableau de bord (onglet Modèles).
"""

GROUPS = {
    "test_internal": "Test interne",
    "test_external": "Test externe (NeuroIMAGE)",
    "controls_external": "Témoins externes (WashU)",
}
MEASURES = {"specificity": "spécificité (témoins bien reconnus)", "sensitivity": "sensibilité (TDAH bien reconnus)"}


def _number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def render(manifest, holdout=None, risks=None, benchmark=None):
    """Fiche en Markdown. Fonction pure : testable, utilisable partout."""
    v = manifest.get("validation") or {}
    lines = [
        f"# Fiche du modèle — version {manifest.get('mlflow_version') or '—'} ({manifest.get('architecture')})",
        "",
        "> Outil d'aide à la recherche. Ce modèle ne pose aucun diagnostic.",
        "",
        "## En bref",
        "",
        "| | |",
        "| --- | --- |",
        "| Rôle | Un score entre 0 et 1 par IRM : ressemblance avec les images de patients TDAH |",
        f"| Architecture | {manifest.get('architecture')} |",
        "| Entrée | IRM préparée, cube de 128 × 128 × 128 |",
        f"| Seuil | {_number(manifest.get('threshold'), 2)} |",
        f"| Version MLflow | {manifest.get('mlflow_version') or '—'} (run {str(manifest.get('mlflow_run') or '—')[:8]}) |",
        "| Choix | Par une règle : meilleure AUC de validation parmi les versions qui passent les seuils |",
        "| Usage prévu | Démonstration et exploration de recherche |",
        "| Usage interdit | Diagnostic, dépistage, toute décision concernant une personne |",
        "",
        "## Validation (sert au choix)",
        "",
        "| AUC | Sensibilité | Spécificité | Exactitude équilibrée |",
        "| --- | --- | --- | --- |",
        f"| {_number(v.get('roc_auc'))} | {_number(v.get('sensitivity'))} | {_number(v.get('specificity'))} | {_number(v.get('balanced_accuracy'))} |",
    ]
    if holdout:
        lines += [
            "",
            "## Tests réservés (jamais utilisés pour choisir)",
            "",
            "| Groupe | Patients | AUC | Sensibilité | Spécificité |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, metrics in holdout.get("groups", {}).items():
            g = metrics.get("global", {})
            lines.append(
                f"| {GROUPS.get(name, name)} | {g.get('sample_count', '—')} | {_number(g.get('roc_auc'))} | "
                f"{_number(g.get('sensitivity'))} | {_number(g.get('specificity'))} |"
            )
    lines += ["", "## Limites et risques", ""]
    findings = (risks or {}).get("bias_findings") or []
    lines += [
        f"- Biais à {f['site']} : {MEASURES.get(f['measure'], f['measure'])} "
        f"= {_number(f['value'])} "
        f"(minimum {_number(f['minimum'], 2)}, {f['patients']} patients)."
        for f in findings
    ]
    lines += [
        "- Peu d'images pour un réseau 3D ; résultats très variables selon l'hôpital.",
        "- Scores non calibrés : 0,9 ne veut pas dire 90 % de chances.",
        "- Une image trop différente de l'entraînement reçoit un score marqué « hors distribution ».",
        "- Pas d'hallucination au sens d'un LLM : le modèle classe, il ne génère pas de texte.",
    ]
    if benchmark:
        p = benchmark.get("profiles", {})
        lines += [
            "",
            "## En service (mesuré sur la machine)",
            "",
            f"- Lot de 4 : {_number(p.get('batch_of_4', {}).get('median_seconds_per_image'), 2)} s par image ; "
            f"temps réel : {_number(p.get('real_time', {}).get('median_seconds_per_image'), 2)} s ; "
            f"edge simulé (1 cœur) : {_number(p.get('edge_simulated', {}).get('median_seconds_per_image'), 2)} s.",
            f"- {benchmark.get('parameters', '—')} paramètres, {benchmark.get('weights_mib', '—')} Mio.",
        ]
    lines += [
        "",
        "## Garde-fous",
        "",
        "- Seuils minimaux avant tout service ; un modèle qui répond toujours la même chose est refusé.",
        "- Mise en service par canary (10 %), puis A/B testing (50 / 50), décision automatique et retour arrière.",
        "- Surveillance : dérive toutes les 5 minutes, rapport Evidently chaque jour, performance sur les patients diagnostiqués.",
        "- Cartes de sensibilité produites automatiquement : elles montrent où le modèle regarde, pas une cause médicale.",
    ]
    return "\n".join(lines) + "\n"
