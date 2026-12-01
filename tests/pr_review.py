"""Relecture automatique d'une pull request (robot, pas une personne).

Lit la liste des fichiers modifiés et produit un commentaire : quel rôle doit relire
(d'après .github/CODEOWNERS) et quels points de vigilance s'appliquent. Publié par le
workflow .github/workflows/review.yml. Il informe ; il ne bloque rien (la porte qualité
et les tests, eux, bloquent).
"""

import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WATCH = (
    (("configs/service.yaml",), "Seuils de service modifiés : justifier chaque valeur dans la pull request."),
    (
        ("configs/pipeline.yaml", "adhd/data.py"),
        "Recette de préparation touchée : le paquet d'entraînement et le modèle devront être refaits.",
    ),
    (("adhd/identity.py",), "Pseudonymisation touchée : relecture du référent conformité indispensable."),
    (
        (".github/*", "deploy.py", "compose.yaml", "dags/*"),
        "Chaîne de déploiement modifiée : vérifier l'onglet Actions après la fusion.",
    ),
)


def owners():
    """Règles de CODEOWNERS avec le rôle écrit en commentaire au-dessus de chaque bloc."""
    rules, role = [], "responsable technique"
    for line in (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith("#") and ":" in text and not text.startswith("# Qui") and not text.startswith("# Projet"):
            role = text.lstrip("# ").split(":")[0].strip()
        elif text and not text.startswith("#"):
            rules.append((text.split()[0], role))
    return rules


def role_for(path, rules):
    found = "responsable technique"
    for pattern, role in rules:  # comme GitHub : la dernière règle qui correspond l'emporte
        p = pattern.lstrip("/")
        if pattern == "*" or path == p or (p.endswith("/") and path.startswith(p)) or fnmatch(path, p):
            found = role
    return found


def review(changed):
    rules = owners()
    roles = {}
    for path in changed:
        roles.setdefault(role_for(path, rules), []).append(path)
    lines = ["### Relecture automatique (robot)", "", "**Qui doit relire :**"]
    lines += [f"- {role} : " + ", ".join(f"`{p}`" for p in sorted(paths)) for role, paths in sorted(roles.items())]
    alerts = [message for patterns, message in WATCH if any(fnmatch(p, g) for p in changed for g in patterns)]
    if any(p.startswith("adhd/") for p in changed) and not any(p.startswith("tests/") for p in changed):
        alerts.append("Code modifié sans test modifié : un test couvre-t-il ce changement ?")
    lines += ["", "**Points de vigilance :**"] + ([f"- {a}" for a in alerts] or ["- aucun point particulier"])
    lines += [
        "",
        "_Ce message est produit automatiquement. Il ne remplace pas la relecture humaine ; "
        "la porte qualité et les tests, eux, bloquent la fusion en cas de problème._",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(review([line.strip() for line in sys.stdin if line.strip()]))
