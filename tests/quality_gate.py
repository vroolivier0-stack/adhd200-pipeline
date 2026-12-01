"""Porte qualité du dépôt, lancée par la CI avant les tests Docker (sur tout le dépôt).

Refuse : un fichier Python qui ne compile pas ; un fichier de données patient ou de secret
suivi par Git ; un motif de clé ou de jeton dans le code ; une dépendance non figée ;
l'absence des règles d'équipe (CODEOWNERS, modèle de pull request, docs/equipe.md).
Code de sortie 0 = conforme, 1 = refus (la CI s'arrête, rien n'est déployé).
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_FILES = re.compile(
    r"(^|/)(\.env(\..*)?|.*\.(nii|nii\.gz|npz|npy|pt|pth|key|pem|db|sqlite)|kaggle\.json|manifest\.json)$"
)
SECRETS = [
    re.compile(p)
    for p in (
        r"ghp_[A-Za-z0-9]{36}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"\"key\"\s*:\s*\"[0-9a-f]{32}\"",
    )
]
REQUIRED = (
    ".github/CODEOWNERS",
    ".github/pull_request_template.md",
    "docs/equipe.md",
    ".github/dependabot.yml",
    "docs/veille.md",
)


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
        return [ROOT / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def check():
    problems = []
    files = tracked_files()
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if FORBIDDEN_FILES.search(relative):
            problems.append(f"fichier interdit dans le dépôt : {relative}")
            continue
        if path.suffix == ".py":
            try:
                compile(path.read_text(encoding="utf-8"), relative, "exec")
            except SyntaxError as error:
                problems.append(f"Python invalide : {relative} ligne {error.lineno}")
        if (
            path.suffix in {".py", ".yaml", ".yml", ".md", ".json", ".txt", ".toml", ".cfg"}
            and path.name != "quality_gate.py"
        ):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if any(p.search(text) for p in SECRETS):
                problems.append(f"motif de secret dans : {relative}")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and "==" not in line:
            problems.append(f"dépendance non figée : {line}")
    # Les images Docker aussi : chaque paquet installé par pip doit avoir sa version figée.
    for dockerfile in sorted(ROOT.glob("Dockerfile*")):
        for command in re.findall(r"pip install ([^&\n]+)", dockerfile.read_text()):
            words = command.replace('"', " ").split()
            for before, word in zip([""] + words, words):
                if word.startswith("-") or before in {"-r", "--index-url"} or "://" in word:
                    continue
                if "==" not in word:
                    problems.append(f"dépendance non figée : {word} ({dockerfile.name})")
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            problems.append(f"règle d'équipe absente : {name}")
    return problems


if __name__ == "__main__":
    found = check()
    for problem in found:
        print("REFUS :", problem)
    print("PORTE QUALITÉ : " + ("conforme" if not found else f"{len(found)} problème(s)"))
    sys.exit(1 if found else 0)
