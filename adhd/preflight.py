"""Contrôle avant vol : tout ce qui pourrait faire échouer la boucle automatique, vérifié
SANS rien envoyer, sans entraîner. Seule écriture possible : la liste de la réserve de patients,
si elle n'existe pas encore (toujours la même). Aucun secret n'est affiché.

    python3 deploy.py cli preflight
"""

import os
import shutil

from .utils import root, settings


def check(name, function):
    try:
        detail = function()
        return {"check": name, "ok": True, "detail": detail}
    except Exception as error:  # un contrôle qui échoue n'arrête pas les autres
        return {"check": name, "ok": False, "detail": type(error).__name__ + " : " + str(error)[:160]}


def run():
    from . import automation
    from .cli import verify, gate
    from .utils import db, secret, fingerprint

    def config():
        s = settings()
        assert s["automatic_retraining"] is True, "automatic_retraining doit valoir true"
        return "réentraînement automatique activé"

    def package():
        base = automation.base_package()
        info, rows = verify(base)
        return f"paquet revu intact : {len(rows)} images"

    def review():
        base = automation.base_package()
        gate(base, root() / automation.REVIEWS / (fingerprint(base / "dataset.csv") + ".json"))
        return "revue RGPD initiale retrouvée et valide"

    def kaggle_settings():
        for name in ("KAGGLE_DATASET", "KAGGLE_KERNEL"):
            value = os.environ.get(name, "")
            assert value.count("/") == 1, name + " absent ou invalide"
        for name in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
            secret(name)  # lu, jamais affiché
        assert os.environ["KAGGLE_DATASET"].split("/")[0] == secret("KAGGLE_USERNAME"), "dataset d'un autre compte"
        return "réglages et identifiants Kaggle présents (non affichés)"

    def kaggle_access():
        import subprocess

        os.environ["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = secret("KAGGLE_KEY")
        out = subprocess.run(
            ["kaggle", "datasets", "status", os.environ["KAGGLE_DATASET"]],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
        return "dataset Kaggle joignable : " + out[:40]

    def registry():
        from .registry_deployment import client, desired_versions

        c = client()
        wanted = desired_versions(c)
        assert wanted["champion"] is not None, "aucune étiquette champion"
        return f"MLflow joignable ; champion = version {wanted['champion'].version} ; dernière version = {automation.latest_registry_version(c)}"

    def reserve():
        records = automation.retraining_reserve()
        missing = [r for r in records if not (root() / "raw" / r["source_relative_path"]).is_file()]
        assert not missing, f"{len(missing)} IRM de la réserve introuvables"
        used = set()
        for path in (root() / "incoming").glob("*/manifest.json"):
            used.update(f["sha256"] for f in automation.read(path)["files"])
        left = sum(1 for r in records if r["source_sha256"] not in used)
        assert left >= settings()["minimum_new_training_subjects"], f"réserve presque vide : {left} patients"
        return f"réserve : {left} patients sur {len(records)} encore disponibles"

    def database():
        from .service import state

        with db() as conn:
            conn.execute("SELECT 1")
        s = state()
        assert s.get("champion"), "aucun modèle servi"
        return "base joignable ; un champion est servi" + (" ; challenger en essai" if s.get("challenger") else "")

    def holdout_inputs():
        found = automation.find_holdout_inputs()
        assert found, "rapport de préparation des tests introuvable"
        return "rapport des tests retrouvé : " + found[0].name

    def disk():
        free = shutil.disk_usage(root()).free / 2**30
        assert free >= 8, f"seulement {free:.1f} Gio libres"
        return f"{free:.0f} Gio libres"

    checks = [
        check(n, f)
        for n, f in (
            ("configuration", config),
            ("paquet d'entraînement", package),
            ("revue RGPD", review),
            ("réglages Kaggle", kaggle_settings),
            ("accès Kaggle", kaggle_access),
            ("registre MLflow", registry),
            ("réserve de patients", reserve),
            ("base et modèle servi", database),
            ("tests réservés", holdout_inputs),
            ("espace disque", disk),
        )
    ]
    return {"ready": all(c["ok"] for c in checks), "checks": checks}
