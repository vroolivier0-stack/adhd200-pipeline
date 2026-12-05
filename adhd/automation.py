"""Cycle de vie automatique des modèles (bloc 4).

Lancé toutes les cinq minutes par la tâche Airflow `automate` (DAG adhd_monitoring) :
- installation neuve, sans champion au registre : un premier entraînement est demandé ;
- un entraînement se termine : il est repéré (nouvelle version au registre) ;
- les étiquettes MLflow changent : la nouvelle version est déployée seule ;
- un nouveau champion est servi : ses cartes de sensibilité et sa fiche sont produites.
Le réentraînement est demandé par monitor() (flow.py) via request_training().
Aucune étape n'attend une décision humaine ; chaque étape a ses garde-fous.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone

from . import rules
from .utils import root, read, save_json, safe, db, event, settings, http, fingerprint, secret

SPLIT_FILE = "reports/private/split_private_20261005T191224Z_fc7dc57c.json"
RESERVE_FILE = "reference/compact/private/retraining_reserve.json"
DESTINATION_FILE = "reference/compact/kaggle_destination.json"
REVIEWS = "reference/compact/transfer_reviews"


# ---------- données de référence ----------


def base_package():
    """Paquet d'export revu au bloc 3 (phase F) : point de départ de tout entraînement."""
    name = os.environ.get("TRAINING_PACKAGE") or settings()["training_package"]
    return safe(root(), name)


def retraining_reserve():
    """Réserve stable de nouveaux patients diagnostiqués (créée une fois, puis relue)."""
    path = root() / RESERVE_FILE
    if path.exists():
        return read(path)["records"]
    split = read(safe(root(), SPLIT_FILE))
    chosen = rules.select_reserve(split["records"], settings()["retraining_reserve_size"])
    records = [
        {
            "pseudo_id": r["pseudo_id"],
            "site": r["site"],
            "target": int(r["target_binary"]),
            "source_relative_path": r["source_relative_path"],
            "source_sha256": r["source_sha256"],
        }
        for r in chosen
    ]
    save_json(
        path,
        {
            "version": 1,
            "split_sha256": fingerprint(safe(root(), SPLIT_FILE)),
            "origin": "test_internal",
            "records": records,
        },
    )
    return records


def protected_subjects():
    """Patients interdits à l'entraînement : toute la répartition, sauf la réserve."""
    reserve = {r["pseudo_id"] for r in retraining_reserve()}
    return {r["pseudo_id"] for r in read(safe(root(), SPLIT_FILE))["records"]} - reserve


# ---------- suivi des entraînements ----------


def training_history():
    with db() as conn:
        rows = conn.execute("SELECT body,created_at FROM events WHERE kind='training' ORDER BY created_at").fetchall()
    return [{**r["body"], "at": r["created_at"].timestamp()} for r in rows]


def latest_registry_version(c):
    from .registry_deployment import NAME

    versions = c.search_model_versions(f"name='{NAME}'")
    return max((int(v.version) for v in versions), default=0)


def enqueue(kind, payload, identifier):
    from psycopg.types.json import Jsonb

    job = hashlib.sha256((kind + identifier).encode()).hexdigest()
    with db() as conn:
        conn.execute(
            "INSERT INTO jobs(id,kind,payload) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (job, kind, Jsonb(payload))
        )
    return job


def request_training(reason, snapshot=None, subjects=0):
    """Demander un entraînement Kaggle si les règles l'autorisent (sans attendre)."""
    from .registry_deployment import client
    from .service import state

    if state().get("challenger"):
        # Un canary ou un A/B testing est en cours : on le laisse décider avant d'entraîner un autre modèle.
        return {"requested": False, "reason": "deployment_in_progress"}
    identifier = fingerprint(snapshot) if snapshot else "initial_" + fingerprint(base_package() / "dataset.csv")
    history = training_history()
    decision = rules.training_decision(history, identifier, time.time(), settings())
    if decision != "submit":
        return {"requested": False, "reason": decision}
    # FinOps : ne jamais dépasser le quota GPU de la semaine ni le budget du mois.
    rates = settings()["costs"]
    budget = rules.budget_decision(rules.training_spend(history, time.time(), rates), rates)
    if budget != "ok":
        event("alert", {"code": "budget_limit", "limit": budget}, "budget_" + budget + "_" + identifier)
        return {"requested": False, "reason": budget}
    try:
        latest = latest_registry_version(client())
    except Exception as error:
        return {"requested": False, "reason": "registry_unavailable", "error_type": type(error).__name__}
    payload = {
        "reason": reason,
        "identifier": identifier,
        "subjects": subjects,
        "snapshot": Path(snapshot).relative_to(root()).as_posix() if snapshot else None,
    }
    job = enqueue("submit_training", payload, identifier)
    event(
        "training",
        {"stage": "requested", **payload, "job": job, "registry_max_version": latest},
        "training_requested_" + identifier,
    )
    return {"requested": True, "identifier": identifier, "job": job}


def trained_package_hashes():
    """Empreintes des paquets sur lesquels les versions du registre ont réellement été entraînées."""
    from .registry_deployment import NAME, client

    c = client()
    return {c.get_run(v.run_id).data.params.get("data_csv_sha256") for v in c.search_model_versions(f"name='{NAME}'")}


def last_requested_subjects():
    """Patients déjà appris : une demande ne compte que si une version a été entraînée sur son paquet."""
    history = training_history()
    try:
        trained = trained_package_hashes()
    except Exception:
        trained = None  # registre illisible : ancien comptage, pour ne jamais relancer à tort
    return rules.learned_subjects(history, trained)


# ---------- paquet de réentraînement et contrôle RGPD automatique ----------


def build_retraining_package(snapshot_file):
    """Paquet = paquet revu + nouveaux patients diagnostiqués (validation inchangée)."""
    from collections import Counter
    import csv
    from .cli import verify
    from .utils import volume, recipe_hash

    snapshot = read(snapshot_file)
    base = base_package()
    info, rows = verify(base)
    if len(snapshot["rows"]) < settings()["minimum_new_training_subjects"]:
        raise ValueError("Pas assez de nouveaux patients diagnostiqués")
    protected = protected_subjects()
    folder = root() / "export_kaggle/compact_retraining" / fingerprint(snapshot_file)
    if folder.exists():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=folder.parent) as directory:
        staging = Path(directory) / "package"
        shutil.copytree(base, staging)
        seen = set()
        for row in snapshot["rows"]:
            if (
                row["subject"] in protected | seen
                or row["site"] not in rules.TRAINING_SITES
                or row["target"] not in (0, 1)
                or row.get("recipe") != recipe_hash()
            ):
                raise ValueError("Patient protégé, répété, hôpital ou recette invalide")
            seen.add(row["subject"])
            path = safe(root(), row["prepared_ref"])
            if fingerprint(path) != row["prepared_sha"]:
                raise ValueError("Volume changé")
            volume(path)
            name = f"images/image_{len(rows) + 1:06d}.npz"
            shutil.copyfile(path, staging / name)
            rows.append(
                {
                    "image_id": Path(name).stem,
                    "file": name,
                    "split": "train",
                    "target": str(row["target"]),
                    "site": row["site"],
                    "sha256": fingerprint(staging / name),
                }
            )
        with (staging / "dataset.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "file", "split", "target", "site", "sha256"])
            writer.writeheader()
            writer.writerows(rows)
        classes = Counter(r["target"] for r in rows if r["split"] == "train")
        info.update(
            groups=dict(Counter(r["split"] for r in rows)),
            dataset_csv_sha256=fingerprint(staging / "dataset.csv"),
            train_positive_weight_reference=classes["0"] / classes["1"],
            train_patient_classes={"controls": classes["0"], "adhd": classes["1"]},
        )
        save_json(staging / "dataset_info.json", info)
        verify(staging)
        staging.rename(folder)
    return folder


def automatic_transfer_check(folder):
    """Remplace la revue manuelle de chaque envoi par des contrôles faits par le code.

    La revue humaine du paquet initial (bloc 3, phase F) reste la référence. Chaque
    nouveau paquet doit en garder exactement les propriétés : mêmes images revues,
    validation inchangée, même recette, hôpitaux autorisés, aucun identifiant, aucune
    donnée de test, même destination Kaggle privée. Sinon : refus et alerte.
    """
    from .cli import verify, gate

    base = base_package()
    base_review = root() / REVIEWS / (fingerprint(base / "dataset.csv") + ".json")
    gate(base, base_review)
    base_info, base_rows = verify(base)
    info, rows = verify(folder)
    problems = [] if Path(folder) == base else rules.compare_packages(base_rows, base_info, rows, info)
    destination = os.environ.get("KAGGLE_DATASET", "")
    pinned = root() / DESTINATION_FILE
    if not destination or (pinned.exists() and read(pinned)["dataset"] != destination):
        problems.append("destination_kaggle_differente")
    if problems:
        event("alert", {"code": "transfer_refused", "problems": problems})
        raise ValueError("Contrôle automatique de transfert refusé : " + ", ".join(problems))
    if not pinned.exists():
        save_json(pinned, {"dataset": destination, "pinned_at": datetime.now(timezone.utc).isoformat()})
    if Path(folder) == base:
        return base_review
    review = {
        "csv_sha256": fingerprint(Path(folder) / "dataset.csv"),
        "face_protection_verified": True,
        "reuse_reviewed": True,
        "private_destination_verified": True,
        "access_retention_defined": True,
        "reviewer": "controle_automatique_v1",
        "evidence": {
            "base_review": base_review.name,
            "base_csv_sha256": fingerprint(base / "dataset.csv"),
            "checks": [
                "images_revues_inchangees",
                "validation_inchangee",
                "meme_recette",
                "hopitaux_autorises",
                "aucun_identifiant",
                "aucune_donnee_de_test",
                "meme_destination_privee",
            ],
        },
    }
    path = root() / REVIEWS / (review["csv_sha256"] + ".json")
    save_json(path, review)
    gate(folder, path)
    return path


def wait_dataset_ready(slug, attempts=180, pause=30):
    """Attendre que Kaggle ait fini de préparer la nouvelle version du dataset avant de lancer le notebook."""
    for _ in range(attempts):
        status = subprocess.run(
            ["kaggle", "datasets", "status", slug],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if status.stdout.decode().strip().lower() == "ready":
            return True
        time.sleep(pause)
    raise ValueError("Nouvelle version du dataset Kaggle toujours pas prête")


def push_to_kaggle(folder, identifier):
    """Nouvelle version du dataset privé, puis lancement du script d'entraînement."""
    from .cli import kernel

    os.environ["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = secret("KAGGLE_KEY")
    slug, kernel_id = os.environ["KAGGLE_DATASET"], os.environ["KAGGLE_KERNEL"]
    owner = os.environ["KAGGLE_USERNAME"]
    if slug.split("/")[0] != owner or kernel_id.split("/")[0] != owner:
        raise ValueError("Compte Kaggle différent")
    with tempfile.TemporaryDirectory() as directory:
        upload = Path(directory) / "package"
        shutil.copytree(folder, upload)
        save_json(
            upload / "dataset-metadata.json",
            {
                "id": slug,
                "title": "ADHD200 private training",
                "licenses": [{"name": os.environ.get("KAGGLE_LICENSE", "other")}],
            },
        )
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(upload), "-m", identifier[:60], "--dir-mode", "zip"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3 * 3600,
        )
        expected = fingerprint(upload / "dataset.csv")
    wait_dataset_ready(slug)
    code = kernel(root() / "reference/compact/kernels" / identifier, kernel_id, slug, expected)
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", code],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=600,
    )
    return kernel_id


def relaunch_failed_kaggle_run(history):
    """Notebook arrêté en erreur (paquet pas encore servi par Kaggle) : relance seule, sans renvoyer le dataset."""
    submitted = [h for h in history if h.get("stage") == "submitted" and h.get("kernel")]
    if not submitted:
        return None
    last = submitted[-1]
    identifier, kernel_id = last["identifier"], last["kernel"]
    folder = root() / "reference/compact/kernels" / identifier
    if not (folder / "kernel.py").is_file():
        return None
    os.environ["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = secret("KAGGLE_KEY")
    status = subprocess.run(
        ["kaggle", "kernels", "status", kernel_id],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    ).stdout.decode()
    if not rules.kaggle_retry_due(history, identifier, time.time(), status, settings()):
        return None
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(folder)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=600,
    )
    attempt = 1 + sum(h.get("stage") == "resubmitted" and h.get("identifier") == identifier for h in history)
    event(
        "training",
        {"stage": "resubmitted", "identifier": identifier, "attempt": attempt},
        "training_resubmitted_" + identifier + "_" + str(attempt),
    )
    return attempt


def submit_training(payload):
    """Tâche du worker : préparer, contrôler, envoyer. Durée longue (envoi du paquet)."""
    identifier = payload["identifier"]
    try:
        folder = (
            build_retraining_package(safe(root(), payload["snapshot"]))
            if payload["reason"] == "retraining"
            else base_package()
        )
        automatic_transfer_check(folder)
        kernel_id = push_to_kaggle(folder, identifier)
    except Exception as error:
        event(
            "training",
            {"stage": "failed", "identifier": identifier, "error_type": type(error).__name__},
            "training_failed_" + identifier,
        )
        event("alert", {"code": "training_submission_failed", "identifier": identifier})
        raise
    event(
        "training",
        {
            "stage": "submitted",
            "identifier": identifier,
            "reason": payload["reason"],
            "kernel": kernel_id,
            "package_csv_sha256": fingerprint(Path(folder) / "dataset.csv"),
        },
        "training_submitted_" + identifier,
    )
    return {"submitted": True, "identifier": identifier}


# ---------- stratégies de déploiement : canary puis A/B testing ----------


def strategy_status(s):
    """Mesures et décision pour le challenger en cours (utilisé par automate ET par l'API)."""
    policy = settings()
    with db() as conn:
        calls = [
            r["body"]
            for r in conn.execute(
                "SELECT body FROM events WHERE kind='serving' AND body->>'version'=%s "
                "AND extract(epoch from created_at)>=%s",
                (s["challenger"], s["started_at"]),
            ).fetchall()
        ]
        rows = conn.execute(
            "SELECT p.version,l.target,p.score FROM predictions p JOIN labels l ON l.item_id=p.item_id "
            "JOIN items i ON i.id=p.item_id WHERE i.cohort!='synthetic' AND p.version=ANY(%s) "
            "AND extract(epoch from p.created_at)>=%s",
            ([s["champion"], s["challenger"]], s.get("ab_started_at") or time.time()),
        ).fetchall()
    arms = {
        arm: [(r["target"], r["score"]) for r in rows if r["version"] == s[arm]] for arm in ("champion", "challenger")
    }
    phase = s.get("phase", "canary")
    safety = rules.canary_safety(calls, policy)
    quality = rules.ab_quality(arms, policy) if phase == "ab" else None
    validation = {
        arm: read(root() / "models/compact" / s[arm] / "release.json")["validation"]["roc_auc"]
        for arm in ("champion", "challenger")
    }
    elapsed = (time.time() - (s.get("ab_started_at") or time.time())) / 3600
    decision = rules.strategy_action(phase, safety, quality, elapsed, validation, policy)
    return {
        "phase": phase,
        "fraction": s.get("fraction"),
        "safety": safety,
        "quality": quality,
        "validation_auc": validation,
        "decision": decision,
    }


def drive_strategy():
    """Démarrer le canary d'un nouveau challenger, puis appliquer chaque décision, sans humain."""
    from .service import state

    s = state()
    if s.get("challenger"):
        status = strategy_status(s)
        action = status["decision"]["action"]
        if action != "wait":
            http(
                "/deployment",
                {"action": {"start_ab": "ab"}.get(action, action), "reason": status["decision"]["reason"]},
                admin=True,
            )
        return status
    if rules.canary_should_start(s):
        http(
            "/deployment",
            {
                "action": "candidate",
                "version": s["catalog_challenger"],
                "reason": "nouveau challenger choisi par la règle : début du canary",
            },
            admin=True,
        )
        return {"decision": {"action": "start_canary", "reason": "nouveau challenger"}}
    return {"decision": {"action": "none"}}


def daily_costs_report():
    from .costs import report as costs_report

    path = root() / "reports/compact" / ("costs_" + datetime.now(timezone.utc).strftime("%Y%m%d") + ".json")
    if path.exists():
        return {"status": "already_done", "report": path.name}
    save_json(path, costs_report())
    return {"status": "done", "report": path.name}


# ---------- tâche planifiée ----------


def champion_card(identifier):
    """Fiche complète du champion (validation, mesures en service), tenue à jour seule."""
    from .model_card import render
    from . import benchmark

    folder = root() / "reports/compact"
    bench = benchmark.latest()
    text = render(
        read(root() / "models/compact" / identifier / "release.json"),
        bench if bench and bench.get("version") == identifier else None,
    )
    path = folder / "model_cards" / (identifier[:16] + ".md")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return {"status": "unchanged"}
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(text, encoding="utf-8")
    return {"status": "written", "card": path.name}


def explain_champion(identifier, count=3):
    """Explicabilité intégrée : cartes de sensibilité produites seules pour chaque nouveau champion."""
    from .service import load, explanation
    from .utils import volume

    path = root() / "reports/compact/explanations" / (identifier[:16] + ".json")
    if path.exists():
        return {"status": "already_done"}
    with db() as conn:
        rows = conn.execute(
            "SELECT id,site,prepared_ref,prepared_sha FROM items WHERE prepared_ref IS NOT NULL "
            "AND status IN ('prepared','predicted') AND cohort!='synthetic' ORDER BY id LIMIT %s",
            (count,),
        ).fetchall()
    if not rows:
        return {"status": "no_prepared_image"}
    model, _ = load(identifier)
    items = []
    for row in rows:
        file = safe(root(), row["prepared_ref"])
        if fingerprint(file) == row["prepared_sha"]:
            items.append({"item": row["id"][:8], "site": row["site"], **explanation(model, volume(file))})
    save_json(path, {"version": identifier, "items": items, "created_at": datetime.now(timezone.utc).isoformat()})
    return {"status": "done", "images": len(items)}


def tick():
    from .registry_deployment import client, desired_versions
    from .service import state

    report = {"time": datetime.now(timezone.utc).isoformat()}
    try:
        c = client()
        wanted = desired_versions(c)
        latest = latest_registry_version(c)
    except Exception as error:
        report.update(status="registry_unavailable", error_type=type(error).__name__, served_model_preserved=True)
        event("automation", report)
        return report
    history = training_history()
    for identifier, stage in rules.training_progress(history, latest, time.time(), settings()):
        event(
            "training",
            {"stage": stage, "identifier": identifier, "registry_max_version": latest},
            "training_" + stage + "_" + identifier,
        )
        if stage == "timeout":
            event("alert", {"code": "training_timeout", "identifier": identifier})
    try:
        relaunched = relaunch_failed_kaggle_run(history)
        if relaunched:
            report["kaggle_relaunch"] = relaunched
    except Exception as error:
        report["kaggle_relaunch_error"] = type(error).__name__
    if wanted["champion"] is None:
        report.update(status="no_champion", initial_training=request_training("initial"))
    else:
        challenger = wanted.get("challenger")
        if challenger is not None and (challenger.tags or {}).get("selection"):
            try:
                trained_on = c.get_run(challenger.run_id).data.params.get("data_csv_sha256")
            except Exception:
                trained_on = None  # empreinte illisible : on ne déploie pas une version non vérifiée
            if not rules.trained_on_sent_package(history, trained_on):
                # Version entraînée sur un autre paquet que celui envoyé : étiquette retirée, jamais déployée.
                from .registry_deployment import NAME

                c.set_model_version_tag(
                    NAME, str(challenger.version), "refused", "donnees_differentes_du_paquet_envoye"
                )
                c.delete_registered_model_alias(NAME, "challenger")
                event(
                    "alert",
                    {"code": "training_data_mismatch", "version": str(challenger.version)},
                    "training_data_mismatch_" + str(challenger.version),
                )
                report["challenger_refused"] = str(challenger.version)
                wanted["challenger"] = None
        served = state()
        target = {alias: str(v.version) for alias, v in wanted.items() if v is not None}
        report["status"] = "aligned"
        if served.get("registry_versions") != target:
            try:
                applied = http("/deployment", {"action": "registry-deploy"}, admin=True)
            except Exception as error:
                report.update(status="deploy_refused", error_type=type(error).__name__, served_model_preserved=True)
                event("alert", {"code": "automatic_deploy_refused", "wanted": target})
            else:
                report.update(status="deployed", registry_versions=applied.get("registry_versions"))
        # Explicabilité : pour chaque champion servi, une seule fois (cartes de sensibilité, fiche).
        champion = state().get("champion")
        if champion:
            for name, step in (
                ("explanations", explain_champion),
                ("model_card", champion_card),
            ):
                try:
                    report[name] = step(champion)
                except Exception as error:
                    report[name] = {"status": "failed", "error_type": type(error).__name__}
        # Architecture de déploiement : mesurer chaque champion servi (temps réel, lot, edge simulé, à froid).
        from . import benchmark

        champion = state().get("champion")
        if rules.benchmark_needed(benchmark.latest(), champion):
            try:
                report["benchmark"] = benchmark.run(champion)
            except Exception as error:
                report["benchmark"] = {"status": "failed", "error_type": type(error).__name__}
        # FinOps : un rapport de coûts complet (stockage compris) par jour, sans commande manuelle.
        try:
            report["costs_report"] = daily_costs_report()
        except Exception as error:
            report["costs_report"] = {"status": "failed", "error_type": type(error).__name__}
        # Stratégies de déploiement : canary (sécurité) puis A/B testing (qualité), décisions automatiques.
        try:
            report["strategy"] = drive_strategy()
        except Exception as error:
            report["strategy"] = {"status": "failed", "error_type": type(error).__name__}
            event("alert", {"code": "deployment_strategy_failed"})
    event("automation", report)
    return report
