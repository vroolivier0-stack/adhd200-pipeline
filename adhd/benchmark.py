"""Mesure automatique des modes de déploiement sur la machine de production (CPU).

Lancée par la tâche `automate` pour chaque nouveau champion. Compare, sur les mêmes IRM
préparées et le même modèle :
- « à froid » : charger le modèle depuis le disque à chaque appel (sans optimisation) ;
- « temps réel » : modèle gardé en mémoire, une image par appel (route /predict) ;
- « lot » : modèle en mémoire, quatre images par appel (route /predict-batch, utilisée par Airflow) ;
- « edge simulé » : un seul cœur de processeur, une image par appel (petit poste hospitalier).
Les chiffres servent à justifier l'architecture ; ils ne changent aucune décision du modèle.
"""

import os
import platform
import resource
import time
from datetime import datetime, timezone

from .rules import latency_summary
from .utils import root, read, save_json, safe, db, volume, fingerprint

LATEST = "reports/compact/benchmark/latest.json"


def sample_volumes(limit=4):
    with db() as conn:
        rows = conn.execute(
            "SELECT prepared_ref,prepared_sha FROM items WHERE prepared_ref IS NOT NULL "
            "AND status IN ('prepared','predicted') ORDER BY id LIMIT %s",
            (limit,),
        ).fetchall()
    arrays = []
    for row in rows:
        path = safe(root(), row["prepared_ref"])
        if fingerprint(path) == row["prepared_sha"]:
            arrays.append(volume(path))
    return arrays


def run(identifier, repeats=5):
    import numpy as np
    import torch
    from .learning import create_model, load_checkpoint

    folder = safe(root() / "models/compact", identifier)
    manifest = read(folder / "release.json")
    arrays = sample_volumes()
    if not arrays:
        return {"status": "no_prepared_image"}
    while len(arrays) < 4:
        arrays.append(arrays[len(arrays) % len(arrays)])
    one = torch.from_numpy(np.stack(arrays[:1])).unsqueeze(1)
    four = torch.from_numpy(np.stack(arrays[:4])).unsqueeze(1)

    def build():
        model = create_model(manifest["architecture"], **manifest["parameters"]).eval()
        model.load_state_dict(load_checkpoint(folder / "best.pt")["model_state"], strict=True)
        return model

    def measure(call, n):
        durations = []
        for _ in range(n):
            start = time.perf_counter()
            with torch.inference_mode():
                call()
            durations.append(time.perf_counter() - start)
        return durations

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        cold = latency_summary(measure(lambda: build()(one), 3), 1)
        model = build()
        with torch.inference_mode():
            model(one)  # premier passage : allocation mémoire, non compté
        realtime = latency_summary(measure(lambda: model(one), repeats), 1)
        batch = latency_summary(measure(lambda: model(four), repeats), 4)
        torch.set_num_threads(1)
        edge = latency_summary(measure(lambda: model(one), repeats), 1)
    finally:
        torch.set_num_threads(previous)
    report = {
        "version": identifier,
        "registry_version": manifest.get("mlflow_version"),
        "architecture": manifest["architecture"],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "weights_mib": round((folder / "best.pt").stat().st_size / 2**20, 2),
        "peak_process_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "machine": {"cpu_count": os.cpu_count(), "system": platform.system(), "python": platform.python_version()},
        "profiles": {
            "cold_start": {**cold, "threads": 2},
            "real_time": {**realtime, "threads": 2},
            "batch_of_4": {**batch, "threads": 2},
            "edge_simulated": {**edge, "threads": 1},
        },
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "limit": "Mesures CPU sur la machine de production, sans la préparation MONAI ; ordre de grandeur, pas une garantie.",
    }
    save_json(root() / "reports/compact/benchmark" / (identifier[:16] + ".json"), report)
    save_json(root() / LATEST, report)
    return {"status": "measured", "version": identifier}


def latest():
    try:
        return read(root() / LATEST)
    except (OSError, ValueError):
        return None
