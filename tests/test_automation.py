"""Tests du cycle de vie automatique (bloc 4), sans réseau, sans Kaggle ni MLflow réels."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from adhd import rules

ROOT = Path(__file__).resolve().parents[1]
POLICY = {
    "minimum_auc": 0.55,
    "minimum_balanced_accuracy": 0.50,
    "training_timeout_hours": 12,
    "maximum_trainings_per_week": 2,
    "minimum_new_training_subjects": 20,
    "minimum_canary_images": 3,
    "maximum_error_fraction": 0.05,
    "maximum_p95_seconds": 10,
    "ab_minimum_labeled_each_class": 3,
    "ab_maximum_hours": 24,
}
CONFUSION = {"true_negatives": 38, "false_positives": 33, "false_negatives": 16, "true_positives": 32}


def metrics(auc, balanced=0.6, confusion=CONFUSION):
    return {"roc_auc": auc, "balanced_accuracy": balanced, "confusion": dict(confusion)}


class AutomationTests(unittest.TestCase):
    def test_continuous_deployment_after_tests_on_push_to_main_only(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/pipeline.yml").read_text())
        triggers = workflow.get("on", workflow.get(True))
        self.assertNotIn("workflow_dispatch", triggers)  # aucun lancement manuel
        deploy = workflow["jobs"]["deploy"]
        self.assertEqual(deploy["needs"], "test")  # seulement après les tests réussis
        self.assertEqual(deploy["if"], "github.event_name == 'push' && github.ref == 'refs/heads/main'")
        self.assertIn("self-hosted", deploy["runs-on"])  # sur la machine de production
        self.assertFalse((ROOT / ".github/workflows/retrain.yml").exists())  # plus de réentraînement manuel
        release = workflow["jobs"]["release"]
        self.assertEqual(release["needs"], "deploy")  # une version par déploiement réussi
        self.assertEqual(release["permissions"], {"contents": "write"})
        self.assertEqual(workflow["permissions"], {"contents": "read"})  # lecture seule partout ailleurs

    def test_kaggle_settings_survive_each_automatic_install(self):
        import deploy

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            old, new, data = base / "old", base / "new", base / "data"
            old.mkdir()
            new.mkdir()
            (old / ".env").write_text(
                "ADHD_DATA=x\nKAGGLE_DATASET=owner/adhd200-private\nKAGGLE_KERNEL=owner/adhd200-training\n"
            )
            deploy.carry_settings(old, data)
            deploy.prepare(new, data)
            env = (new / ".env").read_text()
            self.assertIn("KAGGLE_DATASET=owner/adhd200-private\n", env)
            self.assertIn("KAGGLE_KERNEL=owner/adhd200-training\n", env)
            (old / ".env").write_text("KAGGLE_DATASET=other/changed\n")  # une valeur conservée n'est pas écrasée
            deploy.carry_settings(old, data)
            self.assertIn("owner/adhd200-private", (data / "secrets/compact_runtime/kaggle_dataset").read_text())

    def test_version_chosen_by_rule_without_human(self):
        candidates = [
            {"version": "5", "validation": metrics(0.66)},
            {"version": "6", "validation": metrics(0.71)},
            {
                "version": "7",
                "validation": metrics(0.90, confusion={**CONFUSION, "true_positives": 0, "false_positives": 0}),
            },
            {"version": "8", "validation": metrics(0.50)},
        ]
        self.assertEqual(rules.choose_version(candidates, POLICY)["version"], "6")  # 7 : constant ; 8 : sous le seuil
        self.assertIsNone(rules.choose_version(candidates[2:], POLICY))
        self.assertEqual(rules.alias_for_new_version({}), "champion")
        self.assertEqual(rules.alias_for_new_version({"champion": "3"}), "challenger")

    def test_training_requests_are_unique_sequential_and_capped(self):
        day = 86400
        self.assertEqual(rules.training_decision([], "a", 0, POLICY), "submit")
        history = [{"stage": "requested", "identifier": "a", "at": 0}]
        self.assertEqual(rules.training_decision(history, "a", day, POLICY), "already_requested")
        self.assertEqual(rules.training_decision(history, "b", 3600, POLICY), "training_in_progress")
        history.append({"stage": "completed", "identifier": "a", "at": 7200})
        self.assertEqual(rules.training_decision(history, "b", 3 * 3600, POLICY), "submit")
        history.append({"stage": "requested", "identifier": "b", "at": 3 * 3600})
        history.append({"stage": "completed", "identifier": "b", "at": 4 * 3600})
        self.assertEqual(rules.training_decision(history, "c", day, POLICY), "weekly_limit")
        self.assertEqual(rules.training_decision(history, "c", 8 * day, POLICY), "submit")

    def test_retraining_due_only_with_twenty_new_diagnosed_patients(self):
        self.assertFalse(rules.retraining_due(19, 0, POLICY))
        self.assertTrue(rules.retraining_due(20, 0, POLICY))
        self.assertFalse(rules.retraining_due(25, 20, POLICY))
        self.assertTrue(rules.retraining_due(40, 20, POLICY))
        alert = dict(POLICY, minimum_new_training_subjects_on_alert=10)
        self.assertFalse(rules.retraining_due(10, 0, alert))  # sans alerte : 20 nécessaires
        self.assertTrue(rules.retraining_due(10, 0, alert, problem=True))  # dérive ou baisse détectée : 10 suffisent

    def test_training_progress_detects_end_and_timeout(self):
        history = [{"stage": "requested", "identifier": "a", "at": 0, "registry_max_version": 4}]
        self.assertEqual(rules.training_progress(history, 4, 3600, POLICY), [])
        self.assertEqual(rules.training_progress(history, 5, 3600, POLICY), [("a", "completed")])
        self.assertEqual(rules.training_progress(history, 4, 13 * 3600, POLICY), [("a", "timeout")])
        history.append({"stage": "failed", "identifier": "a", "at": 60})
        self.assertEqual(rules.training_progress(history, 5, 3600, POLICY), [])

    def test_reserve_is_stable_stratified_and_from_internal_test_only(self):
        records = [
            {"pseudo_id": f"sub_{i:04d}", "split": "test_internal", "target_binary": int(i < 48), "site": "KKI"}
            for i in range(119)
        ]
        records += [
            {"pseudo_id": f"tr_{i}", "split": "train", "target_binary": i % 2, "site": "NYU"} for i in range(50)
        ]
        first = rules.select_reserve(records, 40)
        self.assertEqual(first, rules.select_reserve(list(reversed(records)), 40))
        self.assertEqual(len(first), 40)
        self.assertEqual(sum(r["target_binary"] for r in first), 16)
        self.assertTrue(all(r["split"] == "test_internal" for r in first))

    def test_automatic_transfer_check_refuses_any_change_of_reviewed_properties(self):
        info = {
            "contains_test_data": False,
            "preprocessing": {"recipe_version": "v1"},
            "compatibility": {"recipe_hash": "h"},
        }
        base = [
            {
                "image_id": "image_000001",
                "file": "images/image_000001.npz",
                "split": "train",
                "target": "0",
                "site": "KKI",
                "sha256": "a",
            },
            {
                "image_id": "image_000002",
                "file": "images/image_000002.npz",
                "split": "validation",
                "target": "1",
                "site": "NYU",
                "sha256": "b",
            },
        ]
        added = {
            "image_id": "image_000003",
            "file": "images/image_000003.npz",
            "split": "train",
            "target": "1",
            "site": "OHSU",
            "sha256": "c",
        }
        self.assertEqual(rules.compare_packages(base, info, base + [added], info), [])
        self.assertIn("aucune_nouvelle_image", rules.compare_packages(base, info, base, info))
        self.assertIn(
            "validation_modifiee", rules.compare_packages(base, info, base + [dict(added, split="validation")], info)
        )
        self.assertIn(
            "hopital_non_autorise", rules.compare_packages(base, info, base + [dict(added, site="WashU")], info)
        )
        self.assertIn(
            "ancienne_image_modifiee_ou_absente",
            rules.compare_packages(base, info, [base[0], dict(base[1], sha256="z"), added], info),
        )
        self.assertIn(
            "recette_differente",
            rules.compare_packages(base, info, base + [added], dict(info, preprocessing={"recipe_version": "v2"})),
        )
        self.assertIn(
            "donnees_de_test", rules.compare_packages(base, info, base + [added], dict(info, contains_test_data=True))
        )

    def test_registry_without_challenger_is_aligned_and_deployable(self):
        from adhd.registry_deployment import check_registry, deploy_from_registry
        from adhd.utils import save_json, read

        wanted = {"champion": SimpleNamespace(version="3", run_id="run3"), "challenger": None}
        valid = metrics(0.70)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            save_json(base / "models/compact/local3/release.json", {"mlflow_version": "3", "mlflow_run": "run3"})
            with (
                patch("adhd.registry_deployment.root", return_value=base),
                patch("adhd.registry_deployment.client"),
                patch("adhd.registry_deployment.desired_versions", return_value=wanted),
                patch("adhd.registry_deployment.fetch_release", return_value="local3"),
                patch("adhd.registry_deployment.event"),
                patch("adhd.service.state", return_value={}),
                patch("adhd.service.load", return_value=(None, {"validation": valid})),
                patch("adhd.utils.settings", return_value=POLICY),
            ):
                applied = deploy_from_registry()
                self.assertEqual(applied["registry_versions"], {"champion": "3"})
                self.assertIsNone(applied["catalog_challenger"])
                with patch("adhd.service.state", return_value=read(base / "models/compact/deployment.json")):
                    self.assertEqual(check_registry()["status"], "aligned")

    def test_kernel_finishes_by_rule_based_labelling(self):
        from adhd.cli import kernel

        with tempfile.TemporaryDirectory() as directory:
            source = (Path(kernel(directory, "owner/kernel", "owner/dataset")) / "kernel.py").read_text()
        self.assertIn("finalize_campaign", source)
        self.assertIn("SERVICE_CONFIG", source)

    def test_data_recipe_code_is_frozen_for_trained_models(self):
        # Le contrat des modèles déjà entraînés (v1 à v8) et du paquet Kaggle repose sur cette empreinte exacte.
        from adhd.utils import fingerprint

        self.assertEqual(
            fingerprint(ROOT / "adhd/data.py"), "6df73ee3874c8a5c69e501fa9bf9968b5f34546329bbe8778c9b44987e4c4629"
        )

    def test_patients_count_as_learned_only_if_a_version_used_their_package(self):
        history = [
            {"stage": "requested", "reason": "retraining", "identifier": "lot21", "subjects": 21},
            {"stage": "submitted", "identifier": "lot21", "package_csv_sha256": "paquet703"},
        ]
        # 1er décembre : les versions portent l'empreinte de l'ancien paquet → les 21 patients ne sont pas appris.
        self.assertEqual(rules.learned_subjects(history, {"ancien682"}), 0)
        self.assertTrue(rules.retraining_due(40, 0, {"minimum_new_training_subjects": 20}))
        # Réentraînement réussi sur le paquet envoyé → les 21 patients comptent comme appris.
        self.assertEqual(rules.learned_subjects(history, {"ancien682", "paquet703"}), 21)
        # Registre illisible → ancien comptage, pour ne jamais relancer à tort.
        self.assertEqual(rules.learned_subjects(history, None), 21)

    def test_failed_kaggle_run_is_relaunched_after_delay_a_limited_number_of_times(self):
        policy = {"kaggle_relaunch_delay_minutes": 15, "kaggle_max_relaunches": 3}
        history = [{"stage": "submitted", "identifier": "lot40", "kernel": "o/k", "at": 0}]
        self.assertFalse(rules.kaggle_retry_due(history, "lot40", 600, 'has status "error"', policy))  # trop tôt
        self.assertTrue(rules.kaggle_retry_due(history, "lot40", 1000, 'has status "error"', policy))
        self.assertFalse(rules.kaggle_retry_due(history, "lot40", 1000, 'has status "running"', policy))
        history += [{"stage": "resubmitted", "identifier": "lot40", "at": 1000 + i} for i in range(3)]
        self.assertFalse(rules.kaggle_retry_due(history, "lot40", 9000, 'has status "error"', policy))  # 3 relances
        done = [history[0], {"stage": "completed", "identifier": "lot40", "at": 5}]
        self.assertFalse(rules.kaggle_retry_due(done, "lot40", 9000, 'has status "error"', policy))

    def test_kernel_refuses_a_package_other_than_the_one_sent(self):
        from adhd.cli import kernel

        expected = "ab" * 32
        with tempfile.TemporaryDirectory() as directory:
            source = (Path(kernel(directory, "owner/kernel", "owner/dataset", expected)) / "kernel.py").read_text()
        self.assertIn(expected, source)
        self.assertIn("Paquet Kaggle inattendu", source)
        self.assertLess(source.index("Paquet Kaggle inattendu"), source.index("campaign(files[0]"))

    def test_notebook_waits_until_new_dataset_version_is_ready(self):
        from adhd import automation

        answers = iter([b"pending\n", b"ready\n"])
        run = lambda *a, **k: SimpleNamespace(stdout=next(answers))  # noqa: E731
        with (
            patch.object(automation.subprocess, "run", side_effect=run) as called,
            patch.object(automation.time, "sleep"),
        ):
            self.assertTrue(automation.wait_dataset_ready("owner/dataset"))
        self.assertEqual(called.call_count, 2)
        never = lambda *a, **k: SimpleNamespace(stdout=b"pending")  # noqa: E731
        with patch.object(automation.subprocess, "run", side_effect=never), patch.object(automation.time, "sleep"):
            with self.assertRaises(ValueError):
                automation.wait_dataset_ready("owner/dataset", attempts=3)

    def test_challenger_trained_on_another_package_is_refused(self):
        history = [
            {"stage": "submitted", "package_csv_sha256": "ancien"},
            {"stage": "submitted", "package_csv_sha256": "nouveau"},
        ]
        self.assertTrue(rules.trained_on_sent_package(history, "nouveau"))
        self.assertFalse(rules.trained_on_sent_package(history, "ancien"))
        self.assertFalse(rules.trained_on_sent_package(history, None))
        self.assertTrue(rules.trained_on_sent_package([], "premier_modele"))  # premier modèle du bloc 3
        source = (ROOT / "adhd/automation.py").read_text()
        self.assertIn('delete_registered_model_alias(NAME, "challenger")', source)

    def test_service_settings_enable_automatic_retraining_with_limits(self):
        settings = yaml.safe_load((ROOT / "configs/service.yaml").read_text())
        self.assertIs(settings["automatic_retraining"], True)
        self.assertGreaterEqual(settings["maximum_trainings_per_week"], 1)
        self.assertEqual(settings["retraining_reserve_size"], 40)
        self.assertGreaterEqual(settings["minimum_new_training_subjects"], 20)

    def test_deployment_modes_are_measured_per_image_and_once_per_champion(self):
        summary = rules.latency_summary([0.8, 1.0, 1.2, 1.0, 1.0], 4)
        self.assertEqual(summary["images_per_call"], 4)
        self.assertAlmostEqual(summary["median_seconds_per_image"], 0.25)
        self.assertGreaterEqual(summary["p95_seconds_per_image"], summary["median_seconds_per_image"])
        with self.assertRaises(ValueError):
            rules.latency_summary([], 1)
        self.assertTrue(rules.benchmark_needed(None, "a" * 64))
        self.assertFalse(rules.benchmark_needed({"version": "a" * 64}, "a" * 64))
        self.assertTrue(rules.benchmark_needed({"version": "a" * 64}, "b" * 64))
        self.assertFalse(rules.benchmark_needed(None, None))

    def test_canary_checks_safety_then_ab_testing_decides_quality(self):
        self.assertEqual(rules.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(rules.roc_auc([0, 1], [0.5, 0.5]), 0.5)
        ok = {"success": True, "seconds": 1.0, "images": 1}
        self.assertEqual(rules.canary_safety([ok, ok], POLICY)["status"], "wait")  # 2 images < 3
        self.assertEqual(rules.canary_safety([ok, ok, ok], POLICY)["status"], "pass")
        self.assertEqual(rules.canary_safety([ok, ok, dict(ok, success=False)], POLICY)["status"], "refuse")
        self.assertEqual(rules.canary_safety([ok, ok, dict(ok, seconds=30)], POLICY)["status"], "refuse")
        good = [(0, 0.2), (0, 0.3), (0, 0.1), (1, 0.8), (1, 0.7), (1, 0.9)]
        weak = [(0, 0.6), (0, 0.3), (0, 0.7), (1, 0.4), (1, 0.5), (1, 0.9)]
        self.assertEqual(rules.ab_quality({"champion": good[:4], "challenger": good}, POLICY)["status"], "wait")
        self.assertEqual(rules.ab_quality({"champion": weak, "challenger": good}, POLICY)["winner"], "challenger")
        self.assertEqual(rules.ab_quality({"champion": good, "challenger": weak}, POLICY)["winner"], "champion")

    def test_strategy_moves_from_canary_to_ab_then_decides_alone(self):
        passed, waiting, refused = {"status": "pass"}, {"status": "wait"}, {"status": "refuse"}
        validation = {"champion": 0.70, "challenger": 0.72}

        def act(*a):
            return rules.strategy_action(*a)["action"]

        self.assertEqual(act("canary", waiting, None, 0, validation, POLICY), "wait")
        self.assertEqual(act("canary", passed, None, 0, validation, POLICY), "start_ab")
        self.assertEqual(act("canary", refused, None, 0, validation, POLICY), "rollback")
        self.assertEqual(
            act("ab", passed, {"status": "measured", "winner": "challenger"}, 1, validation, POLICY), "promote"
        )
        self.assertEqual(
            act("ab", passed, {"status": "measured", "winner": "champion"}, 1, validation, POLICY), "rollback"
        )
        self.assertEqual(act("ab", passed, {"status": "wait"}, 1, validation, POLICY), "wait")
        self.assertEqual(act("ab", passed, {"status": "wait"}, 25, validation, POLICY), "promote")  # repli
        self.assertEqual(
            act("ab", passed, {"status": "wait"}, 25, {"champion": 0.7, "challenger": 0.6}, POLICY), "rollback"
        )
        self.assertEqual(
            act("ab", refused, {"status": "measured", "winner": "challenger"}, 1, validation, POLICY), "rollback"
        )

    def test_canary_starts_once_only_for_rule_selected_challenger(self):
        state = {"champion": "a", "catalog_challenger": "b", "catalog_challenger_selected": True, "decided": []}
        self.assertTrue(rules.canary_should_start(state))
        self.assertFalse(rules.canary_should_start(dict(state, decided=["b"])))  # déjà essayé
        self.assertFalse(rules.canary_should_start(dict(state, catalog_challenger_selected=False)))  # ancienne v4
        self.assertFalse(rules.canary_should_start(dict(state, challenger="b")))  # déjà en cours
        self.assertFalse(rules.canary_should_start(dict(state, catalog_challenger=None)))

    def test_registry_deploy_keeps_decisions_and_marks_rule_selected_challenger(self):
        from adhd.registry_deployment import deploy_from_registry

        wanted = {
            "champion": SimpleNamespace(version="3", run_id="run3", tags={}),
            "challenger": SimpleNamespace(version="5", run_id="run5", tags={"selection": "regle"}),
        }
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with (
                patch("adhd.registry_deployment.root", return_value=base),
                patch("adhd.registry_deployment.client"),
                patch("adhd.registry_deployment.desired_versions", return_value=wanted),
                patch("adhd.registry_deployment.fetch_release", side_effect=lambda c, v: "local" + v.version),
                patch("adhd.registry_deployment.event"),
                patch("adhd.service.state", return_value={"decided": ["local4"]}),
                patch("adhd.service.load", return_value=(None, {"validation": metrics(0.70)})),
                patch("adhd.utils.settings", return_value=POLICY),
            ):
                applied = deploy_from_registry()
        self.assertEqual(applied["decided"], ["local4"])
        self.assertTrue(applied["catalog_challenger_selected"])
        self.assertTrue(rules.canary_should_start(applied))

    def test_evidently_runs_daily_in_its_own_container_without_human(self):
        import pandas as pd
        from adhd import drift_report

        compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
        service = compose["services"]["drift-report"]
        self.assertNotIn("profiles", service)  # démarre avec le reste, plus de commande manuelle
        self.assertEqual(service["command"][-1], "worker")
        self.assertEqual(service["restart"], "unless-stopped")
        dag = (ROOT / "dags/pipeline.py").read_text()
        self.assertIn("def drift_report()", dag)
        self.assertIn('"kind": "drift_report"', dag)
        flow = (ROOT / "adhd/flow.py").read_text()
        self.assertIn("kind!='drift_report'", flow)  # le worker principal ne prend pas ces tâches
        few = pd.DataFrame([["KKI", 0.1, 0.2, 0.3, 0.4]], columns=["hopital", *drift_report.COLUMNS])
        with (
            patch.object(drift_report, "reference_table", return_value=few),
            patch.object(drift_report, "current_table", return_value=few),
        ):
            self.assertEqual(drift_report.main()["status"], "not_enough_images")  # pas d'échec, on attend

    def test_costs_are_steered_before_each_training(self):
        from adhd.costs import estimate

        rates = {
            "gpu_hours_per_training": 1.5,
            "kaggle_gpu_quota_hours_per_week": 30,
            "monthly_budget_eur": 2.0,
            "cloud_gpu_eur_per_hour": 0.6,
            "local_power_watts": 65,
            "electricity_eur_per_kwh": 0.25,
            "grid_gco2_per_kwh": 60,
            "cloud_cpu_eur_per_hour": 0.1,
            "gpu_hours_training": 1.5,
        }
        now = 1_800_000_000
        sent = [{"stage": "submitted", "at": now - 3600}, {"stage": "requested", "at": now - 3700}]
        spend = rules.training_spend(sent, now, rates)
        self.assertEqual(spend["gpu_hours_week"], 1.5)
        self.assertEqual(spend["month_eur"], 0.9)
        self.assertEqual(rules.budget_decision(spend, rates), "ok")  # 0,90 € + 0,90 € = 1,80 € ≤ 2 €
        self.assertEqual(rules.budget_decision(dict(spend, monthly_budget_eur=1.0), rates), "monthly_budget")
        self.assertEqual(rules.budget_decision(dict(spend, monthly_budget_eur=5.0), rates), "ok")
        self.assertEqual(
            rules.budget_decision(dict(spend, gpu_hours_week=29.0, monthly_budget_eur=5.0), rates), "gpu_quota"
        )
        result = estimate([], rates, spend=spend)
        self.assertEqual(result["training_gpu_hours"], 3.0)  # session initiale + 1 envoi
        self.assertEqual(result["pilotage"]["gpu_quota_hours_week"], 30.0)

    def test_out_of_distribution_is_flagged_automatically(self):
        reference = {
            "keys": ["mean", "std", "p90", "occupied"],
            "mean": [0.3, 0.2, 0.6, 0.4],
            "std": [0.05, 0.05, 0.05, 0.05],
        }
        self.assertFalse(
            rules.out_of_distribution({"mean": 0.31, "std": 0.21, "p90": 0.58, "occupied": 0.41}, reference, 4)[0]
        )
        flagged, z = rules.out_of_distribution({"mean": 0.9, "std": 0.2, "p90": 0.6, "occupied": 0.4}, reference, 4)
        self.assertTrue(flagged)
        self.assertGreater(z, 4)
        sql = (ROOT / "sql.sql").read_text()
        self.assertIn("ADD COLUMN IF NOT EXISTS out_of_distribution", sql)  # base existante mise à jour sans perte

    def test_team_rules_and_quality_gate_are_enforced(self):
        import json
        import sys

        workflow = (ROOT / ".github/workflows/pipeline.yml").read_text()
        self.assertIn("python tests/quality_gate.py", workflow)  # avant les tests Docker
        protection = json.loads((ROOT / ".github/branch_protection.json").read_text())
        self.assertEqual(protection["required_status_checks"]["contexts"], ["test"])
        self.assertFalse(protection["allow_force_pushes"])
        self.assertIn("@", (ROOT / ".github/CODEOWNERS").read_text())
        sys.path.insert(0, str(ROOT / "tests"))
        import quality_gate

        self.assertEqual(quality_gate.check(), [])
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(quality_gate, "ROOT", Path(directory)),
                patch.object(quality_gate, "tracked_files", return_value=[Path(directory) / "data/scan.nii.gz"]),
            ):
                (Path(directory) / "requirements.txt").write_text("numpy\n")
                problems = quality_gate.check()
        self.assertTrue(any("fichier interdit" in p for p in problems))
        self.assertTrue(any("non figée" in p for p in problems))
        self.assertTrue(any("CODEOWNERS" in p for p in problems))

    def test_pull_request_robot_review_names_roles_and_risks(self):
        import sys

        sys.path.insert(0, str(ROOT / "tests"))
        import pr_review

        text = pr_review.review(["adhd/identity.py", "configs/service.yaml", "adhd/train.py"])
        self.assertIn("Conformité (RGPD, sécurité)", text)
        self.assertIn("Science des données / ML", text)
        self.assertIn("Seuils de service modifiés", text)
        self.assertIn("Pseudonymisation touchée", text)
        self.assertIn("sans test modifié", text)
        self.assertIn("robot", text)
        self.assertIn("aucun point particulier", pr_review.review(["docs/equipe.md"]))
        workflow = yaml.safe_load((ROOT / ".github/workflows/review.yml").read_text())
        self.assertIn("pull_request", workflow.get("on", workflow.get(True)))

    def test_model_card_is_readable_and_complete(self):
        from adhd.model_card import render

        manifest = {
            "architecture": "resnet3d",
            "mlflow_version": 5,
            "mlflow_run": "abcdef123456",
            "threshold": 0.5,
            "validation": {"roc_auc": 0.704, "sensitivity": 0.667, "specificity": 0.535, "balanced_accuracy": 0.601},
        }
        text = render(manifest)
        for expected in (
            "version 5",
            "0,704",
            "Usage interdit",
            "hors distribution",
            "canary",
            "Par une règle",
        ):
            self.assertIn(expected, text)
        self.assertNotIn("{", text)  # lisible : plus de JSON brut
        self.assertNotIn("Tests réservés", text)  # plus d'évaluation sur les tests réservés
        architecture = (ROOT / "docs/architecture.md").read_text()
        self.assertIn("Ce qui se déclenche tout seul", architecture)

    def test_technology_watch_is_continuous_and_tested(self):
        watch = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
        ecosystems = {u["package-ecosystem"]: u["schedule"]["interval"] for u in watch["updates"]}
        self.assertEqual(ecosystems, {"pip": "weekly", "docker": "weekly", "github-actions": "weekly"})
        text = (ROOT / "docs/veille.md").read_text()
        self.assertIn("Ce que la veille a changé", text)
        self.assertIn("Règle d'adoption", text)
        review = yaml.safe_load((ROOT / ".github/workflows/review.yml").read_text())
        self.assertIn("dependabot", review["jobs"]["review"]["if"])  # le robot ne bloque pas la veille

    def test_preflight_reports_every_check_without_stopping(self):
        from adhd import preflight

        self.assertTrue(preflight.check("ok", lambda: "bien")["ok"])
        failed = preflight.check("ko", lambda: 1 / 0)
        self.assertFalse(failed["ok"])
        self.assertIn("ZeroDivisionError", failed["detail"])


if __name__ == "__main__":
    unittest.main()
