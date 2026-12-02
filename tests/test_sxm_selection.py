import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from uni3sim_pro import sxm_cli


class SelectionTests(unittest.TestCase):
    def test_offline_workload_export_matches_the_planned_full_token_input(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "shared.json"
            base = [sys.executable, "-m", "uni3sim_pro", "sxm"]
            cp = subprocess.run([*base, "workload", "--out", str(out)], text=True, capture_output=True, check=False)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            full = json.loads(out.read_text())
            for sku in ("h20-sxm-141gb", "h100-sxm-80gb"):
                plan = json.loads(subprocess.check_output([*base, "plan", "--target", sku]))
                self.assertEqual(plan["workload_sha256"], sxm_cli.digest(full))
            self.assertGreaterEqual(max(len(r["prompt_ids"]) for r in full["requests"]), 2048)

    def test_infeasible_pick_abstention_and_best_feasible_utility(self):
        from uni3sim_pro import sxm_selection

        decide = getattr(sxm_selection, "decision_loss", None)
        self.assertTrue(callable(decide), "missing SLO selection loss")

        def row(ttft, tpot, rate):
            return {"p90_ttft_ns": ttft, "p90_tpot_ns": tpot, "output_tok_s_per_allocated_gpu": rate}

        actual = {"a": row(6, 4, 80), "b": row(5, 4, 100), "c": row(7, 30, 160)}
        predicted = dict(actual, a=row(5, 3, 110))
        value = decide(predicted, actual, 90, 10, 10)
        self.assertEqual((value["chosen"], value["oracle_best"], value["loss_pct"]), ("a", "b", 20))
        self.assertEqual(decide(dict(actual, c=row(9, 9, 150)), actual, 90, 10, 10)["loss_pct"], 100)
        self.assertEqual(
            decide({"a": row(12, 4, 80), "b": row(5, 14, 100), "c": row(7, 30, 160)}, actual, 90, 10, 10)[
                "loss_pct"
            ],
            100,
        )
        self.assertIsNone(decide(predicted, actual, 90, 1, 1)["loss_pct"])


class SessionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.paths = []
        for target in ("h20-sxm-141gb", "h100-sxm-80gb"):
            out = Path(cls.temp.name) / target
            subprocess.run(
                [sys.executable, "-m", "uni3sim_pro", "sxm", "smoke", "--target", target, "--out", str(out)],
                check=True,
                capture_output=True,
            )
            cls.paths.append(out / "sxm-report.json")

    def test_three_messages_trace_observed_dispatch_and_control_is_separate(self):
        report = json.loads(self.paths[0].read_text())
        for row in report["reference_messages"]:
            self.assertEqual(set(row.get("service_by_arm", {})), {"on", "off"})
        m = next(r for r in report["reference_messages"] if r["kind"] == "all_gather")
        self.assertGreater(m["service_by_arm"]["off"][0]["inner_rankmax_p50_ns"], 0)
        for arm in ("on", "off"):
            control = report["control"][arm]
            self.assertEqual(control["status"], "paired")
            self.assertTrue(control["same_output_ids"])
            self.assertNotIn(
                control["control_run_id"], (report["arms"][arm]["train_run"], report["arms"][arm]["eval_run"])
            )

    def test_locked_and_free_errors_use_the_uninstrumented_client_as_denominator(self):
        report = json.loads(self.paths[0].read_text())
        for arm, data in report["arms"].items():
            observed = report["control"][arm]["control"]
            for mode in ("cost_models", "legacy_cost_models"):
                for model in data[mode].values():
                    errors = model.get("uninstrumented_client_errors")
                    self.assertIsNotNone(errors, "missing raw client error baseline")
                    for branch in ("locked_profile", "free"):
                        for metric in ("p90_ttft_ns", "p99_tpot_ns", "output_tok_s", "output_tok_s_per_allocated_gpu"):
                            signed = model["branches"][branch][metric] - observed[metric]
                            self.assertAlmostEqual(errors[branch][metric]["signed"], signed)
                            self.assertAlmostEqual(errors[branch][metric]["percent"], 100 * signed / observed[metric])

    def test_fixture_can_exercise_selection_but_cannot_claim_observed_regret(self):
        out = Path(self.temp.name) / "chosen.json"
        cp = subprocess.run(
            [
                sys.executable,
                "-m",
                "uni3sim_pro",
                "sxm",
                "select",
                "--session",
                *map(str, self.paths),
                "--ttft-ms",
                "5",
                "--tpot-ms",
                "5",
                "--out",
                str(out),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(out.read_text())
        self.assertFalse(data["hardware_run_performed"])
        session = data["sessions"][0]
        self.assertIsNone(session["observed_decisions"])
        self.assertEqual(set(session["fixture_decisions"]), {"operators", "service_adjusted"})
        self.assertEqual(len(session["control_endpoints"]), 4)
        self.assertEqual(
            set(session.get("fixture_legacy_decisions") or {}), {"operators", "service_adjusted"}
        )
        self.assertIsNone(session["observed_loss_change_pp"])
        model = json.loads(self.paths[0].read_text())["arms"]["on"]["legacy_cost_models"]["operators"]
        self.assertIn("first_shape_difference", model)
        self.assertIn("free", model["errors"])

    def test_duplicated_test_session_and_changed_cohort_are_rejected(self):
        select = getattr(sxm_cli, "select_sessions", None)
        self.assertTrue(callable(select), "missing matched session evaluator")
        pair = [json.loads(f.read_text()) for f in self.paths]
        with self.assertRaises(ValueError):
            select([pair, pair], 90, 5.0, 5.0)
        y = copy.deepcopy(pair)
        y[1]["cohort_sha256"] = "other"
        with self.assertRaises(ValueError):
            select([y], 90, 5.0, 5.0)
        pair[0]["control"]["off"] = None
        missing = select([pair], 90, 5.0, 5.0)["sessions"][0]
        self.assertEqual(missing["status"], "missing_uninstrumented_control")
        self.assertIsNone(missing["fixture_decisions"])

    def test_mismatched_control_output_or_unrecognized_evidence_cannot_rank_boards(self):
        pair = [json.loads(f.read_text()) for f in self.paths]
        pair[0]["control"]["on"]["same_output_ids"] = False
        result = sxm_cli.select_sessions([pair], 99, 5, 5)["sessions"][0]
        self.assertEqual(result["status"], "different_output_tokens")
        self.assertIsNone(result["fixture_decisions"])
        for r in pair:
            r["source_kind"] = "unknown"
        with self.assertRaises(ValueError):
            sxm_cli.select_sessions([pair], 99, 5, 5)
