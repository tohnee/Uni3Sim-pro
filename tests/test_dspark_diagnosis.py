import copy
import unittest
from importlib.util import find_spec

from uni3sim_pro.dspark_replay import compare, smoke_input


class PhaseDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.dspark_diagnosis"), "missing phase calibration"
        )
        from uni3sim_pro import dspark_diagnosis

        self.d = dspark_diagnosis
        self.data = smoke_input()
        self.base = compare(self.data, 8)
        self.fixed = self.base["on"]["fixed"]["steps"]

    def timeline(self, steps):
        return {
            "batches": [
                {
                    "batch": i + 1,
                    "members": step["members"],
                    "critical_rank": 0,
                    "critical_gpu_ns": 80,
                    "critical_phase_ns": {"target": 50, "verify": 10, "draft": 20},
                    "schedule_ns": i * 100,
                    "update_begin_ns": i * 100 + 90,
                    "update_end_ns": (i + 1) * 100,
                }
                for i, step in enumerate(steps)
            ]
        }

    def test_profile_prices_training_shape_with_one_critical_rank_and_discloses_fallback(
        self,
    ):
        profile = self.d.PhaseProfile(self.fixed, self.timeline(self.fixed))
        step = self.fixed[0]
        parts = profile.price(step)
        self.assertEqual(
            parts,
            {
                "target": 50,
                "verify": 10,
                "draft": 20,
                "host_residual": 20,
                "coverage": "exact",
            },
        )
        held = copy.deepcopy(step)
        held["members"][0]["before"] += 1
        self.assertEqual(profile.price(held)["coverage"], "scaled")
        bad = self.timeline(self.fixed)
        bad["batches"][0]["members"] = [dict(step["members"][0], id="other")]
        with self.assertRaisesRegex(ValueError, "batch"):
            self.d.PhaseProfile(self.fixed, bad)

    def test_pricing_changes_real_free_schedule_and_recomputes_request_metrics(self):
        def free_price(step):
            return {
                "target": 1000,
                "draft": 1,
                "verify": 1,
                "host_residual": 1,
                "coverage": "exact",
            }

        priced = compare(
            self.data, 8, phase_pricers=dict.fromkeys(("off", "on"), free_price)
        )
        branch = priced["on"]["free"]
        self.assertNotEqual(branch["steps"], self.base["on"]["free"]["steps"])
        self.assertNotEqual(
            [r["members"] for r in branch["steps"]],
            [r["members"] for r in self.base["on"]["free"]["steps"]],
        )
        diag = self.d.branch_statistics(branch)
        for row in diag["per_request"]:
            self.assertAlmostEqual(sum(row["span_parts_ns"].values()), row["span_ns"])
            self.assertEqual(row["span_ns"] / row["decode_intervals"], row["tpot_ns"])
        self.assertAlmostEqual(
            sum(diag["p90_parts_ns"].values()),
            branch["scores"]["inferencex"]["p90_tpot_ns"],
        )
        self.assertEqual(
            diag["window_ns"], branch["scores"]["inferencex"]["duration_ns"]
        )

    def test_reused_holdout_or_board_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "session"):
            self.d.check_split(["a", "b"], ["b", "c"], ("h20", 8), ("h20", 8))
        with self.assertRaisesRegex(ValueError, "hardware|contract"):
            self.d.check_split(["a"], ["b"], ("h20", 8), ("h100", 8))

    def test_stage_holdout_uses_identical_batch_and_returns_signed_phase_error(self):
        timeline = self.timeline(self.fixed)
        profile = self.d.PhaseProfile(self.fixed, timeline)
        remote = copy.deepcopy(timeline)
        remote["batches"][0]["critical_phase_ns"]["target"] += 30
        remote["batches"][0]["critical_gpu_ns"] += 30
        remote["batches"][0]["update_end_ns"] += 30
        result = self.d.phase_residuals(self.fixed, remote, profile)
        self.assertEqual(result["batches"][0]["signed_ns"]["target"], -30)
        self.assertEqual(result["batches"][0]["signed_ns"]["host_residual"], 0)
        self.assertEqual(result["error"]["target"]["absolute_ns_sum"], 30)

    def test_percentile_tail_weights_can_change_between_arms(self):
        arms = {}
        for arm in ("off", "on"):
            b = self.base[arm]["free"]
            arms[arm] = {
                "scores": {"free": b["scores"]["inferencex"]},
                "accounting": {"free": self.d.branch_statistics(b)},
            }
        x = self.d.contrast(arms, "free")
        expected = (
            arms["on"]["scores"]["free"]["p90_tpot_ns"]
            - arms["off"]["scores"]["free"]["p90_tpot_ns"]
        )
        self.assertAlmostEqual(sum(x["p90_tpot_component_delta_ns"].values()), expected)
        self.assertTrue(x["throughput_up_and_tpot_worse"])
        self.assertEqual(x["output_tokens_delta"], 0)
        self.assertLess(x["throughput_window_delta_ns"], 0)

    def test_records_plan_contract_and_rejects_hook_files_in_nohook_session(self):
        import shutil
        import tempfile
        from pathlib import Path

        from uni3sim_pro.dspark_pair import read
        from uni3sim_pro.text_replay import digest

        src = Path(__file__).resolve().parents[1] / "evidence/dspark/http"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "pair"
            shutil.copytree(src, root)
            _, paired, _, contract = self.d._load_pair(root)
            metadata = self.d.experiment_metadata(root, paired, contract)
            self.assertEqual(
                metadata["holdout_plan_sha256"],
                digest(read(root / "on-observed" / "plan.json")),
            )
            self.assertEqual(
                (
                    metadata["budget"],
                    metadata["cap"],
                    metadata["max_len"],
                    metadata["dspark_k"],
                ),
                (32, 4, 4096, 5),
            )
            self.assertEqual(metadata["revision"], paired["revision"])
            for name in (
                "phases-rank-7.jsonl",
                "phases-scheduler.jsonl",
                "scheduler.drafts.jsonl",
            ):
                p = root / "on-control" / name
                p.touch()
                with self.assertRaisesRegex(ValueError, "control"):
                    self.d._load_pair(root)
                p.unlink()
