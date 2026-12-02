import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MODEL = "zai-org/GLM-5.3-Flash"
REV = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"


def plan():
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REV,
        "modality": "text",
        "speculative_tokens": 0,
        "source_kind": "synthetic_fixture",
        "requests": [
            {"id": "A", "at_ns": 0, "prompt_ids": [1, 2, 3], "output_ids": [21, 22]},
            {"id": "B", "at_ns": 0, "prompt_ids": [4, 5], "output_ids": [24, 25, 26]},
        ],
        "steps": [
            {"members": [{"id": key, "before": before, "scheduled": n}]}
            for key, before, n in [
                ("B", 0, 2),
                ("B", 2, 1),
                ("B", 3, 1),
                ("A", 0, 2),
                ("A", 2, 1),
                ("A", 3, 1),
            ]
        ],
    }


class GlmReplayTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "uni3sim_pro", "glm", *map(str, args)],
            capture_output=True,
            check=False,
            text=True,
        )

    def test_fixed_order_and_free_chunked_prefill_on_one_cohort(self):
        from uni3sim_pro.glm_cli import simulate

        d = simulate(plan(), 4, budget=4, cap=2)
        self.assertFalse(d["hardware_run_performed"])
        self.assertEqual(d["free_backend"], "uni3sim.ConformanceBackend")
        self.assertEqual(d["first_shape_difference"]["index"], 0)
        self.assertEqual([m["id"] for m in d["fixed"]["steps"][0]["members"]], ["B"])
        self.assertEqual(
            [(m["id"], m["scheduled"]) for m in d["free"]["steps"][0]["members"]],
            [("A", 3), ("B", 1)],
        )
        for name in ("fixed", "free"):
            b = d[name]
            self.assertEqual(b["scores"]["inferencex"]["output_tokens"], 5)
            self.assertEqual(b["trace"]["allocated_gpus"], 4)
            self.assertGreater(b["peak_state_bytes_per_rank"], 0)
            self.assertTrue(
                all(s["cost_ns"] > 0 and "routing" in s["work"] for s in b["steps"])
            )
            self.assertEqual(
                [r["chunks"][-1][0] for r in b["trace"]["requests"]],
                [r["complete_ns"] for r in b["trace"]["requests"]],
            )
        self.assertAlmostEqual(
            d["free_minus_fixed"]["p90_ttft_ns"],
            d["free"]["scores"]["inferencex"]["p90_ttft_ns"]
            - d["fixed"]["scores"]["inferencex"]["p90_ttft_ns"],
        )

    def test_invalid_fixed_ledger_and_out_of_contract_captures_rejected(self):
        from uni3sim_pro.glm_cli import simulate

        cases = []
        for key, value in [
            ("model", "Qwen"),
            ("speculative_tokens", 1),
            ("modality", "video"),
            ("revision", "main"),
        ]:
            d = plan()
            d[key] = value
            cases.append(d)
        for key, val in [
            ("before", 1),
            ("scheduled", 3),
            ("phase", "decode"),
            ("generated", 2),
        ]:
            d = plan()
            d["steps"][0]["members"][0][key] = val
            cases.append(d)
        d = plan()
        d["steps"].pop()
        cases.append(d)
        d = plan()
        d["steps"][0]["members"] *= 2
        cases.append(d)
        d = plan()
        d["requests"][0]["id"] = "B"
        cases.append(d)
        for d in cases:
            with self.subTest(data=d), self.assertRaises(ValueError):
                simulate(d, 8, budget=4, cap=2)

    def test_no_fixed_schedule_or_silent_hardware_comparison_for_client_only_input(
        self,
    ):
        from uni3sim_pro.glm_cli import simulate

        d = plan()
        d.pop("steps")
        d.update(source_kind="external_workload")
        with self.assertRaises(ValueError):
            simulate(d, 4)
        pred = simulate(d, 8, fixed=False)
        self.assertIsNone(pred["fixed"])
        self.assertIsNone(pred["first_shape_difference"])
        self.assertIsNone(pred["free_minus_fixed"])
        self.assertFalse(pred["hardware_run_performed"])

    def test_fixed_start_waits_for_all_arrivals_and_enforces_state_budget(self):
        from uni3sim_pro.glm_cli import simulate

        d = plan()
        d["requests"][1]["at_ns"] = 700000
        r = simulate(d, 4, budget=4)
        self.assertEqual(r["fixed"]["steps"][0]["start_ns"], 700000)
        with self.assertRaisesRegex(ValueError, "state"):
            simulate(d, 4, budget=4, state_limit_bytes=1)

    def test_fixed_world_and_scheduled_origin_preserved(self):
        from uni3sim_pro.glm_cli import simulate

        d = plan()
        d["world_size"] = 8
        with self.assertRaisesRegex(ValueError, "world"):
            simulate(d, 4)
        d["requests"][0].update(scheduled_at_ns=10, at_ns=2040)
        predicted = simulate(d, 4, fixed=False)
        a = next(r for r in predicted["free"]["trace"]["requests"] if r["id"] == "A")
        self.assertEqual((a["scheduled_ns"], a["issue_ns"]), (10, 2040))
        d["requests"][0]["scheduled_at_ns"] = 2041
        with self.assertRaises(ValueError):
            simulate(d, 4, fixed=False)

    def test_client_error_reads_trace_with_same_tp_and_token_ids(self):
        from copy import deepcopy

        from uni3sim_pro.glm_cli import simulate

        d = plan()
        d.update(source_kind="external_schedule", world_size=4)
        workload = {k: deepcopy(v) for k, v in d.items() if k != "steps"}
        workload.update(source_kind="external_workload")
        trace = {
            "schema": 1,
            "endpoint": "client",
            "window_start_ns": 10,
            "window_end_ns": 125,
            "allocated_gpus": 4,
            "output_denominator_gpus": 4,
            "final_query_id": "A",
            "requests": [],
        }
        for r in d["requests"]:
            n = len(r["output_ids"])
            trace["requests"].append(
                {
                    "id": r["id"],
                    "status": "ok",
                    "scheduled_ns": 10,
                    "issue_ns": 10,
                    "complete_ns": 125,
                    "input_tokens": len(r["prompt_ids"]),
                    "chunks": [[40, 1], [120, n - 1]],
                }
            )
        client = {"world_size": 4, "workload": workload, "client_trace": trace}
        data = simulate(d, 4, client=client)
        comparison = data["client_comparison"]
        self.assertEqual(comparison["endpoint"], "client")
        for name in ("fixed", "free"):
            predicted = data[name]["scores"]["inferencex"]["p90_ttft_ns"]
            self.assertEqual(
                comparison["errors"]["inferencex"][name]["p90_ttft_ns"]["signed"],
                predicted - 30,
            )
        for key, value in (
            ("world_size", 8),
            ("workload", dict(workload, requests=[])),
        ):
            with self.assertRaises(ValueError):
                simulate(d, 4, client=dict(client, **{key: value}))
        inconsistent = deepcopy(client)
        inconsistent["client_trace"]["requests"][0]["chunks"][0][1] += 1
        with self.assertRaises(ValueError):
            simulate(d, 4, client=inconsistent)

    def test_smoke_export_replay_and_input_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            trace = p / "schedule.json"
            a = p / "smoke.json"
            b = p / "again.json"
            for cmd in (
                ("smoke", "--trace-out", trace, "--out", a),
                ("replay", "--trace", trace, "--out", b),
            ):
                cp = self.run_cli(*cmd, "--world-size", "8")
                self.assertEqual(cp.returncode, 0, cp.stderr)
            rep = json.loads(a.read_text())
            self.assertEqual(rep, json.loads(b.read_text()))
            self.assertTrue(rep["workload_sha256"] and rep["schedule_sha256"])
            self.assertFalse(rep["hardware_run_performed"])
            self.assertEqual(rep["model"], MODEL)
