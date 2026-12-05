import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ComparisonTest(unittest.TestCase):
    def test_qwen4_command_exports_mtp_off_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "q.json"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "qwen4",
                    "smoke",
                    "--resource-timeline",
                    "--out",
                    str(dest),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            result = json.loads(dest.read_text())
            self.assertEqual(result["model"], "Qwen/Qwen4-35B-A3B")
            self.assertEqual(result["speculative_tokens"], 0)
            self.assertGreater(result["free"]["resource_summary"]["event_count"], 0)

    def test_comparison_replays_identical_arrivals_and_retains_full_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.compare_state_timelines",
                    "--world-size",
                    "8",
                    "--out",
                    str(dest),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            summary = json.loads((dest / "summary.json").read_text())
            requests = []
            for model in ("ds41", "qwen4"):
                trace = json.loads((dest / (model + "-trace.json")).read_text())
                requests.append(trace["requests"])
                raw = gzip.decompress((dest / (model + ".json.gz")).read_bytes())
                result = json.loads(raw)
                self.assertEqual(result["workload_sha256"], summary["workload_sha256"])
                self.assertEqual(result["schedule_sha256"], summary["schedule_sha256"])
                self.assertFalse(result["hardware_run_performed"])
                self.assertEqual(result["first_shape_difference"]["index"], 0)
                for mode in ("fixed", "free"):
                    row = summary["models"][model][mode]
                    self.assertEqual(row["output_tokens"], 8)
                    self.assertEqual(
                        row["p90_ttft_ns"],
                        result[mode]["scores"]["inferencex"]["p90_ttft_ns"],
                    )
                    self.assertEqual(
                        row["p90_tpot_ns"],
                        result[mode]["scores"]["inferencex"]["p90_tpot_ns"],
                    )
                    self.assertAlmostEqual(
                        row["output_tok_s"], 8e9 / row["duration_ns"]
                    )
                    self.assertEqual(
                        result[mode]["steps"][-1]["resource_timeline"][
                            "live_state_keys"
                        ],
                        0,
                    )
            self.assertEqual(requests[0], requests[1])

    def test_long_context_fixture_crosses_budget_and_preserves_token_accounting(self):
        from scripts.compare_state_timelines import compare

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            compare(dest, 8, None, fixture="boundary")
            for model in ("ds41", "qwen4"):
                t = json.loads((dest / (model + "-trace.json")).read_text())
                self.assertEqual(len(t["requests"][0]["prompt_ids"]), 2051)
                r = json.loads(
                    gzip.decompress((dest / (model + ".json.gz")).read_bytes())
                )
                for mode in ("fixed", "free"):
                    self.assertEqual(
                        r[mode]["scores"]["inferencex"]["output_tokens"], 8
                    )
                    steps = r[mode]["steps"]
                    self.assertEqual(
                        steps[-1]["resource_timeline"]["live_state_keys"], 0
                    )
                    e = [
                        e for step in steps for e in step["resource_timeline"]["events"]
                    ]
                    self.assertTrue(
                        any(
                            key[0] == "long" and key[-1] >= 512
                            for v in e
                            for key in v["reads"]
                        )
                    )
                    if model == "ds41":
                        self.assertTrue(
                            any(s[1] == "csa2_kv" for v in e for s in v["reads"])
                        )

    def test_host_rate_can_move_prefetch_onto_the_critical_path(self):
        from scripts.compare_state_timelines import compare

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            compare(p, 8, None, host_gbytes_s=0.001)
            rows = json.loads((p / "summary.json").read_text())["models"]
            for m in rows.values():
                for mode in ("fixed", "free"):
                    r = m[mode]["resource_summary"]
                    self.assertGreater(r["critical_ns"]["host"], 0)
                    self.assertEqual(sum(r["critical_ns"].values()), r["priced_ns"])
