import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class TransportTests(unittest.TestCase):
    def test_managed_http_stream_merges_engine_and_two_independent_workers(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "trace"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "tp2",
                    "transport-smoke",
                    "--out",
                    str(out),
                    "--target",
                    "h20",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            raw = json.loads((out / "capture.json").read_text())
            self.assertEqual(raw["kind"], "synthetic_fixture")
            heads = [json.loads((out / (f"rank-{i}.jsonl")).read_text().splitlines()[0]) for i in range(2)]
            self.assertNotEqual(heads[0]["pid"], heads[1]["pid"])
            self.assertEqual(len(raw["requests"]), 2)
            for r in raw["requests"]:
                self.assertEqual(sum(len(ids) for _, ids in r["chunks"]), 4)
            self.assertEqual(len(raw["steps"]), 8)
            self.assertEqual(len(raw["steps"][0]["rank_steps"]), 2)
            self.assertEqual(raw["steps"][0]["rank_steps"][0]["ops"][-1]["kind"], "all_gather")
            self.assertEqual(json.loads((out / "run.json").read_text())["state"], "complete")
