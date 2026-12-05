"""Optional 8-process CPU test, run with a PyTorch interpreter."""

import gzip
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class GlooPriceTest(unittest.TestCase):
    def test_real_cpu_collectives_are_accepted_when_the_byte_schedule_matches(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "positive"
            r = subprocess.run(
                [sys.executable, "-m", "scripts.probe_tp8_prices", "--out", str(out)],
                check=False,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(r.returncode, 0, r.stderr.decode())
            result = json.loads((out / "report.json").read_text())
            self.assertEqual(result["process_count"], 8)
            self.assertEqual(result["source_kind"], "cpu_gloo")
            self.assertFalse(result["gpu_run_performed"])
            from uni3sim_pro.tp8_price_audit import audit_prices

            with gzip.open(out / "raw.json.gz") as f:
                raw = json.load(f)
            for m, n in [("ds41", 94), ("qwen4", 83)]:
                model = result["models"][m]
                inputs = raw[m]
                self.assertEqual(
                    model["audit"], audit_prices([inputs["graph"]], [inputs["ranks"]])
                )
                self.assertEqual(model["audit"]["small"]["usable_group_samples"], n)
                self.assertEqual(model["audit"]["small"]["excluded_calls"], {})
                self.assertTrue(model["all_tensors_verified"])
                self.assertTrue(all(p["ns"] > 0 for p in model["audit"]["prices"]))
