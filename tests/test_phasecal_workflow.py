"""Offline site pair, single arrival cohort and physically separate calibration profiles."""

import copy
import os
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def report(sku):
    return {
        "target": sku,
        "experiment": {
            "dspark_k": 5,
            "budget": 512,
            "cap": 4,
            "max_len": 4096,
            "model": "1017",
            "revision": "fixed",
            "holdout_plan_sha256": "a" * 64,
        },
        "world_size": 8,
        "engram_placement": "host",
        "hardware_run_performed": False,
        "planned_arrival_sha256": "a" * 64,
        "arms": {
            m: {
                "scores": {
                    b: {
                        "p90_ttft_ns": 110,
                        "p90_tpot_ns": 23,
                        "output_tok_s": 15,
                        "output_tokens": 12,
                    }
                    for b in ("fixed", "free", "observed", "control")
                }
            }
            for m in ("off", "on")
        },
    }


class PhasecalWorkflowTests(unittest.TestCase):
    def test_same_plan_order_and_resources_for_both_slurm_allocations(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            mock = d / "sbatch"
            mock.write_text('#!/bin/sh\necho "$@" >> "$CALLS"\nexit 19\n')
            mock.chmod(0o755)
            cmd = ["bash", "scripts/run-dspark-hopper.sh", str(d / "run")]
            env = dict(
                os.environ,
                H20_QUEUE="q20",
                H100_QUEUE="q100",
                PATH=str(d) + ":" + os.environ["PATH"],
                CALLS=str(d / "calls"),
            )
            p = subprocess.run(
                cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False
            )
            self.assertEqual(p.returncode, 19, p.stderr)
            call = (d / "calls").read_text()
            for flag in (
                "--wait",
                "--gpus=8",
                "q20",
                "dspark-phasecal.slurm",
                "h20-sxm-141gb",
            ):
                self.assertIn(flag, call)
            self.assertNotIn("q100", call)
            self.assertTrue((d / "run" / "arrivals.json").is_file())

    def test_board_comparison_rejects_cross_cohort_and_fake_gpu_results(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.phasecal_boards"), "missing matched board evaluation"
        )
        from uni3sim_pro.phasecal_boards import compare_platforms

        h20 = report("h20-sxm-141gb")
        h100 = report("h100-sxm-80gb")
        self.assertFalse(compare_platforms(h20, h100)["hardware_run_performed"])
        for key, bad in (
            ("target", "h20-sxm-141gb"),
            ("engram_placement", "device"),
            ("world_size", 4),
            ("planned_arrival_sha256", "wrong"),
            ("experiment", dict(h100["experiment"], dspark_k=1)),
            ("hardware_run_performed", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_platforms(h20, dict(copy.deepcopy(h100), **{key: bad}))
