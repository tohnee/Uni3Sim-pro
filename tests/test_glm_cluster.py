import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class GLMClusterContractTests(unittest.TestCase):
    def test_remapped_physical_ranks_and_repeated_buses(self):
        from uni3sim_pro.tp2_cli import physical_pci

        for n in (4, 8):
            listing = "\n".join(f"GPU-uid{i}, pci{i}" for i in range(n))
            uuids = [f"uid{i}" for i in reversed(range(n))]
            self.assertEqual(
                physical_pci(uuids, listing, world_size=n),
                [f"pci{i}" for i in reversed(range(n))],
            )
            with self.assertRaises(ValueError):
                physical_pci(uuids, listing.replace("pci1", "pci0"), world_size=n)

    def plan(self, sku, tp, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan.json"
            proc = subprocess.run(
                ["bash", "scripts/glm-cluster.slurm", "plan", sku, str(tp), str(out)],
                cwd=ROOT,
                env={**os.environ, "GLM_PYTHON": sys.executable, **(env or {})},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(out.read_text())

    def test_matrix_separates_micro_support_from_full_snapshot_fit(self):
        for sku, tp, supported in [
            ("h100-sxm-80gb", 4, False),
            ("h100-sxm-80gb", 8, True),
            ("h20-sxm-141gb", 4, True),
            ("h20-sxm-141gb", 8, True),
        ]:
            p = self.plan(sku, tp)
            self.assertEqual(p["fits_recipe_budget"], supported)
            self.assertFalse(p["hardware_run_performed"])
            self.assertEqual(p["world_size"], tp)
            self.assertTrue(
                {
                    "kda_recurrence",
                    "pooled_sparse_mla",
                    "moe_router",
                    "expert_mlp_shard",
                    "tp_all_reduce",
                }.issubset(p["microbenchmarks"])
            )

    def test_text_only_nonspeculative_hopper_launch_and_opt_in_journal(self):
        p = self.plan("h20-sxm-141gb", 4, {"UNI3SIM_GLM_JOURNAL": ""})
        cmd = p["serve_argv"]
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "4")
        self.assertIn("--language-model-only", cmd)
        self.assertIn("--no-async-scheduling", cmd)
        self.assertIn("--no-enable-prefix-caching", cmd)
        self.assertNotIn("--speculative-config", cmd)
        self.assertNotIn("--scheduler-cls", cmd)
        self.assertEqual(p["serve_env"]["VLLM_USE_RUST_FRONTEND"], "0")
        self.assertEqual(cmd[cmd.index("--tokenizer-mode") + 1], "auto")
        self.assertNotIn("fp8", cmd[cmd.index("--kv-cache-dtype") + 1])
        trace = self.plan(
            "h100-sxm-80gb", 8, {"UNI3SIM_GLM_JOURNAL": "/tmp/rankless.jsonl"}
        )
        self.assertIn(
            "uni3sim_pro.glm_scheduler.GLMTraceScheduler", trace["serve_argv"]
        )

    def test_full_model_h100_four_refuses_before_touching_cuda_or_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "unused"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.glm_probe",
                    "serve",
                    "--target",
                    "h100-sxm-80gb",
                    "--tp",
                    "4",
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("386 GB", p.stderr)
            self.assertFalse(out.exists())
