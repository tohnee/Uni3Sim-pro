import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = "scripts/tp8-perturbation.slurm"
H20, H100 = "h20-sxm-141gb", "h100-sxm-80gb"
LEVELS = {"none", "light", "full"}


def read(p):
    return json.loads(p.read_text())


def call(dest, sku, *opts):
    env = {
        **os.environ,
        "SIM_PYTHON": sys.executable,
        "UNI3SIM_PHASECAL": "1",
        "UNI3SIM_RANK_CAPTURE": "1",
        "UNI3SIM_LIGHT_CAPTURE": "1",
        "UNI3SIM_RANK_PROFILE_BATCHES": "1",
        "UNI3SIM_DS41_JOURNAL": "BAD",
        "UNI3SIM_QWEN4_JOURNAL": "BAD",
    }
    return subprocess.run(
        ["bash", CLI, "both", sku, str(dest), *opts],
        check=False,
        env=env,
        text=True,
        capture_output=True,
    )


class PlanTest(unittest.TestCase):
    def test_balanced_modes_and_no_extraneous_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sku in (H20, H100):
                dest = Path(tmp) / sku
                run = call(dest, sku, "--dry-run", "--disable-custom-all-reduce")
                self.assertEqual(run.returncode, 0, run.stderr)
                spec = read(dest / "pipeline.json")
                self.assertEqual(spec["families"], ["ds41", "qwen4"])
                for family in spec["families"]:
                    permutations = []
                    for phase in ("train", "holdout"):
                        orders = spec["orders"][phase]
                        self.assertEqual(len(orders), 3)
                        self.assertTrue(
                            all(
                                set(order) == LEVELS
                                for order in zip(*orders, strict=True)
                            )
                        )
                        permutations.extend(map(tuple, orders))
                        for r in range(3):
                            for level in LEVELS:
                                data = read(
                                    dest
                                    / family
                                    / f"{phase}-{r}"
                                    / level
                                    / "launch.json"
                                )
                                argv = data["serve_argv"]
                                self.assertEqual(
                                    "--worker-cls" in argv, level == "full"
                                )
                                self.assertEqual(
                                    "--scheduler-cls" in argv, level != "none"
                                )
                                if level != "none":
                                    self.assertIn(
                                        "rank_scheduler",
                                        argv[argv.index("--scheduler-cls") + 1],
                                    )
                                self.assertNotIn("--speculative-config", argv)
                                self.assertIn("--disable-custom-all-reduce", argv)
                                self.assertEqual(data["rank_capture"], level == "full")
                    self.assertEqual(len(set(permutations)), 6)

    def test_leaked_prompt_or_bad_rounds_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            for option in (
                ["--rounds", "0"],
                ["--holdout-plan", "config/rank-smoke-plan.json"],
            ):
                self.assertNotEqual(call(dest, H20, "--dry-run", *option).returncode, 0)
                self.assertFalse(dest.exists())


class RunTest(unittest.TestCase):
    def test_three_independent_worker_pools_and_scheduler_vs_tensor_observers(self):
        from scripts.tp8_perturbation import arguments, capture_phase, prepare

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            a = arguments(["qwen4", H100, str(dest), "--rounds", "1", "--cpu"])
            spec = prepare(a)
            capture_phase(a, spec, "qwen4", "train")
            prev = 0
            worker_pids = set()
            for level in ("none", "light", "full"):
                f = dest / "qwen4/train-0" / level
                run = read(f / "session.json")
                self.assertFalse(run["hardware_run_performed"])
                self.assertEqual(run["capture_level"], level)
                self.assertEqual(run["rank_capture"], level == "full")
                self.assertLess(prev, run["started_ns"])
                prev = run["finished_ns"]
                server = read(f / "server.json")
                pids = set(server["worker_pids"])
                self.assertEqual(len(pids), 8)
                self.assertTrue(worker_pids.isdisjoint(pids))
                worker_pids.update(pids)
                self.assertEqual(
                    (f / "scheduler-batches.jsonl").exists(), level != "none"
                )
                self.assertEqual(
                    len(list(f.glob("rank-*.jsonl"))), 8 if level == "full" else 0
                )
                self.assertEqual((f / "replay.json").exists(), level != "none")
                self.assertEqual(
                    read(f / "client.json")["clock_domain"], "cpu-loopback-host"
                )
                self.assertEqual(
                    read(f / "warmup-client.json")["session_id"], run["session_id"]
                )

    def test_same_decision_construction_without_hook_copies(self):
        from unittest.mock import patch

        from tests.qwen4_observe_fixture import prepare_observations
        from tests.test_qwen4_observe import Tensor

        members = [{"id": "a", "before": 8, "scheduled": 1}]
        full = prepare_observations(True)
        silent = prepare_observations(False)
        received = []
        orig = Tensor.__init__

        def initialize(obj, value):
            received.append(value)
            orig(obj, value)

        with (
            patch.object(Tensor, "__init__", initialize),
            patch.object(Tensor, "clone", side_effect=AssertionError),
        ):
            self.assertIsNone(silent(members))
        raw = full(members)
        self.assertEqual(len(received), 60)
        self.assertEqual(received[0][0][:2], raw["qsa"]["3"][0])
        self.assertEqual(received[-1][0], raw["moe"]["39"][0])


class FreezeTest(unittest.TestCase):
    def test_fit_inputs_and_artifact_tamper_or_early_holdout_rejected(self):
        from scripts.tp8_perturbation import arguments, prepare, seal, unseal

        for name in (
            "artifact.json",
            "train-0/none/client.json",
            "holdout-123",
            "freeze.json",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "data"
                spec = prepare(
                    arguments(["ds41", H20, str(src), "--cpu", "--rounds", "1"])
                )
                root = src / "ds41"
                self.assertRaises(ValueError, seal, root, spec, {})
                d = root / "train-0"
                for level in LEVELS:
                    dest = d / level
                    dest.mkdir(parents=True)
                    (dest / "client.json").write_text("{}")
                if name.startswith("holdout"):
                    (root / name).mkdir()
                    self.assertRaises(ValueError, seal, root, spec, {})
                    continue
                artifact = {"model": "trial"}
                token = seal(root, spec, artifact)
                self.assertEqual(artifact, unseal(root, spec, token))
                with (root / name).open("a") as f:
                    f.write(" ")
                self.assertRaises(ValueError, unseal, root, spec, token)

    def test_real_start_finish_time_on_correct_side_of_freeze(self):
        from scripts.tp8_perturbation import verify_time

        a = {"started_ns": 5, "finished_ns": 45}
        b = {"window_start_ns": 25, "window_end_ns": 39}
        w = {"window_start_ns": 8, "window_end_ns": 20}
        self.assertEqual(verify_time(a, w, b, 0, 50, "train"), 45)
        for prev, sealed, phase in (
            (10, 50, "train"),
            (3, 44, "train"),
            (3, 9, "holdout"),
        ):
            with self.assertRaises(ValueError):
                verify_time(a, w, b, prev, sealed, phase)
        with self.assertRaises(ValueError):
            verify_time(a, b, w, 0, 50, "train")

    def test_wrong_hook_mode_detected_in_launch_args(self):
        from scripts.tp8_perturbation import check_hooks

        for level, arg in [
            ("none", "--scheduler-cls"),
            ("light", "--worker-cls"),
            ("full", "--scheduler-cls"),
        ]:
            with self.assertRaises(ValueError):
                check_hooks("ds41", level, [arg, "bad"])


class PipelineTest(unittest.TestCase):
    def test_runs_three_levels_in_order_and_recomputes_raw_archive(self):
        import zipfile

        from scripts.tp8_perturbation import archive, arguments, run, verify

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            run(arguments(["ds41", H20, str(p / "data"), "--rounds", "1", "--cpu"]))
            self.assertTrue((p / "data/ds41/summary.md").exists())
            archive(p / "data", p / "public")
            work = p / "fresh"
            with zipfile.ZipFile(p / "public/ds41/raw.zip") as src:
                src.extractall(work)
            self.assertEqual(verify(work)["families"], ["ds41"])
            family = work / "ds41"
            files = (
                "holdout-0/full/plan.json",
                "holdout-0/light/client.json",
                "summary.md",
                "report.json",
            )
            for name in files:
                f = family / name
                s = f.read_text()
                f.write_text(s + " ")
                with self.assertRaises(ValueError):
                    verify(work)
                f.write_text(s)
            (family / "holdout-0/light/rank-0.jsonl").touch()
            with self.assertRaises(ValueError):
                verify(work)
