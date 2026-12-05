import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def pipeline(family, sku, folder, *extra):
    return subprocess.run(
        [
            "bash",
            "scripts/tp8-calibrate.slurm",
            family,
            sku,
            str(folder),
            *map(str, extra),
        ],
        env={
            **os.environ,
            "SIM_PYTHON": sys.executable,
            "UNI3SIM_RANK_PROFILE_BATCHES": "777",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=240,
    )


class DryRun(unittest.TestCase):
    def test_builds_real_sku_plans_without_starting_servers_or_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sku in ("h20-sxm-141gb", "h100-sxm-80gb"):
                folder = Path(tmp) / sku
                p = pipeline("both", sku, folder, "--dry-run")
                self.assertEqual(p.returncode, 0, p.stderr)
                m = read(folder / "pipeline.json")
                self.assertEqual(m["mode"], "dry_run")
                self.assertFalse(any(folder.rglob("session.json")))
                self.assertFalse(any(folder.rglob("fit-*.json")))
                for fam in ("ds41", "qwen4"):
                    jobs = m["workflows"][fam]
                    want = ["train-allowed", "train-disabled", "profile"]
                    if fam == "qwen4":
                        want.append("boundary")
                    self.assertEqual(
                        [j["name"] for j in jobs],
                        want + ["holdout-disabled", "holdout-allowed"],
                    )
                    stages = {}
                    for j in jobs:
                        name = j["name"]
                        launch = read(folder / fam / name / "launch.json")
                        disabled = name.endswith("disabled")
                        self.assertEqual(launch["disable_custom_all_reduce"], disabled)
                        stages[name] = launch
                        self.assertEqual(
                            j["profile_batches"], [0, 1] if name == "profile" else []
                        )
                        for mode in ("observed", "control"):
                            s = launch[mode]
                            self.assertEqual(s["world_size"], 8)
                            self.assertEqual(s["target"], sku)
                            self.assertEqual(
                                "--worker-cls" in s["serve_argv"], mode == "observed"
                            )
                            self.assertEqual(
                                "--disable-custom-all-reduce" in s["serve_argv"],
                                disabled,
                            )
                            self.assertNotIn("--speculative-config", s["serve_argv"])
                    for stage in ("train", "holdout"):
                        a, b = stages[f"{stage}-allowed"], stages[f"{stage}-disabled"]
                        self.assertEqual(a["plan_sha256"], b["plan_sha256"])
                        self.assertEqual(a["session_order"], b["session_order"][::-1])
                        self.assertTrue(a["warmup"])
                    self.assertFalse(stages["profile"]["warmup"])
                    self.assertNotEqual(
                        stages["train-allowed"]["plan_sha256"],
                        stages["holdout-disabled"]["plan_sha256"],
                    )

    def test_rejects_holdout_equality_even_with_new_ids_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = read(Path("config/rank-smoke-plan.json"))
            for r in src["requests"]:
                r["at_ns"] += 15
                r["id"] += "new"
            (folder / "bad").write_text(json.dumps(src))
            p = pipeline(
                "ds41",
                "h20-sxm-141gb",
                folder / "out",
                "--dry-run",
                "--holdout-plan",
                folder / "bad",
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("holdout shares", p.stderr)
            self.assertFalse((folder / "out").exists())


class Capture(unittest.TestCase):
    def test_uses_isolated_profiler_and_cpu_source_in_tp8_subprocesses(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "capture"))
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "main"
            a = SimpleNamespace(
                out=out,
                target="h100-sxm-80gb",
                families=["ds41"],
                profiles=[0, 1],
                dry_run=False,
                cpu=True,
                cap=4,
                budget=256,
                max_len=4096,
                train_plan=Path("config/rank-smoke-plan.json"),
                holdout_plan=Path("config/rank-holdout-plan.json"),
            )
            spec = c.prepare(a, "cpu")
            job = spec["workflows"]["ds41"][2]
            f = out / "ds41" / "profile"
            c.capture(a, spec, "ds41", job)
            self.assertFalse(read(f / "rank-analysis.json")["hardware_run_performed"])
            self.assertTrue(len(list((f / "observed").glob("kernels-*.json"))) == 16)
            self.assertEqual(list((f / "control").glob("kernels-*.json")), [])
            self.assertNotEqual(
                read(f / "control" / "session.json")["session_id"],
                read(f / "observed" / "session.json")["session_id"],
            )
            self.assertNotIn(tmp, (f / "launch.json").read_text())


class Freeze(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.dir = Path(temp.name)
        self.addCleanup(temp.cleanup)
        self.artifacts = {}
        for arm in ("allowed", "disabled"):
            p = self.dir / f"train-{arm}" / "observed"
            p.mkdir(parents=True)
            (p / "rank-1.jsonl").write_text("{}")
            self.artifacts[arm] = {"x": arm}

    def test_cannot_freeze_after_holdout_exists(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "seal"))
        (self.dir / "holdout-disabled").mkdir()
        with self.assertRaises(ValueError):
            c.seal(self.dir, self.artifacts)
        self.assertFalse(list(self.dir.glob("fit*")))

    def test_changes_to_artifacts_or_train_inputs_invalidate_frozen_model(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "unseal"))
        token = c.seal(self.dir, self.artifacts)
        self.assertEqual(c.unseal(self.dir, token), self.artifacts)
        for path in (
            "fit-allowed.json",
            "freeze.json",
            "train-disabled/observed/rank-1.jsonl",
        ):
            p = self.dir / path
            raw = p.read_bytes()
            p.write_bytes(b"{}\n")
            with self.subTest(path=path), self.assertRaises(ValueError):
                c.unseal(self.dir, token)
            p.write_bytes(raw)
        with self.assertRaises(FileExistsError):
            c.seal(self.dir, self.artifacts)


class Roles(unittest.TestCase):
    def test_rejects_reused_session_and_capture_before_freeze(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "check_chronology"))
        data = [
            {"role": "train", "session_id": "a", "begin_ns": 10, "end_ns": 25},
            {"role": "train", "session_id": "b", "begin_ns": 30, "end_ns": 50},
            {"role": "holdout", "session_id": "c", "begin_ns": 60, "end_ns": 70},
        ]
        c.check_chronology(data, 55)
        for key, val in [
            ("role", "profile"),
            ("session_id", "a"),
            ("begin_ns", 54),
            ("end_ns", 50),
        ]:
            with self.assertRaises(ValueError):
                c.check_chronology([*data[:2], dict(data[2], **{key: val})], 55)
        with self.assertRaises(ValueError):
            c.check_chronology([data[1], data[0], data[2]], 55)

    def test_rejects_mismatched_arrival_plan_content(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "check_prompts"))
        plan = {
            "requests": [
                {"id": "a", "at_ns": 13, "output_tokens": 2, "prompt_ids": [1, 2]}
            ]
        }
        request = {
            "id": "a",
            "at_ns": 1000,
            "scheduled_at_ns": 13,
            "output_ids": [2, 3],
            "prompt_ids": [1, 2],
        }
        c.check_prompts(plan, {"requests": [request]})
        for key, val in [
            ("scheduled_at_ns", 14),
            ("prompt_ids", [2, 1]),
            ("output_ids", [2]),
            ("id", "b"),
        ]:
            with self.assertRaises(ValueError):
                c.check_prompts(plan, {"requests": [dict(request, **{key: val})]})


class EndToEnd(unittest.TestCase):
    def test_runs_independent_pairs_and_rejects_swapped_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            result = pipeline("ds41", "h20-sxm-141gb", root, "--cpu")
            self.assertEqual(result.returncode, 0, result.stderr)
            folder = root / "ds41"
            self.assertTrue((folder / "report.json").is_file())
            report = read(folder / "report.json")
            archived = Path(tmp) / "archive"
            verify = verify_cli(root, archived)
            self.assertEqual(verify.returncode, 0, verify.stderr)
            from zipfile import ZipFile

            with ZipFile(archived / "ds41" / "raw.zip") as z:
                self.assertEqual(
                    z.read("ds41/report.json"), (folder / "report.json").read_bytes()
                )
            save = (folder / "report.json").read_bytes()
            (folder / "report.json").write_text("{}")
            self.assertNotEqual(verify_cli(root).returncode, 0)
            (folder / "report.json").write_bytes(save)
            self.assertFalse(report["hardware_run_performed"])
            self.assertEqual(len({r["session_id"] for r in report["sessions"]}), 10)
            self.assertIn("status", report["acceptance"])
            for arm in ("allowed", "disabled"):
                e = report["evaluation"][arm]
                self.assertFalse(e["holdout_refitted"])
                self.assertFalse(e["control_uses_observation_ledger"])
                self.assertEqual(
                    e["artifact_sha256"], read(folder / f"fit-{arm}.json")["sha256"]
                )
                self.assertIn("p90_ttft_ns", e["control"]["inferencex"])
            from scripts.tp8_calibrate import check_sessions

            p = folder / "holdout-disabled" / "launch.json"
            v = read(p)
            v["disable_custom_all_reduce"] = False
            p.write_text(json.dumps(v))
            with self.assertRaisesRegex(ValueError, "launch"):
                check_sessions(folder, read(root / "pipeline.json"))


def verify_cli(root, dest=None):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.verify_tp8",
            str(root),
            *(["--archive-dir", str(dest)] if dest else []),
        ],
        check=False,
        text=True,
        capture_output=True,
    )


class Summary(unittest.TestCase):
    def test_writes_summary_from_verified_report_files(self):
        from scripts import tp8_calibrate as c

        self.assertTrue(hasattr(c, "summary"))
        import shutil

        src = Path("evidence/tp8-calibration/ds41")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for p in [
                src / "report.json",
                src / "fit-disabled.json",
                src / "fit-allowed.json",
            ]:
                shutil.copyfile(p, folder / p.name)
            c.summary(folder)
            result = (folder / "summary.md").read_text()
            self.assertIn("TTFT", result)
            self.assertIn("TPOT", result)
            with self.assertRaises(FileExistsError):
                c.summary(folder)
