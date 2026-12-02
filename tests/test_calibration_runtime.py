import ast
import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tests.test_calibration import ROOT, sample
from uni3sim_pro import vllm_hooks


class RuntimeContractTests(unittest.TestCase):
    def test_upstream_checks_actual_wheel_python_tree_and_rejects_one_modified_byte(self):
        repo = ROOT / "upstream/uni3sim"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from src.serving.backend import vllm_scheduler_process as worker

        audit = json.loads((ROOT / "evidence/calibration/wheel-audit.json").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "vllm"
            with tarfile.open(ROOT / "sources/vllm-0.11.0.tar.gz") as source:
                for member in source:
                    prefix = "vllm-0.11.0/vllm/"
                    if member.name.startswith(prefix) and member.name.endswith(".py") and member.isfile():
                        path = root / member.name[len(prefix) :]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(source.extractfile(member).read())
            with ZipFile(ROOT / "sources/vllm-wheel-source-delta.zip") as delta:
                self.assertEqual(set(delta.namelist()), set(audit["sdist_to_wheel_overrides"]))
                delta.extractall(root)
            self.assertEqual(worker._package_python_manifest(root), (945, audit["python_manifest_sha256"]))
            # Replace the package locator only. Both original verification routines read actual files.
            spec = NS(submodule_search_locations=[str(root)])
            with (
                patch.object(worker.importlib.metadata, "version", return_value="0.11.0"),
                patch.object(worker.importlib.util, "find_spec", return_value=spec),
            ):
                with self.assertRaisesRegex(RuntimeError, "manifest"):
                    worker._verify_pinned_vllm_source()
                got = worker._verify_pinned_vllm_source(pypi_wheel=True)
                self.assertEqual(got, (root.resolve(), "0.11.0", audit["python_manifest_sha256"]))
                vllm_hooks.verify_sources(root, got[1])
                (root / "__init__.py").write_bytes((root / "__init__.py").read_bytes() + b" ")
                with self.assertRaisesRegex(RuntimeError, "manifest"):
                    worker._verify_pinned_vllm_source(pypi_wheel=True)

    def test_pinned_engine_core_dispatches_observed_scheduler_and_seal_exactly_once(self):
        self.assertTrue(hasattr(vllm_hooks, "ObservedScheduler"), "missing scheduler dispatch contract")
        with tarfile.open(ROOT / "sources/vllm-0.11.0.tar.gz") as src:
            tree = ast.parse(src.extractfile("vllm-0.11.0/vllm/v1/engine/core.py").read())
        core = next(n for n in tree.body if getattr(n, "name", "") == "EngineCore")
        step = next(n for n in core.body if getattr(n, "name", "") == "step")
        ns = {"EngineCoreOutputs": object}
        exec(compile(ast.Module(body=[step], type_ignores=[]), "<vllm-engine-core>", "exec"), ns)
        callbacks = []
        batch = NS(total_num_scheduled_tokens=1)
        outputs = {0: NS(outputs=[NS(request_id="cmpl-uni3seal-id-0", finish_reason=0)])}

        class Base:
            def has_requests(self):
                return True

            def schedule(self):
                callbacks.append("schedule")
                return batch

            def update_from_output(self, s, v):
                self.assert_inputs = (s, v)
                callbacks.append("update")
                return outputs

        class Observed(vllm_hooks.ObservedScheduler, Base):
            pass

        obj = Observed()
        obj.run_id = "id"
        obj.sealed = False
        obj.recorder = NS(
            begin=lambda s, t: callbacks.append("begin"),
            finish=lambda s, r: callbacks.append("finish"),
            drain=lambda wait: callbacks.append(("drain", wait)),
        )
        obj.write_event = lambda event: callbacks.append(event["kind"])

        def execute(s):
            self.assertIs(s, batch)
            callbacks.append("execute")
            return ["tokens"]

        holder = NS(
            scheduler=obj,
            model_executor=NS(execute_model=execute),
            execute_model_with_error_logging=lambda f, s: f(s),
        )
        self.assertEqual(ns["step"](holder), (outputs, True))
        self.assertEqual(obj.assert_inputs, (batch, ["tokens"]))
        self.assertEqual(
            callbacks, ["schedule", "begin", "execute", "update", "finish", ("drain", True), "sealed"]
        )
        ns["step"](holder)
        self.assertEqual(callbacks.count("sealed"), 1)

    def test_live_capture_requires_observed_attention_backend(self):
        from uni3sim_pro.vllm_observation import assemble

        r = sample()
        window = {k: r[k] for k in ("window_start_ns", "window_end_ns", "requests")}
        journal = [
            dict(kind="meta", run_id="live", clock_id="boot", profile=r["profile"]),
            *(dict(kind="step", step=s) for s in r["steps"]),
            dict(kind="sealed", run_id="live"),
        ]
        with self.assertRaisesRegex(ValueError, "attention"):
            assemble(window, journal, "live", "boot")
        journal.insert(1, dict(kind="attention", backends=["FLASH_ATTN"]))
        self.assertEqual(
            assemble(window, journal, "live", "boot")["profile"]["observed_attention"], ["FLASH_ATTN"]
        )
