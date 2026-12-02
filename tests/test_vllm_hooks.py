import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tarfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Event:
    def __init__(self, enable_timing=False):
        self.t = 0

    def record(self, stream=None):
        self.t = stream.now if stream else 0

    def synchronize(self):
        pass

    def query(self):
        return False  # exercise delayed completion and explicit post-window drain

    def elapsed_time(self, event):
        return (event.t - self.t) / 1e6


class HooksTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.vllm_hooks"), "missing runtime observer")
        from uni3sim_pro import vllm_hooks

        self.h = vllm_hooks

    def test_original_vllm_offloader_two_layers_and_observed_batch_are_joined_without_sync_in_hot_path(
        self,
    ):
        # Execute the unchanged v0.11 transfer implementation, isolating only the CUDA device.
        with tarfile.open(ROOT / "sources/vllm-0.11.0.tar.gz") as src:
            tree = ast.parse(src.extractfile("vllm-0.11.0/vllm/v1/kv_offload/worker/cpu_gpu.py").read())
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CpuGpuOffloadingHandler"
        )
        methods = [
            next(n for n in tree.body if getattr(n, "name", "") == "expand_block_ids"),
            next(n for n in cls.body if getattr(n, "name", "") == "transfer_async"),
        ]

        class GPU:
            pass

        class CPU:
            pass

        main = NS(now=1000)
        copy = NS(now=1400)
        cuda = NS(Event=Event, current_stream=lambda: main, stream=lambda s: nullcontext())

        class Ops:
            def swap_blocks(self, src, dst, mapping):
                copy.now += 1200

        ops = Ops()
        names = dict(
            torch=NS(cuda=cuda, from_numpy=lambda x: x),
            ops=ops,
            np=np,
            CPULoadStoreSpec=CPU,
            GPULoadStoreSpec=GPU,
            TransferSpec=tuple,
        )
        exec(compile(ast.Module(body=methods, type_ignores=[]), "<pinned-vllm>", "exec"), names)

        class Handler:
            transfer_async = names["transfer_async"]

        class Tensor:
            def __init__(self, kind):
                self.device = NS(type=kind)

            def stride(self, i):
                return 80

            def element_size(self):
                return 2

        handler = Handler()
        handler.cpu_tensors = [Tensor("cpu")] * 2
        handler.gpu_tensors = [Tensor("cuda")] * 2
        handler.kv_dim_before_num_blocks = [False, False]
        handler.events_pool = []
        handler.transfer_events = {}
        handler.d2h_stream = handler.h2d_stream = copy
        handler.block_size_factor = 1
        a, b = GPU(), CPU()
        a.block_ids = np.array([11, 12])
        b.block_ids = np.array([1, 2])

        class Connector:
            def start_store_kv(self, unused):
                self._jobs = {9: ("x", True)}
                return handler.transfer_async(9, (a, b))

            def start_load_kv(self, unused):
                return None

        class Runner:
            def execute_model(self, scheduler_output):
                self.ok = Connector().start_store_kv(None)
                main.now += 5000
                return "unchanged-return"

        records = []
        writer = self.h.Recorder(cuda, records.append)
        self.h.install_worker_hooks(writer, Runner, Connector, Handler, ops)
        out = NS(
            scheduled_new_reqs=[NS(req_id="x", num_computed_tokens=0)],
            num_scheduled_tokens={"x": 2},
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        )
        writer.begin(out, 10)
        run = Runner()
        self.assertEqual(run.execute_model(out), "unchanged-return")
        self.assertTrue(run.ok)
        writer.finish(out, {0: NS(outputs=[NS(request_id="x", new_token_ids=[5])])})
        self.assertEqual(records, [])
        writer.drain(wait=True)
        step = next(x["step"] for x in records if x["kind"] == "step")
        move = next(x["copy"] for x in records if x["kind"] == "copy")
        self.assertEqual(step["members"], [dict(id="x", before=0, scheduled=2, ids=[5])])
        self.assertEqual(step["gpu_ns"], 5000)
        self.assertEqual((move["direction"], move["bytes"], move["gpu_ns"]), ("D2H", 640, 2400))
        self.assertEqual((move["step"], move["request_id"], move["job"]), (step["id"], "x", 9))

    def test_pinned_python_hook_surfaces_match_official_sdist_and_reject_modified_source(self):
        import tempfile
        from uni3sim_pro.vllm_hooks import verify_sources

        with tempfile.TemporaryDirectory() as tmp, tarfile.open(ROOT / "sources/vllm-0.11.0.tar.gz") as src:
            import json

            locks = json.loads((ROOT / "config/vllm-source-lock.json").read_text())
            for name in locks["python_files"]:
                p = Path(tmp) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(src.extractfile("vllm-0.11.0/vllm/" + name).read())
            verify_sources(Path(tmp), "0.11.0")
            p.write_text("drift")
            with self.assertRaisesRegex(ValueError, "source"):
                verify_sources(Path(tmp), "0.11.0")
