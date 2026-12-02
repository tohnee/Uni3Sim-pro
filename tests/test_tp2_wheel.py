"""Exercise the pinned wheel's dispatch and logits layout with a CPU-only tensor/event surrogate."""

import ast
import json
import tarfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np

from tests.test_vllm_hooks import Event
from uni3sim_pro.tp2_hooks import RankTimer

ROOT = Path(__file__).resolve().parents[1]


class WheelContracts(unittest.TestCase):
    def test_exact_wheel_dispatch_and_last_dim_logits_layout_through_observer(self):
        lock = json.loads((ROOT / "config/vllm-tp2-source-lock.json").read_text())
        with (
            tarfile.open(ROOT / "sources/vllm-0.11.0.tar.gz") as tar,
            ZipFile(ROOT / "sources/vllm-wheel-source-delta.zip") as delta,
        ):
            files = {
                p: (
                    delta.read(p)
                    if p in delta.namelist()
                    else tar.extractfile("vllm-0.11.0/vllm/" + p).read()
                )
                for p in lock
            }
        self.assertEqual({p: sha256(data).hexdigest() for p, data in files.items()}, lock)
        stream = NS(now=10000)

        class Tensor:
            def is_contiguous(self):
                return self.v.flags.c_contiguous

            def __init__(self, data):
                self.v = np.asarray(data)
                self.dtype = "torch.bfloat16"
                self.device = "cpu"

            @property
            def shape(self):
                return self.v.shape

            def numel(self):
                return self.v.size

            def element_size(self):
                return 2

            def size(self):
                return self.shape

            def dim(self):
                return len(self.shape)

            def reshape(self, shape):
                return Tensor(self.v.reshape(shape))

            def movedim(self, a, b):
                return Tensor(np.moveaxis(self.v, a, b))

        def gather(out, x, group):
            out.v[:] = np.concatenate([x.v, x.v + 100], axis=0)
            stream.now += 3000

        dist = NS(
            all_gather_into_tensor=gather, all_reduce=lambda *a, **k: None, gather=lambda *a, **k: None
        )
        torch = NS(empty=lambda size, **kw: Tensor(np.empty(size)), distributed=dist)
        env = dict(torch=torch, dist=dist, should_nccl_symm_mem_allreduce=lambda *a: False)

        def method(file, cls, name):
            tree = ast.parse(files[file])
            node = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
            node = next(x for x in node.body if getattr(x, "name", None) == name)
            mod = ast.Module(
                body=[
                    ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                    node,
                ],
                type_ignores=[],
            )
            exec(compile(ast.fix_missing_locations(mod), file, "exec"), env)
            return env[name]

        c = NS(
            device_group=object(),
            world_size=2,
            qr_comm=None,
            symm_mem_comm=None,
            gather=lambda x: None,
            ca_comm=NS(disabled=False, should_custom_ar=lambda x: True, custom_all_reduce=lambda x: x),
            pynccl_comm=NS(world_size=2, all_reduce=lambda x: x),
        )
        c.all_reduce = MethodType(
            method(
                "distributed/device_communicators/cuda_communicator.py", "CudaCommunicator", "all_reduce"
            ),
            c,
        )
        c.all_gather = MethodType(
            method(
                "distributed/device_communicators/base_device_communicator.py",
                "DeviceCommunicatorBase",
                "all_gather",
            ),
            c,
        )
        out = []
        timer = RankTimer(NS(Event=Event, current_stream=lambda: stream), out.append)
        timer.install(c, dist)
        sample = NS(
            uni3sim_step_id=10,
            uni3sim_seal=False,
            scheduled_new_reqs=[NS(req_id="q", num_computed_tokens=0)],
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"q": 2},
        )

        def run(_):
            x = Tensor([[0, 1], [2, 3]])
            c.all_reduce(x)
            c.ca_comm.disabled = True
            c.all_reduce(x)
            return c.all_gather(x, dim=-1)

        np.testing.assert_array_equal(timer.run(sample, run).v, [[0, 1, 100, 101], [2, 3, 102, 103]])
        timer.drain(wait=True)
        self.assertEqual([op["path"] for op in out[0]["ops"]], ["custom", "pynccl", "torch_nccl"])
