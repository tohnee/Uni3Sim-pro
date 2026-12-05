"""Optional exercise of SHA-verified upstream Python methods with CPU runtime doubles.

Set RANK_SOURCE_DIR to the staging directory from docs/逐rank采集.md.
"""

import ast
import hashlib
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from tests.test_rank_capture import MEMBERS, FakeCuda, model_fixture
from uni3sim_pro.rank_capture import Recorder

DS = "v0.34.0"
Q = "0905896b6656eb0669771b5ef999c44a6e74a77b"
I = "f247de72ba79b767ef778ec3b8ae042f77f56c13"
LOCK = {
    I: {
        "cuda_communicator": "f6e3f9c0fa2c4d63179feb8f6e5a606fd77306d7080dbe986cc23f8daffb46a2",
        "ngram_embedding": "fbaab0f3b0056a36415b2d93aaa0b03435ee355d5a9920a553dd7583efeb8bc5",
        "parallel_state": "fcdfdfe251b8dacfc4914b3a0548b12713207c60d352da91871de2324105bd6c",
    },
    DS: {
        "cuda_communicator": "60dfc2476a56661c58ea52e75ec0511e833b1b5b4d5f442b2f9d218ed58d5650",
        "parallel_state": "a094031541d0d108cc35f5748ed5e079008198d63a2ae58001a60c31f8c5b123",
        "engram": "9a35baf05fd869e9f757ff88a541101d42612ed90f01cf08cb3d0a6b09c6a270",
    },
    Q: {
        "cuda_communicator": "80836b06ba0d16b10fd7e8239da19d6f21ba54f5f298896657734c77a387e050",
        "parallel_state": "fcdfdfe251b8dacfc4914b3a0548b12713207c60d352da91871de2324105bd6c",
        "ngram_embedding": "e2f823b845545ace0b508391771e1d3dedeaa3580f228829fa769945abb15b80",
    },
}


def upstream(rev, file, cls, method, ns):
    source = Path(os.environ["RANK_SOURCE_DIR"]) / rev / (file + ".py")
    blob = source.read_bytes()
    if hashlib.sha256(blob).hexdigest() != LOCK[rev][file]:
        raise ValueError("wrong pinned source")
    tree = ast.parse(blob)
    owner = (
        next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        if cls
        else tree
    )
    func = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    func.decorator_list = []
    code = "from __future__ import annotations\n" + ast.unparse(func)
    env = dict(ns)
    exec(compile(code, "<pinned " + rev + "/" + file + ">", "exec"), env)  # noqa: S102 - only SHA-verified upstream methods
    return env[method]


def rec(model):
    c = FakeCuda()
    return c, Recorder(
        c,
        session_id="sources",
        family=model,
        world_size=8,
        rank=0,
        device_uuid="synthetic",
        source_kind="cpu_fixture",
    )


class SourceContract(unittest.TestCase):
    def test_two_coordinators_and_dispatchers(self):
        class Comm:
            pass

        class Group:
            world_size = 8
            ranks = tuple(range(8))
            unique_name = "tp:0"
            use_custom_op_call = True
            device_group = object()

        def false(*args):
            return False

        ns = {
            "torch": torch,
            "should_nccl_symm_mem_allreduce": false,
            "should_nccl_symm_mem_ag_rs": false,
            "current_platform": NS(is_rocm=false),
            "envs": NS(VLLM_BATCH_INVARIANT=False),
        }
        import sys
        import weakref
        from unittest.mock import patch

        module = NS(
            dbo_switch_to_comm_sync=false,
            dbo_yield_and_switch_from_comm_to_compute=false,
        )
        self.enterContext(patch.dict(sys.modules, {"vllm.v1.worker.ubatching": module}))
        for rev, family in [(DS, "ds41"), (Q, "qwen4"), (I, "qwen4")]:
            g = Group()
            ops = NS()
            ns.update(
                _TP=g,
                _groups={g.unique_name: weakref.ref(g)},
                torch=NS(empty=torch.empty, ops=NS(vllm=ops)),
            )
            _, r = rec(family)
            for kind in ["all_reduce", "all_gather"]:
                setattr(ops, kind, upstream(rev, "parallel_state", None, kind, ns))
                setattr(
                    Comm,
                    kind,
                    upstream(rev, "cuda_communicator", "CudaCommunicator", kind, ns),
                )
                for method in [kind, "_" + kind + "_out_place"]:
                    setattr(
                        Group,
                        method,
                        upstream(rev, "parallel_state", "GroupCoordinator", method, ns),
                    )
            com = Comm()
            com.world_size = 8
            com.fi_ar_comm = com.qr_comm = com.fi_pcie_ipc_ar_comm = (
                com.aiter_ar_comm
            ) = com.symm_mem_comm = None
            com.use_aiter_allreduce = False
            com.ca_comm = NS(
                disabled=False,
                should_custom_ar=lambda _: True,
                custom_all_reduce=lambda t: t,
            )
            com.pynccl_comm = NS(
                world_size=8,
                disabled=False,
                all_reduce=lambda t: t,
                all_gather=lambda y, x: None,
            )
            g.device_communicator = com
            r.install_group(g, NS())
            r.begin(MEMBERS)
            t = torch.ones((4, 2), dtype=torch.float16)
            g.all_reduce(t)
            com.ca_comm.disabled = True
            g.all_reduce(t)
            self.assertEqual(g.all_gather(t).shape, (4, 16))
            events = r.finish()["events"]
            self.assertEqual(
                [e["backend"] for e in events], ["custom", "pynccl", "pynccl"]
            )
            self.assertEqual(events[2]["output_bytes"], 128)
            print(
                f"{rev} GroupCoordinator -> CudaCommunicator",
                [e["backend"] for e in events],
            )

    def test_inline_and_background_engram(self):
        c, r = rec("ds41")
        m = model_fixture(c, "ds41")
        lookup = m.named_modules()[-1][1]
        r.install_model(m)

        class Stream(int):
            def wait_stream(self, _):
                pass

        layer = NS(
            embed_tokens=lookup,
            _prefetch_stream=Stream(5),
            _prefetch_done=NS(record=lambda stream: None),
        )
        start = upstream(
            DS,
            "engram",
            "Engram",
            "_start_prefetch",
            {
                "torch": NS(cuda=c),
                "is_forward_context_available": lambda: False,
                "_engram_lookup_thresholds": lambda _: (None, 6),
            },
        )
        r.begin(MEMBERS)
        for count in [3, 12]:
            ids = NS(shape=(count,), device="mock", record_stream=lambda _: None)
            start(layer, ids, None)
        c.wait_stream(5)
        events = r.finish()["events"]
        self.assertEqual(
            [(e["stream_id"], e["background"]) for e in events], [(5, True), (1, False)]
        )

    def test_qwen_ple_prefetch_side_stream(self):
        c, r = rec("qwen4")
        m = model_fixture(c, "qwen4")
        lookup = m.named_modules()[-1][1]
        r.install_model(m)

        class Stream(int):
            def wait_stream(self, _):
                pass

        lookup._prefetch_stream = Stream(4)
        lookup._prefetch_buffer = torch.empty((8, 2))
        lookup._gather_dp_ids = lambda x, _: x
        lookup._get_dp_gather_slot = lambda n: (n, 0)
        start = upstream(
            I,
            "ngram_embedding",
            "Qwen4ExpPLEPinnedHostEmbedding",
            "start_prefetch",
            {"torch": NS(cuda=c)},
        )
        r.begin(MEMBERS)
        ids = NS(shape=(2,), record_stream=lambda _: None)
        start(lookup, ids)
        c.wait_stream(4)
        events = r.finish()["events"]
        self.assertEqual(
            [(e["stream_id"], e["backend"]) for e in events], [(4, "ple_host_lookup")]
        )
