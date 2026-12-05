import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS


class FakeCuda:
    """Device ticks differ per stream until explicit waits."""

    def __init__(self):
        self.id = 1
        self.ticks = {1: 0}
        self.waits = 0

    def current_stream(self):
        return NS(cuda_stream=self.id)

    @contextmanager
    def stream(self, i):
        prev = self.id
        self.ticks.setdefault(i, 0)
        self.id = i
        try:
            yield
        finally:
            self.id = prev

    def wait_stream(self, i):
        self.ticks[self.id] = max(self.ticks[i], self.ticks[self.id])

    def advance(self, ns):
        self.ticks[self.id] += ns

    def Event(self, *, enable_timing):
        outer = self

        class E:
            def record(self, stream):
                self.ns = outer.ticks[stream.cuda_stream]

            def synchronize(self):
                outer.waits += 1

            def elapsed_time(self, event):
                return (event.ns - self.ns) / 1000000

        return E()


MEMBERS = [{"id": "req", "before": 0, "scheduled": 3}]


class TestCapture(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.rank_capture import Recorder

        self.c = FakeCuda()
        self.r = Recorder(
            self.c,
            session_id="test",
            family="ds41",
            rank=1,
            world_size=8,
            device_uuid="GPU-1",
            source_kind="cpu_fixture",
        )

    def test_stream_local_intervals(self):
        c, r = self.c, self.r
        c.advance(50)
        r.begin(MEMBERS)
        c.advance(2)
        with c.stream(9):
            c.wait_stream(1)
            with r.span("prefetch", backend="host_pinned"):
                c.advance(12)
        with r.span("compute", layer=0, backend="decoder_attention"):
            c.advance(6)
        c.wait_stream(9)
        c.advance(3)
        self.assertEqual(c.waits, 0)
        row = r.finish()
        self.assertEqual(row["duration_ns"], 17)
        self.assertEqual(c.waits, 1)
        events = row["events"]
        self.assertEqual(
            [(x["stream_id"], x["start_ns"], x["end_ns"]) for x in events],
            [(9, 2, 14), (1, 2, 8)],
        )
        self.assertEqual(row["members"], MEMBERS)
        self.assertEqual(row["batch_index"], 0)
        self.assertTrue(all(x["clock_domain"] == row["clock_domain"] for x in events))
        r.begin(MEMBERS)
        c.advance(1)
        new = r.finish()
        self.assertNotEqual(new["clock_domain"], row["clock_domain"])
        self.assertEqual(new["batch_index"], 1)

    def test_unjoined_stream_rejected(self):
        c, r = self.c, self.r
        r.begin(MEMBERS)
        with c.stream(2), r.span("prefetch"):
            c.advance(4)
        c.advance(3)
        with self.assertRaisesRegex(ValueError, "outside"):
            r.finish()

    def test_only_successful_dispatch_counts_and_costs_are_separate(self):
        c, r = self.c, self.r
        t = tensor(4)
        group, dist = group_fixture(c)
        comm = group.device_communicator
        r.install_group(group, dist)
        r.install_group(group, dist)
        r.begin(MEMBERS)
        # Disabled custom and serving fallback on a tiny payload.
        comm.all_reduce(t)
        comm.ca_comm.ok = True
        comm.all_reduce(t)
        comm.all_gather(t, -1)
        events = r.finish()["events"]
        self.assertEqual(
            [e["backend"] for e in events], ["torch_nccl", "custom", "pynccl"]
        )
        self.assertEqual([e["payload_bytes"] for e in events], [8] * 3)
        self.assertEqual(
            [e["core_end_ns"] - e["core_start_ns"] for e in events], [3, 2, 11]
        )
        self.assertEqual([e["end_ns"] - e["start_ns"] for e in events], [13, 10, 18])
        self.assertEqual(events[-1]["output_bytes"], 64)
        self.assertEqual(events[-1]["ranks"], list(range(8)))
        self.assertEqual(events[-1]["dim"], 0)
        self.assertEqual(events[-1]["group"], "tp:0")

    def test_direct_collective_and_dist_group_isolation(self):
        c, r = self.c, self.r
        t = tensor(4)
        group, dist = group_fixture(c)
        comm = group.device_communicator
        r.install_group(group, dist)
        r.begin(MEMBERS)
        dist.all_reduce(t, group=object())
        dist.all_reduce(t, group=group.device_group)
        self.assertIsNone(comm.custom_all_gather(t))
        comm.ca_comm.ok = True
        comm.custom_all_gather(t)
        comm.pynccl_comm.all_gather(tensor(32), t)
        events = r.finish()["events"]
        self.assertEqual(
            [e["backend"] for e in events], ["torch_nccl", "custom", "pynccl"]
        )
        self.assertEqual(events[1]["kind"], "all_gather")
        self.assertEqual(events[2]["payload_bytes"], 8)

    def test_unknown_dispatch_left_unresolved(self):
        c, r = self.c, self.r
        group, dist = group_fixture(c)
        comm = group.device_communicator
        comm.all_reduce = lambda x: x
        r.install_group(group, dist)
        r.begin(MEMBERS)
        comm.all_reduce(tensor(4))
        e = r.finish()["events"][0]
        self.assertEqual(e["backend"], "unknown")
        self.assertNotIn("core_start_ns", e)


def tensor(n):
    return NS(
        shape=(n,), numel=lambda: n, element_size=lambda: 2, dtype="torch.bfloat16"
    )


def group_fixture(c):
    dist = NS(all_reduce=lambda *a, **kw: c.advance(3))
    comm = NS(device_group=object(), ca_comm=NS(ok=False), pynccl_comm=NS())

    def custom(t):
        c.advance(2)
        return t if comm.ca_comm.ok else None

    def ar(t):
        c.advance(8)
        out = comm.ca_comm.custom_all_reduce(t)
        if out is None:
            dist.all_reduce(t, group=comm.device_group)
        return t

    def ag(t, dim=-1):
        y = tensor(t.numel() * 8)
        comm.pynccl_comm.all_gather(y, t)
        c.advance(7)
        return y

    comm.ca_comm.custom_all_reduce = custom
    comm.ca_comm.custom_all_gather = custom
    comm.pynccl_comm.all_gather = lambda y, t: c.advance(11)
    comm.custom_all_gather = lambda t: comm.ca_comm.custom_all_gather(t)
    comm.all_reduce = ar
    comm.all_gather = ag
    return NS(
        device_communicator=comm,
        device_group=comm.device_group,
        unique_name="tp:0",
        ranks=list(range(8)),
    ), dist


def model_fixture(c, family):
    ds = family == "ds41"

    class ParallelEngramEmbedding:
        cpu_offload = True
        peer_rows = 0
        part_n_hash_cols = 3

        def lookup(self, indices, out, background=False):
            c.advance(13)

    class Qwen4ExpPLEPinnedHostEmbedding:
        def _lookup(self, indices, output=None):
            c.advance(13)
            return indices

    lookup = ParallelEngramEmbedding() if ds else Qwen4ExpPLEPinnedHostEmbedding()
    api = (
        (lambda: lookup.lookup(tensor(4), tensor(12), True))
        if ds
        else lambda: lookup._lookup(tensor(4))
    )
    attn = NS(forward=lambda: c.advance(6))
    ffn = NS(forward=lambda: c.advance(8))

    def forward():
        attn.forward()
        ffn.forward()

    layer = NS(forward=forward, fuse_mhc_all_reduce=False)
    prefix = "language_model.model.layers.0"
    mods = [
        (prefix, layer),
        (prefix + (".attn" if ds else ".linear_attn"), attn),
        (prefix + (".ffn" if ds else ".mlp"), ffn),
        ("language_model.model.layers.1.table", lookup),
    ]

    def run():
        with c.stream(3):
            c.wait_stream(1)
            api()
        layer.forward()
        c.wait_stream(3)

    return NS(named_modules=lambda: mods, run=run)


class TestModelHooks(unittest.TestCase):
    def test_inside_actual_stream_context(self):
        from uni3sim_pro.rank_capture import Recorder

        for family in ["ds41", "qwen4"]:
            c = FakeCuda()
            m = model_fixture(c, family)
            r = Recorder(
                c,
                session_id="test",
                family=family,
                rank=1,
                world_size=8,
                device_uuid="g1",
                source_kind="cpu_fixture",
            )
            r.install_model(m)
            m.run()  # warmup does not emit events
            r.begin(MEMBERS)
            m.run()
            row = r.finish()
            self.assertEqual(
                [
                    (e["kind"], e["stream_id"], e["layer"], e["start_ns"], e["end_ns"])
                    for e in row["events"]
                ],
                [
                    ("prefetch", 3, 1, 0, 13),
                    ("compute", 1, 0, 0, 6),
                    ("compute", 1, 0, 6, 14),
                ],
            )
            self.assertEqual(row["coverage"]["lookup_sites"], 1)
            self.assertEqual(row["coverage"]["compute_sites"], 2)
            if family == "ds41":
                self.assertEqual(row["events"][0]["local_row_slots"], 12)

    def test_missing_sites_detected(self):
        from uni3sim_pro.rank_capture import Recorder

        c = FakeCuda()
        r = Recorder(
            c,
            session_id="test",
            family="ds41",
            rank=1,
            world_size=8,
            device_uuid="g1",
            source_kind="cpu_fixture",
        )
        with self.assertRaisesRegex(ValueError, "no supported"):
            r.install_model(NS(named_modules=list))


class TestWorker(unittest.TestCase):
    def test_runner_order_observations_emitted_in_rank_log(self):
        import json
        import tempfile
        from pathlib import Path

        from uni3sim_pro.rank_capture import RankWorkerMixin, Recorder

        c = FakeCuda()
        r = Recorder(
            c,
            session_id="test",
            family="qwen4",
            rank=1,
            world_size=8,
            device_uuid="g1",
            source_kind="cpu_fixture",
        )
        model = model_fixture(c, "qwen4")
        group, dist = group_fixture(c)
        r.install_model(model)
        r.install_group(group, dist)

        class Native:
            def execute_model(self, s):
                if s.num_scheduled_tokens:
                    model.run()
                    self.model_runner = NS(
                        execute_model_state=NS(
                            input_batch=NS(
                                req_ids=["b", "a"], num_scheduled_tokens=[1, 2]
                            )
                        )
                    )

            def sample_tokens(self, g):
                group.device_communicator.all_gather(tensor(2))
                return "ok"

        class Q:
            def begin(self):
                pass

            def finish(self, ordered):
                c.advance(160)
                return {"observations": ordered}

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rank-1.jsonl"

            class W(RankWorkerMixin, Native):
                def _rank_setup(self):
                    return r, path, Q()

            w = W()
            w.execute_model(NS(num_scheduled_tokens={}))
            self.assertFalse(path.exists())
            batch = NS(
                num_scheduled_tokens={"a": 2, "b": 1},
                scheduled_cached_reqs=NS(req_ids=["b"], num_computed_tokens=[4]),
                scheduled_new_reqs=[NS(req_id="a", num_computed_tokens=0)],
                scheduled_spec_decode_tokens={},
                preempted_req_ids=set(),
            )
            for i in range(2):
                w.execute_model(batch)
                self.assertEqual(w.sample_tokens(None), "ok")
                self.assertTrue(path.exists())
                row = json.loads(path.read_text().splitlines()[-1])
                self.assertEqual(row["duration_ns"], 14 + 18)
                self.assertEqual(row["batch_index"], i)
                self.assertEqual([x["id"] for x in row["runner_members"]], ["b", "a"])
                self.assertEqual(row["runner_members"], row["observations"])
                self.assertEqual(row["events"][-1]["kind"], "all_gather")
            w.execute_model(batch)
            w.model_runner.execute_model_state.input_batch.num_scheduled_tokens = [2, 1]
            with self.assertRaisesRegex(ValueError, "length"):
                w.sample_tokens(None)

    def test_host_table_placement_and_source_fingerprinted(self):
        from uni3sim_pro.rank_capture import Recorder

        c = FakeCuda()
        model = model_fixture(c, "ds41")
        table = model.named_modules()[-1][1]
        table.weight = NS(
            device="cpu", is_pinned=lambda: True, dtype="torch.float8_e4m3fn"
        )
        rec = Recorder(
            c,
            session_id="test",
            family="ds41",
            rank=1,
            world_size=8,
            device_uuid="g1",
            source_kind="cpu_fixture",
        )
        rec.install_model(model)
        placement = rec.meta["coverage"]["placement"][0]
        self.assertEqual(placement["weight_device"], "cpu")
        self.assertTrue(placement["weight_pinned"])
        self.assertEqual(placement["layer"], 1)
        self.assertEqual(len(rec.meta["engine_sources"][__name__]), 64)

    def test_import_path_and_real_setup_wrap_registered_communicator(self):
        import importlib
        import json
        import os
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        c = FakeCuda()
        c.get_device_properties = lambda device: NS(
            uuid="mock-uuid", name="CPU contract"
        )
        model = model_fixture(c, "ds41")
        g, dist = group_fixture(c)

        class Worker:
            rank = 0
            device = 0
            model_runner = NS(get_model=lambda: model)
            vllm_config = NS(
                parallel_config=NS(
                    pipeline_parallel_size=1,
                    data_parallel_size=1,
                    tensor_parallel_size=8,
                ),
                speculative_config=None,
                cache_config=NS(enable_prefix_caching=False),
                model_config=NS(enforce_eager=True),
                scheduler_config=NS(async_scheduling=False),
            )

            def execute_model(self, batch):
                self.model_runner.execute_model_state = NS(
                    input_batch=NS(req_ids=["k"], num_scheduled_tokens=[2])
                )
                model.run()

            def sample_tokens(self, grammar):
                g.device_communicator.all_gather(tensor(2))

        mods = {
            "vllm.v1.worker.gpu_worker": NS(Worker=Worker),
            "vllm": NS(__version__="fake"),
            "vllm.distributed": NS(
                parallel_state=NS(_groups={"tp:0": lambda: g}, get_tp_group=lambda: g)
            ),
            "torch": NS(
                cuda=c, version=NS(cuda="fake"), distributed=dist, __version__="fake"
            ),
            "torch.distributed": dist,
        }
        batch = NS(
            num_scheduled_tokens={"k": 2},
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
            scheduled_new_reqs=[NS(req_id="k", num_computed_tokens=0)],
            scheduled_spec_decode_tokens={},
            preempted_req_ids=set(),
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, mods),
            patch.dict(
                os.environ,
                {
                    "UNI3SIM_RANK_CAPTURE": "1",
                    "UNI3SIM_RANK_FAMILY": "ds41",
                    "UNI3SIM_DS41_SESSION_ID": "x",
                    "UNI3SIM_DS41_JOURNAL": str(Path(d) / "sched.jsonl"),
                    "UNI3SIM_RANK_PROFILE_BATCHES": "",
                },
            ),
        ):
            worker = importlib.import_module("uni3sim_pro.rank_worker").RankWorker()
            worker.execute_model(batch)
            worker.sample_tokens(None)
            row = json.loads((Path(d) / "rank-0.jsonl").read_text())
            self.assertEqual(row["events"][-1]["backend"], "pynccl")
            self.assertEqual(row["events"][0]["kind"], "prefetch")
            self.assertEqual(row["device_uuid"], "mock-uuid")
