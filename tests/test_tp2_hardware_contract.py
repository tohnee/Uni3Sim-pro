import unittest
from types import SimpleNamespace as NS

from tests.test_tp2_hooks import Tensor
from tests.test_vllm_hooks import Event
from tests.tp2_fixture import journals
from uni3sim_pro.tp2_hooks import RankTimer


class HardwareContracts(unittest.TestCase):
    def test_physical_pci_binding_rejects_mig_or_two_slices_of_one_device(self):
        from uni3sim_pro.tp2_cli import physical_pci

        listing = "GPU-AA, 00000000:11:00.0\nGPU-BB, 00000000:21:00.0"
        self.assertEqual(physical_pci(["bb", "GPU-aa"], listing), ["00000000:21:00.0", "00000000:11:00.0"])
        for ids in (["MIG-bb", "aa"], ["GPU-aa", "AA"]):
            with self.assertRaises(ValueError):
                physical_pci(ids, listing)

    def test_allocator_records_reservation_separately_from_kv_traffic(self):
        from uni3sim_pro.tp2_hooks import allocator_geometry
        from uni3sim_pro.tp2_merge import merge

        spec = NS(
            block_size=16, num_kv_heads=4, head_size=128, dtype="torch.bfloat16", page_size_bytes=32768
        )
        config = NS(
            num_blocks=64,
            kv_cache_groups=[NS(layer_names=list(range(36)), kv_cache_spec=spec)],
            kv_cache_tensors=[NS(size=32768 * 64) for _ in range(36)],
        )
        geometry = allocator_geometry(config)
        self.assertEqual(geometry["reserved_bytes"], 75497472)
        self.assertEqual(geometry["groups"][0]["layer_page_bytes"], 32768)
        w, s, r = journals()
        for j in r:
            j[0]["allocator"] = geometry
        raw = merge(w, s, r)
        self.assertEqual(raw["profile"]["rank_allocator"][0], geometry)
        self.assertEqual(raw["copies"], [])
        r[1][0]["allocator"] = dict(geometry, num_blocks=63)
        with self.assertRaisesRegex(ValueError, "KV"):
            merge(w, s, r)

    def test_pynccl_core_excludes_out_of_place_allocation(self):
        stream = NS(now=10000)
        cuda = NS(Event=Event, current_stream=lambda: stream)

        def advance(n):
            stream.now += n

        nccl = NS(ncclAllReduce=lambda *a: advance(2000))

        def pynccl(x):
            advance(600)
            nccl.ncclAllReduce(x)
            return x

        py = NS(all_reduce=pynccl, nccl=nccl)
        comm = NS(device_group=object(), ca_comm=None, pynccl_comm=py, qr_comm=None, symm_mem_comm=None)
        comm.all_reduce = lambda x: py.all_reduce(x)
        comm.gather = comm.all_gather = lambda x: x
        dist = NS(
            all_reduce=lambda *a: None, all_gather_into_tensor=lambda *a: None, gather=lambda *a: None
        )
        rows = []
        obs = RankTimer(cuda, rows.append)
        obs.install(comm, dist)
        out = NS(
            uni3sim_step_id=1,
            uni3sim_seal=False,
            scheduled_new_reqs=[NS(req_id="a", num_computed_tokens=0)],
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"a": 4},
        )
        obs.run(out, lambda _: comm.all_reduce(Tensor()))
        obs.drain(True)
        op = rows[0]["ops"][0]
        self.assertEqual(op["path"], "pynccl")
        self.assertEqual(op["core_end_ns"] - op["core_begin_ns"], 2000)
        self.assertEqual(op["end_ns"] - op["begin_ns"], 2600)
