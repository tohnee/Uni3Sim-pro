import pickle
import unittest
from types import SimpleNamespace as NS

from tests.test_vllm_hooks import Event


class Tensor:
    def is_contiguous(self):
        return True

    def __init__(self, shape=(2, 3)):
        self.shape = shape
        self.dtype = "torch.bfloat16"

    def element_size(self):
        return 2

    def numel(self):
        import math

        return math.prod(self.shape)


class ObserverTests(unittest.TestCase):
    def test_scheduler_tags_survive_mp_pickle_and_seal_once(self):
        from uni3sim_pro.tp2_hooks import SchedulerJournal

        events = []
        j = SchedulerJournal("run1", events.append)

        def sched(key):
            return NS(
                scheduled_new_reqs=[NS(req_id=key, num_computed_tokens=0)],
                scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={key: 4},
            )

        key = "cmpl-run1-xyz-0"
        obj = sched(key)
        j.begin(obj, 100)
        self.assertEqual(pickle.loads(pickle.dumps(obj)).uni3sim_step_id, 0)
        results = {0: NS(outputs=[NS(request_id=key, new_token_ids=[73], finish_reason=None)])}
        j.finish(obj, results, 200)
        self.assertEqual(events[0]["members"][0]["ids"], [73])
        marker = "cmpl-uni3seal-run1-0"
        for _ in range(2):
            obj = sched(marker)
            j.begin(obj, 300)
            self.assertTrue(obj.uni3sim_seal)
            j.finish(obj, {0: NS(outputs=[NS(request_id=marker, new_token_ids=[2], finish_reason=0)])}, 400)
        self.assertEqual([e["kind"] for e in events], ["step", "sealed"])

    def test_observe_actual_successful_dispatch_and_wire_interval(self):
        from uni3sim_pro.tp2_hooks import RankTimer

        stream = NS(now=10000)
        cuda = NS(Event=Event, current_stream=lambda: stream)
        group = object()

        def work(result, ns):
            stream.now += ns
            return result

        dist = NS(
            all_gather_into_tensor=lambda output, inp, group=None: work(None, 3000),
            all_reduce=lambda *a, **kw: work(None, 1500),
            gather=lambda *a, **kw: None,
        )
        custom = NS(custom_all_reduce=lambda x: work(None, 100))
        nccl = NS(all_reduce=lambda x: work(x, 2000))
        comm = NS(device_group=group, ca_comm=custom, pynccl_comm=nccl, qr_comm=None, symm_mem_comm=None)

        def reduce(x):
            return custom.custom_all_reduce(x) or nccl.all_reduce(x)

        def gather(x, dim=-1):
            result = Tensor((2, 6))
            dist.all_gather_into_tensor(result, x, group=group)
            return work(result, 500)

        comm.all_reduce = reduce
        comm.all_gather = gather
        comm.gather = lambda x: None
        journal = []
        timer = RankTimer(cuda, journal.append)
        timer.install(comm, dist)
        out = NS(
            uni3sim_step_id=9,
            uni3sim_seal=False,
            scheduled_new_reqs=[NS(req_id="id", num_computed_tokens=0)],
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={"id": 4},
        )

        def execute(_):
            a = Tensor()
            comm.all_reduce(a)
            return comm.all_gather(a)

        self.assertEqual(timer.run(out, execute).shape, (2, 6))
        self.assertEqual(journal, [])  # fake events never query ready
        mark = NS(uni3sim_step_id=None, uni3sim_seal=True)
        timer.run(mark, lambda _: None)
        timer.run(mark, lambda _: None)
        self.assertEqual([r["kind"] for r in journal], ["step", "sealed"])
        a, b = journal[0]["ops"]
        self.assertEqual([a["path"], b["path"]], ["pynccl", "torch_nccl"])
        self.assertEqual((b["input_bytes"], b["output_bytes"]), (12, 24))
        self.assertEqual(b["core_end_ns"] - b["core_begin_ns"], 3000)
        self.assertEqual(b["end_ns"] - b["begin_ns"], 3500)
        self.assertEqual(journal[0]["gpu_ns"], 5600)
