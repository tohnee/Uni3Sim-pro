import importlib.util
from types import SimpleNamespace as NS
import unittest
from tests.test_calibration import sample, MS


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.vllm_observation"),
            "missing scheduler and GPU observation",
        )
        from uni3sim_pro import vllm_observation

        self.o = vllm_observation

    def test_new_cached_and_prefix_hit_context_come_from_scheduler_output_before_execution(self):
        s = NS(
            num_scheduled_tokens={"x": 2, "y": 1},
            scheduled_new_reqs=[NS(req_id="x", num_computed_tokens=16)],
            scheduled_cached_reqs=NS(req_ids=["y"], num_computed_tokens=[21]),
        )
        self.assertEqual(
            self.o.members(s),
            [dict(id="x", before=16, scheduled=2, ids=[]), dict(id="y", before=21, scheduled=1, ids=[])],
        )
        s.scheduled_cached_reqs.req_ids = []
        with self.assertRaises(ValueError):
            self.o.members(s)

    def test_native_swap_charges_padded_stride_per_mapping_and_checks_direction(self):
        class Tensor:
            def __init__(self, device):
                self.device = NS(type=device)

            def element_size(self):
                return 2

            def stride(self, dim):
                return 1152

        self.assertEqual(
            self.o.swap_payload(Tensor("cuda"), Tensor("cpu"), NS(shape=(3, 2))), ("D2H", 6912)
        )
        self.assertEqual(
            self.o.swap_payload(Tensor("cpu"), Tensor("cuda"), NS(shape=(2, 2))), ("H2D", 4608)
        )
        with self.assertRaises(ValueError):
            self.o.swap_payload(Tensor("cpu"), Tensor("cpu"), NS(shape=(2, 2)))

    def test_assembler_excludes_warmup_checks_clock_seal_and_keeps_background_copies(self):
        r = sample()
        window = {k: r[k] for k in ("window_start_ns", "window_end_ns", "requests")}
        profile = dict(r["profile"], kv_mode="cpu-offload")
        meta = dict(kind="meta", profile=profile, clock_id="boot-A", run_id="trial")
        journal = [meta, dict(kind="step", step=dict(r["steps"][0], id=99, members=[dict(id="warm")]))]
        journal.extend(dict(kind="step", step=s) for s in r["steps"])
        journal.append(
            dict(
                kind="copy",
                copy=dict(
                    request_id="a",
                    step=55,
                    direction="D2H",
                    bytes=4096,
                    job=10,
                    gpu_ns=MS,
                    gpu_start_ns=MS,
                    gpu_end_ns=2 * MS,
                ),
            )
        )
        journal.append(dict(kind="sealed", run_id="trial"))
        assembled = self.o.assemble(window, journal, "trial", "boot-A", source_kind="synthetic_fixture")
        self.assertEqual(len(assembled["steps"]), 4)
        self.assertIsNone(assembled["copies"][0]["step"])
        self.assertEqual(assembled["copies"][0]["source_step"], 55)
        for records, clock in ((journal[:-1], "boot-A"), (journal, "boot-B"), (journal + [meta], "boot-A")):
            with self.assertRaises(ValueError):
                self.o.assemble(window, records, "trial", clock)
