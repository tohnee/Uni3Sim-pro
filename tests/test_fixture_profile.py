import unittest


class WorkerCost(unittest.TestCase):
    def test_quantifies_unobserved_captured_and_serialized_decisions_on_real_worker_inputs(
        self,
    ):
        from scripts.qwen4_fixture_cost import run

        r = run(3, 1)
        self.assertFalse(r["hardware_run_performed"])
        self.assertEqual(len(r["cases"]), 3)
        for case in r["cases"]:
            self.assertGreater(case["serialized_bytes"], 0)
            self.assertEqual(case["tokens"] * 50, case["decision_rows"])
            path = case["timing_ns"]
            self.assertEqual(set(path), {"unobserved", "captured", "serialized"})
            for timing in path.values():
                self.assertEqual(len(timing["trials"]), 3)
                a, b, c = sorted(timing["trials"])
                self.assertEqual(timing["median"], b)
                self.assertEqual(timing["min"], a)
                self.assertEqual(timing["max"], c)
                self.assertGreater(a, 0)
            overhead = case["paired_overhead_ns"]
            for col, raw in [
                ("capture", ("captured", "unobserved")),
                ("json", ("serialized", "captured")),
            ]:
                self.assertEqual(
                    overhead[col]["trials"],
                    [
                        x - y
                        for x, y in zip(*(path[k]["trials"] for k in raw), strict=True)
                    ],
                )
