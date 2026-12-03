import copy
import json
import unittest
from importlib.util import find_spec
from pathlib import Path


class CounterexampleTests(unittest.TestCase):
    def test_reconciles_window_and_request_b_across_both_modes(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.phasecal_counterexample"),
            "missing fixture attribution",
        )
        from uni3sim_pro.phasecal_counterexample import explain

        data = json.loads(
            (
                Path(__file__).resolve().parents[1] / "evidence/dspark/tp8.json"
            ).read_text()
        )
        result = explain(data)
        for mode in ("fixed", "free"):
            for arm in ("off", "on"):
                r = result[mode][arm]
                self.assertAlmostEqual(
                    r["p90_tpot_ns"],
                    data[arm][mode]["scores"]["inferencex"]["p90_tpot_ns"],
                )
                for req in r["requests"].values():
                    self.assertEqual(
                        req["last_minus_first_ns"],
                        sum(req["span_components_ns"].values()),
                    )
        self.assertLess(
            result["free"]["on"]["window_ns"], result["free"]["off"]["window_ns"]
        )
        b = result["free"]["on"]["requests"]["b"]
        self.assertEqual(b["span_components_ns"]["target"], 14186641)
        self.assertEqual(b["span_components_ns"]["draft"], 759489)
        corrupt = copy.deepcopy(data)
        corrupt["on"]["free"]["steps"][1]["target_ns"] += 1
        with self.assertRaises(ValueError):
            explain(corrupt)
