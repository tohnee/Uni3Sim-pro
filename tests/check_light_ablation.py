"""Regression check on published Qwen4 results, run after the release evidence exists."""

import unittest


class TestAblation(unittest.TestCase):
    def test_shifted_windows_and_absolute_errors(self):
        from scripts.qwen4_light_ablation import report

        data = report()
        self.assertEqual(len(data["sessions"]), 3)
        for s in data["sessions"]:
            self.assertLess(s["admission_upper_bound_ns"]["delta"], data["lag_ns"])
            for a, b in [("baseline", "lag_only"), ("cost_only", "calibrated")]:
                self.assertEqual(
                    s["times"][b]["window_ns"] - s["times"][a]["window_ns"],
                    data["lag_ns"],
                )
            for row in s["metrics"]["inferencex"].values():
                x = row["attribution"]
                self.assertAlmostEqual(x["absolute_error_change"], x["cost"] + x["lag"])


if __name__ == "__main__":
    unittest.main()
