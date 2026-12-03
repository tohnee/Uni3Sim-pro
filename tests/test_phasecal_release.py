import copy
import unittest

from scripts import check_interconnect_release as checker


class PhasecalPackageTests(unittest.TestCase):
    def test_clean_release_refuses_real_gpu_labels_and_missing_control(self):
        self.assertTrue(
            hasattr(checker, "verify_phasecal_boards"),
            "missing calibrated release check",
        )
        modes = {m: {} for m in ("fixed", "free", "observed", "control")}
        r = {
            "world_size": 8,
            "engram_placement": "host",
            "hardware_run_performed": False,
            "boards": {"h20-sxm-141gb": modes, "h100-sxm-80gb": modes},
        }
        self.assertEqual(checker.verify_phasecal_boards(r, r)["gpu_sessions"], 0)
        for bad in (dict(r, hardware_run_performed=True), dict(r, world_size=4)):
            with self.assertRaises(ValueError):
                checker.verify_phasecal_boards(bad, bad)
        missing = copy.deepcopy(r)
        missing["boards"]["h20-sxm-141gb"].pop("control")
        with self.assertRaises(ValueError):
            checker.verify_phasecal_boards(missing, missing)
