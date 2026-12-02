import unittest


class JobTests(unittest.TestCase):
    def test_diagnostic_job_stays_on_same_allocation_and_requires_both_copy_directions(self):
        from uni3sim_pro.sxm_cli import diagnostic_commands
        from pathlib import Path

        commands = diagnostic_commands("python", "h100-sxm-80gb", Path("/tmp/run"), True, True)
        eviction, counters = commands
        self.assertEqual(eviction[:5], ["python", "-m", "uni3sim_pro", "tp2", "capture"])
        self.assertIn("cpu-offload", eviction)
        self.assertEqual(
            [eviction[i + 1] for i, x in enumerate(eviction) if x == "--require-copy"], ["H2D", "D2H"]
        )
        self.assertIn("/tmp/run/profile.json", counters)
        self.assertEqual(diagnostic_commands("python", "h100-sxm-80gb", Path("/tmp/run"), False, False), [])
