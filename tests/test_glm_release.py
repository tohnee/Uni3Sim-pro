import unittest
from copy import deepcopy

from scripts import check_interconnect_release as release


class ReleaseTests(unittest.TestCase):
    def test_paired_fixture_proves_both_simulated_branches_without_gpu_claims(self):
        verify = getattr(release, "verify_glm_fixtures", None)
        self.assertIsNotNone(verify, "missing GLM archive acceptance")

        def branch(n):
            return {"steps": [{}] * n, "scores": {"inferencex": {"output_tokens": 5}}}

        rows = [
            {
                "model": "zai-org/GLM-5.3-Flash",
                "world_size": n,
                "modality": "text",
                "speculative_tokens": 0,
                "hardware_run_performed": False,
                "source_kind": "synthetic_fixture",
                "workload_sha256": "same",
                "schedule_sha256": "schedule",
                "fixed": branch(6),
                "free": branch(3),
                "first_shape_difference": {"index": 0},
            }
            for n in (4, 8)
        ]
        self.assertEqual(verify(rows, deepcopy(rows))["gpu_sessions"], 0)
        for change in (
            {"hardware_run_performed": True},
            {"world_size": 4},
            {"workload_sha256": "different"},
            {"speculative_tokens": 1},
        ):
            broken = deepcopy(rows)
            broken[1].update(change)
            with self.assertRaises(ValueError):
                verify(broken, deepcopy(broken))
