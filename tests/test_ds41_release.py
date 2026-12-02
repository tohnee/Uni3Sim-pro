"""Ensure the portable release reproduces both synthetic TP schedules."""

import copy
import json
import unittest
from pathlib import Path

from scripts.check_interconnect_release import verify_ds41_fixtures


class DS41ReleaseTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "evidence/ds41"
        self.fixtures = [
            json.loads((root / f"tp{tp}.json").read_text()) for tp in (4, 8)
        ]

    def test_accepts_identical_replay_of_same_trace(self):
        summary = verify_ds41_fixtures(self.fixtures, self.fixtures)
        self.assertEqual(summary["output_tokens"], 8)
        self.assertEqual(summary["world_sizes"], [4, 8])
        self.assertFalse(summary["hardware_run_performed"])

    def test_rejects_stale_archive_or_invalid_evidence_even_if_identical(self):
        for key, wrong in (
            ("hardware_run_performed", True),
            ("speculative_tokens", 1),
            ("revision", "other"),
            ("workload_sha256", "other"),
            ("schedule_sha256", "other"),
            ("world_size", 4),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.fixtures)
                changed[1][key] = wrong
                with self.assertRaises(ValueError):
                    verify_ds41_fixtures(changed, changed)
        with self.assertRaises(ValueError):
            verify_ds41_fixtures(self.fixtures, list(reversed(self.fixtures)))
