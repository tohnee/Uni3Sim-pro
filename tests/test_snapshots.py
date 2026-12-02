from pathlib import Path
import unittest
from uni3sim_pro.reference import verify


class SnapshotTests(unittest.TestCase):
    def test_native_api_observations_supply_the_measured_rate_and_latency_fields(self):
        r=verify(Path(__file__).resolve().parents[1]/"research")
        self.assertEqual(r.get("raw_api_rows_verified"),16)
        self.assertEqual(r.get("dated_responses"),5)
