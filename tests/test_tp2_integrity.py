import tempfile
import unittest
from pathlib import Path

from tests.tp2_fixture import journals
from uni3sim_pro.tp2_merge import merge


class IntegrityTests(unittest.TestCase):
    def test_rank_allocator_cannot_exceed_physical_memory(self):
        window, sched, workers = journals()
        workers[1][0]["device"]["memory_bytes"] = 1024
        with self.assertRaisesRegex(ValueError, "capacity"):
            merge(window, sched, workers)

    def test_disk_capture_must_match_rank_journal_before_scoring(self):
        from tests.tp2_fixture import write_fixture
        from uni3sim_pro.__main__ import read, save
        from uni3sim_pro.tp2_cli import checked_capture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root, "h20")
            dest = root / "off-eval"
            self.assertEqual(checked_capture(dest)["kind"], "synthetic_fixture")
            p = dest / "capture.json"
            r = read(p)
            r["steps"][0]["rank_steps"][0]["ops"][0]["core_end_ns"] += 100
            save(p, r)
            with self.assertRaisesRegex(ValueError, "journal"):
                checked_capture(dest)
