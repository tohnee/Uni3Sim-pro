import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


class ReleaseAcceptanceTests(unittest.TestCase):
    def test_tampered_member_cannot_pass_crc_only_verification(self):
        from scripts.check_interconnect_release import unpack

        with TemporaryDirectory() as d:
            path = Path(d) / "archive.zip"
            with ZipFile(path, "w") as z:
                z.writestr("Uni3Sim-pro/data", "tampered")
                z.writestr("Uni3Sim-pro/MANIFEST.sha256", "0" * 64 + "  data\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                unpack(path, Path(d) / "clean")
