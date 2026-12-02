import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile


class DistributionTests(unittest.TestCase):
    def test_release_is_reproducible_lists_hashes_and_excludes_checkout_and_private_state(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.package"),"missing project packager")
        from scripts.package import build
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"Uni3Sim-pro"
            root.mkdir()
            for name,body in (("README.md","text"),("uni3sim_pro/app.py","print(1)"),("upstream/uni3sim/cache","temp"),
                              (".git/config","private"),(".venv/data","temp"),("evidence/case.json","{}")):
                p=root/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(body)
            p1=Path(tmp)/"one.zip";p2=Path(tmp)/"two.zip"
            build(root,p1);build(root,p2)
            self.assertEqual(p1.read_bytes(),p2.read_bytes())
            with ZipFile(p1) as z:
                self.assertEqual(set(z.namelist()),{"Uni3Sim-pro/README.md","Uni3Sim-pro/uni3sim_pro/app.py",
                    "Uni3Sim-pro/evidence/case.json","Uni3Sim-pro/MANIFEST.sha256"})
                sums=z.read("Uni3Sim-pro/MANIFEST.sha256").decode()
                self.assertIn(hashlib.sha256(b"text").hexdigest()+"  README.md",sums)

    def test_bootstrap_finds_an_installed_git_lfs_and_selects_compatible_offline_wheels(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.bootstrap"),"missing bootstrap")
        from scripts.bootstrap import wheel_directory, find_git_lfs
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"git-lfs";f.write_text("#!/bin/sh\nexit 0\n");f.chmod(0o755)
            self.assertTrue(find_git_lfs(str(f)).samefile(f))
        self.assertEqual(wheel_directory("Darwin","arm64"),"macos-arm64")
        self.assertEqual(wheel_directory("Linux","x86_64"),"linux-x86_64")
        with self.assertRaises(ValueError): wheel_directory("Linux","mips")
