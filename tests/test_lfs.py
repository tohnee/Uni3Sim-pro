import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT=Path(__file__).resolve().parents[1]


class LfsTests(unittest.TestCase):
    def test_offline_restore_materializes_all_objects_and_refuses_to_overwrite_a_user_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)/"tree"
            cmd=[sys.executable,"scripts/prepare.py","--dest",str(repo)]
            subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True)
            idx=ROOT/"sources/lfs-manifest.json"
            self.assertTrue(idx.exists(),"missing authenticated LFS inventory")
            items=json.loads(idx.read_text())["files"]
            self.assertEqual(len(items),324)
            for row in items:
                content=(repo/row["path"]).read_bytes()
                self.assertEqual(len(content),row["bytes"])
                self.assertEqual(hashlib.sha256(content).hexdigest(),row["oid"])
            target=repo/items[0]["path"]
            target.write_bytes(b"local research edit")
            r=subprocess.run(cmd,cwd=ROOT,capture_output=True)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(target.read_bytes(),b"local research edit")
