import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class BootstrapTests(unittest.TestCase):
    def test_fresh_offline_environment_runs_with_a_relocatable_posix_python(self):
        root = Path(__file__).resolve().parents[1]
        interpreter = shutil.which("python3.11") or sys._base_executable
        with tempfile.TemporaryDirectory() as scratch:
            checkout = Path(scratch) / "project"
            scripts = checkout / "scripts"
            scripts.mkdir(parents=True)
            shutil.copy2(root / "scripts/bootstrap.py", scripts / "bootstrap.py")
            shutil.copy2(root / "requirements.txt", checkout / "requirements.txt")
            (checkout / "wheels").symlink_to(root / "wheels", target_is_directory=True)
            # Probe the exact interpreter and dependencies handed to prepare.py.
            (scripts / "prepare.py").write_text(
                "import numpy, yaml, zstandard, sys\n"
                "from pathlib import Path\n"
                "assert Path(sys.prefix).resolve() == (Path.cwd() / '.venv').resolve()\n"
            )
            run = subprocess.run([interpreter, "scripts/bootstrap.py"], cwd=checkout,
                                 env={**os.environ, "PIP_NO_INDEX": "1"}, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr[-3000:])
            self.assertTrue((checkout / ".venv/bin/python").is_symlink())
