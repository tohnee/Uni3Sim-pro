"""Bootstrap offline on the two bundled CPython 3.11 platforms."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import venv


ROOT=Path(__file__).resolve().parents[1]


def find_git_lfs(explicit=None):
    if explicit:
        choices=[Path(explicit)]
    else:
        found=shutil.which("git-lfs")
        git_core=Path(subprocess.check_output(["git","--exec-path"],text=True).strip())
        choices=([Path(found)] if found else []) + [
            Path(sys.executable).parent/"git-lfs",
            git_core/"git-lfs",
            Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/native/git/libexec/git-core/git-lfs"]
    for candidate in choices:
        if candidate.is_file() and os.access(candidate,os.X_OK):
            return candidate.resolve()
    raise ValueError("Install Git LFS or pass --git-lfs /absolute/path/to/git-lfs")


def wheel_directory(system,machine):
    folders={("Darwin","arm64"):"macos-arm64",("Linux","x86_64"):"linux-x86_64"}
    if (system,machine) not in folders:
        raise ValueError("Other platforms: install requirements.txt in a venv, then run scripts/prepare.py")
    return folders[system,machine]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-lfs",type=Path)
    args=parser.parse_args()
    if sys.version_info[:2] != (3,11):
        raise ValueError("run this offline bootstrap with python3.11")
    lfs=find_git_lfs(args.git_lfs)
    wheels=ROOT/"wheels"/wheel_directory(platform.system(),platform.machine())
    folder=ROOT/".venv"
    if not (folder/"pyvenv.cfg").is_file():
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"existing directory is not a virtual environment: {folder}")
        # Relocatable POSIX interpreters use their executable location to find
        # the standard library. Match the symlink behavior of python -m venv.
        venv.EnvBuilder(with_pip=True, symlinks=True).create(folder)
    bins=folder/"bin"
    python=bins/"python"
    tool=bins/"git-lfs"
    if not tool.exists():
        tool.symlink_to(lfs)
    env=dict(os.environ,PATH=str(bins)+os.pathsep+os.environ.get("PATH",""))
    subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check","--no-cache-dir",
                    "--no-index","--find-links",str(wheels),"-r",str(ROOT/"requirements.txt")],check=True,env=env)
    subprocess.run([str(python),str(ROOT/"scripts/prepare.py")],check=True,env=env)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(str(exc))
