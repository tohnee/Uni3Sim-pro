"""Restore the pinned shallow Git trees from portable packs and apply the research hook."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from bootstrap import find_git_lfs


ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "sources/lock.json").read_text())
PATCHES = tuple(ROOT / "patches" / name for name in
                ("cold-restore.patch", "vllm-pypi-wheel.patch", "interconnect.patch"))


def git(where, *args, check=True, stdin=None):
    cmd = ["git", "-c", "filter.lfs.process=", "-c", "filter.lfs.smudge=cat",
           "-c", "filter.lfs.clean=cat", "-c", "filter.lfs.required=false", "-C", str(where), *args]
    return subprocess.run(cmd, stdin=stdin, check=check, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def restore(where, info):
    pack = ROOT / "sources" / info["pack"]
    with pack.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"corrupt source pack {pack.name}")
        data.seek(0)
        where.mkdir(parents=True, exist_ok=True)
        git(where, "init", "-q")
        git(where, "index-pack", "--stdin", stdin=data)
    (where / ".git/shallow").write_text(info["commit"] + "\n")
    git(where, "checkout", "--quiet", "--detach", info["commit"])
    git(where, "remote", "add", "origin", info["url"])
    if info == LOCK["uni3sim"]:
        for name, command in (("process","git-lfs filter-process"),("clean","git-lfs clean -- %f"),
                              ("smudge","git-lfs smudge -- %f"),("required","true")):
            git(where, "config", "--local", "filter.lfs." + name, command)


def hydrate(where):
    manifest = json.loads((ROOT / "sources/lfs-manifest.json").read_text())
    archive = ROOT / "sources/lfs-objects.zip"
    pending = {}
    sizes = {}
    for entry in manifest["files"]:
        oid, size = entry["oid"], entry["bytes"]
        path = where / entry["path"]
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n".encode()
        data = path.read_bytes()
        if data == pointer:
            pending.setdefault(oid, []).append(path)
        elif len(data) != size or hashlib.sha256(data).hexdigest() != oid:
            raise ValueError(f"local LFS edit preserved: {path}")
        sizes[oid] = size
    objects = where / ".git/lfs/objects"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["archive_sha256"]:
            raise ValueError("corrupt LFS payload ZIP")
    with zipfile.ZipFile(archive) as blobs:
        for oid, size in sizes.items():
            obj = objects / oid[:2] / oid[2:4] / oid
            cached = obj.is_file()
            content = obj.read_bytes() if cached else blobs.read(oid)
            if len(content) != size or hashlib.sha256(content).hexdigest() != oid:
                raise ValueError(f"corrupt LFS object {oid}")
            for target in ([] if cached else [obj]) + pending.get(oid, []):
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                    f.write(content)
                os.chmod(f.name, 0o644)
                os.replace(f.name, target)
    # Refresh the index stat cache through the actual LFS filter. Leaving
    # pointer-length stat entries would mark every hydrated payload modified.
    paths = [row["path"] for row in manifest["files"]]
    if git(where, "diff", "--cached", "--quiet", "--", *paths, check=False).returncode:
        raise ValueError("staged LFS edits preserved; use a separate checkout")
    lfs = find_git_lfs()
    env = dict(os.environ, PATH=os.pathsep.join((str(lfs.parent),str(Path(sys.executable).parent),
                                                 os.environ.get("PATH",""))))
    subprocess.run(["git","-C",str(where),"-c","filter.lfs.process=git-lfs filter-process",
                    "-c","filter.lfs.required=true","add","--",*paths],check=True,env=env)


def check_and_build(where):
    for key, repo in (("uni3sim", where), ("protobridge", where / "third_party/protobridge")):
        if not (repo / ".git").exists():
            raise ValueError(f"existing directory is not the pinned checkout: {repo}")
        sha = git(repo, "rev-parse", "HEAD").stdout.decode().strip()
        tree = git(repo, "rev-parse", "HEAD^{tree}").stdout.decode().strip()
        if (sha, tree) != (LOCK[key]["commit"], LOCK[key]["tree"]):
            raise ValueError(f"unexpected {key} revision in {repo}")
    hydrate(where)
    git(where, "submodule", "init", "--", "third_party/protobridge")
    for patch in PATCHES:
        if git(where, "apply", "--reverse", "--check", str(patch), check=False).returncode:
            git(where, "apply", "--check", str(patch))
            git(where, "apply", str(patch))
    build = where / "build"
    build.mkdir(exist_ok=True)
    target = build / "lru_sim.so"
    source = where / "src/kernel/csrc/lru_sim.c"
    if not target.is_file() or target.stat().st_mtime < source.stat().st_mtime:
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            lib = Path(tmp) / "lru_sim.so"
            subprocess.run([os.environ.get("CC","cc"),"-O3","-shared","-fPIC","-o",str(lib),str(source)],check=True)
            lib.replace(target)


def prepare(dest):
    if dest.exists():
        check_and_build(dest)
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tree = Path(tmp) / "checkout"
        restore(tree, LOCK["uni3sim"])
        restore(tree / "third_party/protobridge", LOCK["protobridge"])
        check_and_build(tree)
        tree.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT/"upstream/uni3sim")
    dest = parser.parse_args().dest.resolve()
    try:
        prepare(dest)
    except subprocess.CalledProcessError as e:
        raise SystemExit((e.stderr or b"").decode(errors="replace") or str(e))
    except (ValueError, OSError) as e:
        raise SystemExit(str(e))
    print(dest)
