"""Build a portable, deterministic source/data release and its SHA-256 inventory."""

import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
DIRS = {"scripts","uni3sim_pro","sources","tests","docs","config","patches","research","evidence","wheels"}
FILES = {"README.md","requirements.txt",".gitignore","THIRD_PARTY.md","LICENSE"}
PRECOMPRESSED = {".pack",".zip",".whl",".pdf",".png",".zst"}


def build(root, destination):
    entries = []
    for name in FILES:
        if (root/name).is_file():
            entries.append(root/name)
    for name in DIRS:
        entries.extend(p for p in (root/name).rglob("*") if p.is_file() and not p.is_symlink()
                       and "__pycache__" not in p.parts and p.name != ".DS_Store" and p.suffix != ".pyc")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp)/"release.zip"
        with ZipFile(archive,"w") as z:
            def write(name,body):
                record=ZipInfo("Uni3Sim-pro/"+name,(2026,12,1,0,0,0))
                record.create_system=3
                record.external_attr=0o100644 << 16
                record.compress_type=ZIP_STORED if Path(name).suffix.lower() in PRECOMPRESSED else ZIP_DEFLATED
                z.writestr(record,body)
            sums=[]
            for p in sorted(entries,key=lambda f: f.relative_to(root).as_posix()):
                name=p.relative_to(root).as_posix()
                body=p.read_bytes()
                write(name,body)
                sums.append(f"{hashlib.sha256(body).hexdigest()}  {name}\n")
            write("MANIFEST.sha256","".join(sums).encode())
        archive.replace(destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT.parent/"Uni3Sim-pro-2026-12-02-sxm-calibration.zip")
    out=parser.parse_args().out.resolve()
    build(ROOT,out)
    with out.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    (out.parent/(out.name+".sha256")).write_text(f"{digest}  {out.name}\n")
    print(out, digest, out.stat().st_size)
