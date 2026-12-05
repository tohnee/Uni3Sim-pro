"""Recompute a completed TP8 experiment from journals in a separate process."""

import argparse
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.tp8_calibrate import (
    FAMILIES,
    acceptance_for,
    checksum,
    fit_models,
    jobs,
    report_for,
    unseal,
)
from scripts.unified_session import read
from uni3sim_pro.text_replay import digest


def verify(root):
    spec = read(root / "pipeline.json")
    if (
        spec["mode"] not in ("cpu", "gpu")
        or not spec["workflows"]
        or not set(spec["workflows"]) <= set(FAMILIES)
    ):
        raise ValueError("expected completed run")
    for family, queue in spec["workflows"].items():
        profiles = next(r["profile_batches"] for r in queue if r["name"] == "profile")
        if jobs(family, profiles) != queue:
            raise ValueError("changed job sequence")
        folder = root / family
        report = read(folder / "report.json")
        token = checksum(folder / "freeze.json")
        if token != report.get("freeze_sha256"):
            raise ValueError("freeze signature differs from report")
        artifacts = unseal(folder, token)
        if digest(fit_models(folder)) != digest(artifacts):
            raise ValueError("training-only audit fit differs from stored fit")
        acc = acceptance_for(folder)
        if digest(acc) != digest(read(folder / "acceptance.json")):
            raise ValueError("acceptance report differs")
        if digest(report_for(folder, spec, token, acc)) != digest(report):
            raise ValueError("evaluation differs from frozen report")
        print(family, "verified", flush=True)
    return spec


def archive(root, dest, spec):
    # Keep original inputs, sessions, replay and report files. Engine logs can contain paths.
    if spec["mode"] != "cpu":
        raise ValueError("automatic publishing restricted to CPU fixtures")
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("archive must be outside run")
    for family in spec["workflows"]:
        import json

        sub = dest / family
        sub.mkdir(exist_ok=False, parents=True)
        index = {**spec, "workflows": {family: spec["workflows"][family]}}
        with ZipFile(sub / "raw.zip", "x", ZIP_DEFLATED) as z:
            z.writestr("pipeline.json", json.dumps(index, indent=2) + "\n")
            for source in ("train.json", "holdout.json", "boundary.json"):
                p = root / source
                if p.exists():
                    z.write(p, source)
            for p in sorted((root / family).rglob("*")):
                if p.suffix in {".json", ".jsonl"}:
                    z.write(p, p.relative_to(root))
        for p in sorted((root / family).glob("*.json")):
            shutil.copyfile(p, sub / p.name)
        from scripts.tp8_calibrate import summary

        summary(sub)
        (sub / "raw.zip.sha256").write_text(checksum(sub / "raw.zip") + "  raw.zip\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--archive-dir", type=Path)
    a = p.parse_args()
    spec = verify(a.run)
    if a.archive_dir:
        archive(a.run, a.archive_dir, spec)


if __name__ == "__main__":
    main()
