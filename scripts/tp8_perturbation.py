"""Isolate observation load across fresh TP8 text services on one node."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

from scripts.tp8_calibrate import (
    FAMILIES,
    ROOT,
    TARGETS,
    checksum,
    digest,
    read,
    save_new,
)
from uni3sim_pro.rank_launch import rank_env

LEVELS = ("none", "light", "full")
PHASES = ("train", "holdout")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=(*FAMILIES, "both"))
    p.add_argument("target", choices=TARGETS)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    for phase, plan in zip(PHASES, ("smoke", "holdout"), strict=True):
        p.add_argument(
            "--" + phase + "-plan",
            type=Path,
            default=ROOT / "config" / f"rank-{plan}-plan.json",
        )
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--disable-custom-all-reduce", action="store_true")
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--startup-timeout", type=int, default=3600)
    a = p.parse_args(argv)
    if (
        min(a.rounds, a.budget, a.cap, a.max_len, a.startup_timeout) < 1
        or a.budget < a.cap
    ):
        p.error("invalid rounds or scheduler limits")
    a.families = list(FAMILIES) if a.model == "both" else [a.model]
    a.out = a.out.resolve()
    return a


def orders(n):
    train = []
    for i in range(n):
        k = i % 3
        arr = list(LEVELS[k:] + LEVELS[:k])
        train.append(arr if i // 3 % 2 == 0 else arr[::-1])
    return {"train": train, "holdout": [x[::-1] for x in train]}


def prepare(a):
    from uni3sim_pro import ds41_model, qwen4_model
    from uni3sim_pro.vllm_client import check_plan

    sizes = {
        "qwen4": qwen4_model.text_config()["vocab_size"],
        "ds41": ds41_model.text_config()["vocab_size"],
    }
    plans = {"train": read(a.train_plan), "holdout": read(a.holdout_plan)}
    ids = {}
    for phase, plan in plans.items():
        check_plan(plan, a.max_len, vocab_size=min(sizes[f] for f in a.families))
        ids[phase] = {tuple(r["prompt_ids"]) for r in plan["requests"]}
    if ids["train"] & ids["holdout"]:
        raise ValueError("holdout includes training prompt")
    spec = {
        "schema": 1,
        "mode": "cpu" if a.cpu else "dry_run" if a.dry_run else "gpu",
        "plan_sha256": {k: digest(v) for k, v in plans.items()},
        "orders": orders(a.rounds),
        "balanced_positions": a.rounds % 3 == 0,
        "modality": "text",
        "speculative_tokens": 0,
        "tp": 8,
        **{
            k: getattr(a, k)
            for k in (
                "families",
                "rounds",
                "max_len",
                "cap",
                "budget",
                "disable_custom_all_reduce",
                "target",
            )
        },
    }
    a.out.mkdir(exist_ok=False, parents=True)
    for phase, plan in plans.items():
        save_new(a.out / (phase + "-plan.json"), plan)
    save_new(a.out / "pipeline.json", spec)
    return spec


@contextmanager
def hook_scope(family, level, dest):
    before = dict(os.environ)
    try:
        for k in (
            "UNI3SIM_PHASECAL",
            "UNI3SIM_RANK_PROFILE_BATCHES",
            "UNI3SIM_DS41_JOURNAL",
            "UNI3SIM_QWEN4_JOURNAL",
            "UNI3SIM_TRIO_CPU",
            "UNI3SIM_RANK_SESSION",
        ):
            os.environ.pop(k, None)
        if level != "none":
            os.environ[f"UNI3SIM_{family.upper()}_JOURNAL"] = str(
                dest / "scheduler.jsonl"
            )
        rank_env(os.environ, level == "full", family, light=level == "light")
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


def capture(a, spec, family, phase, idx, level):
    from uni3sim_pro import ds41_probe, qwen4_probe

    dest = a.out / family / f"{phase}-{idx}" / level
    plan = a.out / (phase + "-plan.json")
    if digest(read(plan)) != spec["plan_sha256"][phase]:
        raise ValueError("plan changed")
    opts = argparse.Namespace(
        **{
            **vars(a),
            "family": family,
            "tp": 8,
            "out": dest,
            "mode": "control" if level == "none" else "observed",
            "capture_level": level,
            "rank_capture": level == "full",
            "port": 0,
            "warmup": True,
            "plan": plan,
            "dspark_k": 0,
            "engram_placement": "host",
            "max_seqs": a.cap,
            "resource_timeline": True,
        }
    )
    with hook_scope(family, level, dest):
        probe = {"ds41": ds41_probe, "qwen4": qwen4_probe}[family]
        launch = probe.plan(opts)
        if launch["full_model_status"] == "unsupported":
            raise ValueError("unsupported launch")
        launch["capture_level"] = level
        if a.dry_run:
            dest.mkdir(parents=True)
        else:
            serve(opts, launch)
        save_new(dest / "launch.json", launch)


def serve(opts, launch):
    import json
    import sys
    import tempfile
    from shlex import quote

    from scripts.glm_session import session

    print(opts.family, opts.out.parent.name, opts.capture_level, flush=True)
    if opts.cpu:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "launcher"
            path.write_text(
                "#!/bin/bash\nset -eu\nshift 2\nexec "
                + quote(sys.executable)
                + f' -m tests.glm_loopback_server --family {opts.family} "$@"\n'
            )
            path.chmod(0o755)
            os.environ[f"{opts.family.upper()}_PYTHON"] = str(path)
            os.environ["UNI3SIM_TRIO_CPU"] = opts.family
            session(opts)
    else:
        session(opts)
    if read(opts.out / "session.json")["hardware_run_performed"] is not (not opts.cpu):
        raise ValueError("hardware provenance mismatch")
    if opts.cpu:
        clock = read(opts.out / "client.json")["clock_domain"]
        argv = launch["serve_argv"]
        argv[0] = "<service-python>"
        argv[argv.index("serve") + 1] = "<snapshot>"
        for f in opts.out.glob("*.json*"):
            data = f.read_text().replace(clock, "cpu-loopback-host")
            if f.suffix == ".json":
                data = json.dumps(json.loads(data), separators=(",", ":")) + "\n"
            f.write_text(data)


def capture_phase(a, spec, family, phase):
    for idx, order in enumerate(spec["orders"][phase]):
        for level in order:
            capture(a, spec, family, phase, idx, level)


def check_hooks(family, level, argv):
    from uni3sim_pro.rank_launch import SCHEDULERS, WORKER

    for flag, expected in (
        ("--scheduler-cls", SCHEDULERS[family] if level != "none" else None),
        ("--worker-cls", WORKER if level == "full" else None),
    ):
        if (
            argv.count(flag) != int(expected is not None)
            or expected
            and argv[argv.index(flag) + 1] != expected
        ):
            raise ValueError(f"{level} launch uses unexpected {flag}")
    if "--speculative-config" in argv:
        raise ValueError("speculative decoding disabled in this experiment")


def verify_time(session, warmup, client, prev, sealed, phase):
    a, b = session["started_ns"], session["finished_ns"]
    if (
        not prev
        <= a
        <= warmup["window_start_ns"]
        < warmup["window_end_ns"]
        <= client["window_start_ns"]
        < client["window_end_ns"]
        <= b
    ):
        raise ValueError("overlapping or reordered sessions")
    if (phase == "train" and b >= sealed) or (phase == "holdout" and sealed >= a):
        raise ValueError("session on incorrect side of freeze")
    return b


def model_spec(folder, spec):
    return dict(spec, families=[folder.name])


def rounds(folder, spec, phase):
    return [folder / f"{phase}-{idx}" for idx in range(spec["rounds"])]


def inventory(folder, spec, phase):
    phases = rounds(folder, spec, phase)
    if set(phases) != set(folder.glob(f"{phase}-*")):
        raise ValueError("incomplete rounds")
    files = {}
    for p in phases:
        if {x.name for x in p.iterdir() if x.is_dir()} != set(LEVELS):
            raise ValueError("incomplete levels")
        for f in sorted(p.rglob("*")):
            if f.suffix in (".json", ".jsonl"):
                files[str(f.relative_to(folder))] = checksum(f)
    return files


def seal(folder, spec, artifact):
    from time import monotonic_ns

    if list(folder.glob("holdout-*")):
        raise ValueError("holdout started before freeze")
    train = inventory(folder, spec, "train")
    save_new(folder / "artifact.json", artifact)
    save_new(
        folder / "freeze.json",
        {
            "sealed_ns": monotonic_ns(),
            "spec_sha256": digest(model_spec(folder, spec)),
            "artifact_sha256": checksum(folder / "artifact.json"),
            "training_sha256": train,
        },
    )
    return checksum(folder / "freeze.json")


def unseal(folder, spec, token):
    frozen = read(folder / "freeze.json")
    if checksum(folder / "freeze.json") != token or frozen["spec_sha256"] != digest(
        model_spec(folder, spec)
    ):
        raise ValueError("frozen experiment changed")
    if frozen["artifact_sha256"] != checksum(folder / "artifact.json") or frozen[
        "training_sha256"
    ] != inventory(folder, spec, "train"):
        raise ValueError("training inputs or artifact changed")
    return read(folder / "artifact.json")


def verify_sessions(folder, spec):
    from scripts.tp8_calibrate import check_prompts
    from uni3sim_pro import ds41_model, qwen4_model

    model = {"ds41": ds41_model.MODEL, "qwen4": qwen4_model.MODEL}[folder.name]
    if spec["orders"] != orders(spec["rounds"]) or spec["mode"] not in ("cpu", "gpu"):
        raise ValueError("invalid workflow spec")
    end = 0
    sealed = read(folder / "freeze.json")["sealed_ns"]
    domains = set()
    for phase in PHASES:
        plan = read(folder.parent / (phase + "-plan.json"))
        token = digest(plan)
        if token != spec["plan_sha256"][phase]:
            raise ValueError("workflow plan changed")
        for i, order in enumerate(spec["orders"][phase]):
            for level in order:
                p = folder / f"{phase}-{i}" / level
                run = read(p / "session.json")
                server = read(p / "server.json")
                check_hooks(folder.name, level, read(p / "launch.json")["serve_argv"])
                if any(
                    run[k] != spec[k]
                    for k in (
                        "target",
                        "budget",
                        "cap",
                        "max_len",
                        "disable_custom_all_reduce",
                    )
                ):
                    raise ValueError("session differs from workflow")
                if (
                    run["model"] != model
                    or run.get("warmup") is not True
                    or run["hardware_run_performed"] is not (spec["mode"] == "gpu")
                ):
                    raise ValueError("unexpected model, source or warmup")
                if spec["mode"] == "gpu":
                    check_hooks(folder.name, level, server["serve_argv"])
                elif len(set(server["worker_pids"])) != 8:
                    raise ValueError("expected 8 CPU workers at each tier")
                warm = read(p / "warmup-client.json")
                client = read(p / "client.json")
                if digest(read(p / "plan.json")) != token:
                    raise ValueError("session plan differs from workflow")
                for doc in (client, warm):
                    domains.add(doc["clock_domain"])
                    check_prompts(plan, doc["workload"])
                    if doc["session_id"] != run["session_id"]:
                        raise ValueError("warmup/client session mismatch")
                if set(warm["engine_ids"].values()) & set(
                    client["engine_ids"].values()
                ):
                    raise ValueError("overlapping engine requests")
                end = verify_time(
                    run,
                    warm["client_trace"],
                    client["client_trace"],
                    end,
                    sealed,
                    phase,
                )
    if len(domains) != 1:
        raise ValueError("expected one monotonic host clock")


def finish_training(folder, spec):
    from uni3sim_pro.perturbation import fit

    print(folder.name, "fitting", flush=True)
    artifact = fit(rounds(folder, spec, "train"))
    return seal(folder, spec, artifact)


def report_for(folder, spec, token):
    from uni3sim_pro.perturbation import evaluate

    verify_sessions(folder, spec)
    artifact = unseal(folder, spec, token)
    report = evaluate(artifact, rounds(folder, spec, "holdout"))
    unseal(folder, spec, token)
    return report


def end_inventory(folder, spec):
    return {
        "freeze_sha256": checksum(folder / "freeze.json"),
        "holdout_sha256": inventory(folder, spec, "holdout"),
        "summary_sha256": checksum(folder / "summary.md"),
        "report_sha256": checksum(folder / "report.json"),
    }


def finalize(folder, spec, token):
    from uni3sim_pro.perturbation import render

    report = report_for(folder, spec, token)
    save_new(folder / "report.json", report)
    with (folder / "summary.md").open("x") as stream:
        stream.write(render(report))
    save_new(folder / "result-index.json", end_inventory(folder, spec))
    print(folder / "summary.md", flush=True)


def run(a):
    spec = prepare(a)
    for family in a.families:
        folder = a.out / family
        capture_phase(a, spec, family, "train")
        if not a.dry_run:
            token = finish_training(folder, spec)
        capture_phase(a, spec, family, "holdout")
        if not a.dry_run:
            finalize(folder, spec, token)


def verify(src):
    from uni3sim_pro.perturbation import fit, render

    spec = read(src / "pipeline.json")
    if not spec["families"] or not set(spec["families"]) <= set(FAMILIES):
        raise ValueError("expected pinned families")
    for family in spec["families"]:
        folder = src / family
        result = read(folder / "result-index.json")
        if result != end_inventory(folder, spec):
            raise ValueError("published inputs changed")
        artifact = unseal(folder, spec, result["freeze_sha256"])
        if digest(artifact) != digest(fit(rounds(folder, spec, "train"))):
            raise ValueError("recomputed fit differs")
        actual = report_for(folder, spec, result["freeze_sha256"])
        if (
            digest(actual) != digest(read(folder / "report.json"))
            or render(actual) != (folder / "summary.md").read_text()
        ):
            raise ValueError("recomputed report differs")
        print(family, "verified", flush=True)
    return spec


def archive(src, dest):
    import json
    import shutil
    from zipfile import ZIP_DEFLATED, ZipFile

    spec = verify(src)
    if spec["mode"] != "cpu" or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("expected portable CPU archive in a separate folder")
    for family in spec["families"]:
        d = dest / family
        d.mkdir(parents=True)
        folder = src / family
        with ZipFile(d / "raw.zip", "x", ZIP_DEFLATED) as z:
            z.writestr(
                "pipeline.json", json.dumps(model_spec(folder, spec), indent=2) + "\n"
            )
            for phase in PHASES:
                p = src / (phase + "-plan.json")
                z.write(p, p.name)
            for p in sorted(folder.rglob("*")):
                if p.suffix in (".json", ".jsonl", ".md"):
                    z.write(p, p.relative_to(src))
        for p in (
            "summary.md",
            "report.json",
            "artifact.json",
            "freeze.json",
            "result-index.json",
        ):
            shutil.copyfile(folder / p, d / p)
        (d / "raw.zip.sha256").write_text(checksum(d / "raw.zip") + "  raw.zip\n")


def main():
    import sys

    if sys.argv[1:2] == ["verify"]:
        p = argparse.ArgumentParser(description="Verify a completed experiment")
        p.add_argument("src", type=Path)
        p.add_argument("--archive-dir", type=Path)
        args = p.parse_args(sys.argv[2:])
        if args.archive_dir:
            archive(args.src, args.archive_dir)
        else:
            verify(args.src)
    else:
        run(arguments())


if __name__ == "__main__":
    main()
