"""Allocate train/holdout plans for a single-node TP8 text calibration."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from scripts.measure_collectives import save_new
from scripts.unified_session import read
from uni3sim_pro.text_replay import digest
from uni3sim_pro.vllm_client import check_plan

ROOT = Path(__file__).resolve().parents[1]
AR = ("allowed", "disabled")
FAMILIES = ("ds41", "qwen4")
TARGETS = ("h20-sxm-141gb", "h100-sxm-80gb")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=(*FAMILIES, "both"))
    p.add_argument("target", choices=TARGETS)
    p.add_argument("out", type=Path)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true")
    m.add_argument(
        "--cpu", action="store_true", help="use CPU fixture for both services"
    )
    for role, default in (
        ("train", "smoke"),
        ("holdout", "holdout"),
        ("boundary", "boundary"),
    ):
        p.add_argument(
            "--" + role + "-plan",
            type=Path,
            default=ROOT / "config" / f"rank-{default}-plan.json",
        )
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument(
        "--profile-batches",
        default="0,1",
        help="nonempty scheduler ordinals on the separate profiler run",
    )
    args = p.parse_args()
    args.out = args.out.resolve()
    args.families = list(FAMILIES) if args.model == "both" else [args.model]
    args.profiles = list(map(int, args.profile_batches.split(",")))
    if min(args.profiles) < 0 or len(args.profiles) != len(set(args.profiles)):
        p.error("expected distinct nonnegative profile batches")
    if min(args.budget, args.cap, args.max_len) < 1 or args.budget < args.cap:
        p.error("invalid scheduler limits")
    return args


def plans(a):
    from uni3sim_pro import ds41_model, qwen4_model

    vocab = {
        family: model.text_config()["vocab_size"]
        for family, model in zip(FAMILIES, (ds41_model, qwen4_model), strict=True)
    }
    data = {"train": read(a.train_plan), "holdout": read(a.holdout_plan)}
    if "qwen4" in a.families:
        data["boundary"] = read(a.boundary_plan)
    ids = {}
    for role, plan in data.items():
        size = (
            vocab["qwen4"] if role == "boundary" else min(vocab[f] for f in a.families)
        )
        check_plan(plan, a.max_len, vocab_size=size)
        ids[role] = {tuple(req["prompt_ids"]) for req in plan["requests"]}
    if ids["holdout"] & (ids["train"] | ids.get("boundary", set())):
        raise ValueError("holdout shares prompt tokens with training or boundary")
    return data


def jobs(family, profiles):
    def job(name, role):
        return {
            "name": name,
            "role": role,
            "plan": "train" if role == "profile" else role,
            "profile_batches": profiles if role == "profile" else [],
            "control_first": name in ("train-disabled", "holdout-allowed"),
            "warmup": role in ("train", "holdout"),
            "disable_custom": name.endswith("disabled"),
        }

    return [
        *(job(f"train-{v}", "train") for v in AR),
        job("profile", "profile"),
        *([job("boundary", "boundary")] if family == "qwen4" else []),
        *(job(f"holdout-{v}", "holdout") for v in AR[::-1]),
    ]


def prepare(a, mode):
    data = plans(a)
    a.out.mkdir(parents=True, exist_ok=False)
    for k, v in data.items():
        save_new(a.out / (k + ".json"), v)
    spec = {
        "schema": 1,
        "target": a.target,
        "mode": mode,
        "tp": 8,
        "modality": "text",
        "speculative_tokens": 0,
        "plan_sha256": {k: digest(v) for k, v in data.items()},
        "workflows": {f: jobs(f, a.profiles) for f in a.families},
        "budget": a.budget,
        "cap": a.cap,
        "max_len": a.max_len,
    }
    save_new(a.out / "pipeline.json", spec)
    return spec


def run_pair(a, spec, family, job, env):
    name = job["name"]
    dest = a.out / family / name
    plan = a.out / (job["plan"] + ".json")
    target = spec["plan_sha256"][job["plan"]]
    if digest(read(plan)) != target:
        raise ValueError("plan changed")
    flags = [
        "--rank-capture",
        "--plan",
        str(plan),
        "--max-len",
        str(a.max_len),
        "--budget",
        str(a.budget),
        "--cap",
        str(a.cap),
    ]
    for key, flag in (
        (job["warmup"], "--warmup"),
        (job["control_first"], "--control-first"),
        (job["disable_custom"], "--disable-custom-all-reduce"),
        (a.dry_run, "--dry-run"),
    ):
        if key:
            flags.append(flag)
    e = {**env, "SIM_PYTHON": sys.executable}
    e.pop("UNI3SIM_RANK_PROFILE_BATCHES", None)
    if job["profile_batches"]:
        e["UNI3SIM_RANK_PROFILE_BATCHES"] = ",".join(map(str, job["profile_batches"]))
    print(f"{family} {name}", flush=True)
    subprocess.run(
        [
            "bash",
            "scripts/unified-hopper.slurm",
            family,
            a.target,
            "8",
            str(dest),
            *flags,
        ],
        check=True,
        cwd=ROOT,
        env=e,
    )
    if read(dest / "launch.json")["plan_sha256"] != target:
        raise ValueError("captured plan changed")


def capture(a, spec, family, job):
    if a.cpu:
        import tempfile
        from shlex import quote

        from scripts.rank_loopback import portable

        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "cpu"
            launcher.write_text(
                "#!/bin/bash\nset -eu\nshift 2\nexec "
                + quote(sys.executable)
                + f' -m tests.glm_loopback_server --family {family} "$@"\n'
            )
            launcher.chmod(0o755)
            env = {**os.environ, f"{family.upper()}_PYTHON": str(launcher)}
            run_pair(a, spec, family, job, env)
        portable(a.out / family / job["name"])
    else:
        run_pair(a, spec, family, job, os.environ)
    if not a.dry_run:
        analysis = read(a.out / family / job["name"] / "rank-analysis.json")
        if analysis["hardware_run_performed"] is not (not a.cpu):
            raise ValueError("expected GPU data or explicit CPU fixture mode")


def checksum(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train_inputs(folder):
    files = {}
    for arm in AR:
        for p in sorted((folder / f"train-{arm}" / "observed").rglob("*")):
            if p.suffix in (".json", ".jsonl"):
                files[str(p.relative_to(folder))] = checksum(p)
    return files


def seal(folder, artifacts):
    from time import monotonic_ns

    if any((folder / f"holdout-{k}").exists() for k in AR):
        raise ValueError("refusing to freeze after holdout capture started")
    frozen = {}
    for k in AR:
        path = folder / f"fit-{k}.json"
        save_new(path, artifacts[k])
        frozen[k] = checksum(path)
    save_new(
        folder / "freeze.json",
        {
            "artifact_sha256": frozen,
            "training_observed_sha256": train_inputs(folder),
            "sealed_ns": monotonic_ns(),
        },
    )
    return checksum(folder / "freeze.json")


def unseal(folder, token):
    if checksum(folder / "freeze.json") != token:
        raise ValueError("freeze manifest changed")
    m = read(folder / "freeze.json")
    if m["training_observed_sha256"] != train_inputs(folder):
        raise ValueError("training inputs changed")
    artifacts = {}
    for k in AR:
        f = folder / f"fit-{k}.json"
        if m["artifact_sha256"][k] != checksum(f):
            raise ValueError("fit artifact changed")
        artifacts[k] = read(f)
    return artifacts


def check_chronology(sessions, sealed):
    seen = set()
    end = 0
    for row in sessions:
        key = row["session_id"]
        if not key or key in seen:
            raise ValueError("session ID reused or missing")
        seen.add(key)
        begin = row["begin_ns"]
        if not end <= begin < row["end_ns"]:
            raise ValueError("sessions overlap or are reordered")
        end = row["end_ns"]
        if (row["role"] == "holdout" and begin <= sealed) or (
            row["role"] != "holdout" and end >= sealed
        ):
            raise ValueError("measurements on wrong side of freeze")


def check_prompts(plan, workload):
    expected = [
        (r["id"], r["at_ns"], r["prompt_ids"], r["output_tokens"])
        for r in plan["requests"]
    ]
    actual = [
        (r["id"], r["scheduled_at_ns"], r["prompt_ids"], len(r["output_ids"]))
        for r in workload["requests"]
    ]
    if sorted(expected) != sorted(actual):
        raise ValueError("workload differs from frozen input plan")


def check_sessions(folder, spec):
    jobs_total = spec["workflows"][folder.name]
    sessions = []
    gpu = spec["mode"] == "gpu"
    domain = set()
    for job in jobs_total:
        name = job["name"]
        pair = folder / name
        launch = read(pair / "launch.json")
        plan = read(pair / "plan.json")
        order = (
            ["control", "observed"] if job["control_first"] else ["observed", "control"]
        )
        if (
            launch["dry_run"]
            or launch["warmup"] != job["warmup"]
            or launch["session_order"] != order
            or launch["disable_custom_all_reduce"] != job["disable_custom"]
            or digest(plan) != spec["plan_sha256"][job["plan"]]
            or digest(plan) != launch["plan_sha256"]
        ):
            raise ValueError("launch differs from declared experiment")
        for mode in order:
            s = read(pair / mode / "session.json")
            c = read(pair / mode / "client.json")
            if (
                s["hardware_run_performed"] is not gpu
                or s["target"] != spec["target"]
                or s["world_size"] != spec["tp"]
                or s["rank_capture"] != (mode == "observed")
                or s["session_id"] != c["session_id"]
            ):
                raise ValueError("invalid pair source or identity")
            if (not job["profile_batches"] or mode == "control") and list(
                (pair / mode).glob("kernels-*.json")
            ):
                raise ValueError("profiler must be isolated from other sessions")
            check_prompts(plan, c["workload"])
            domain.add(c["clock_domain"])
            begin = c["client_trace"]["window_start_ns"]
            if job["warmup"]:
                w = read(pair / mode / "warmup-client.json")
                if (
                    w["session_id"] != s["session_id"]
                    or w["client_trace"]["window_end_ns"] > begin
                    or set(c["engine_ids"].values()) & set(w["engine_ids"].values())
                ):
                    raise ValueError(
                        "warmup requests not separated from measured requests"
                    )
                check_prompts(plan, w["workload"])
                begin = w["client_trace"]["window_start_ns"]
            sessions.append(
                {
                    "name": name,
                    "mode": mode,
                    "role": job["role"],
                    "session_id": s["session_id"],
                    "begin_ns": begin,
                    "end_ns": c["client_trace"]["window_end_ns"],
                }
            )
    if len(domain) != 1:
        raise ValueError("expected one host clock per workflow")
    check_chronology(sessions, read(folder / "freeze.json")["sealed_ns"])
    return sessions


def acceptance_for(folder):
    from uni3sim_pro.tp8_acceptance import acceptance

    boundary = folder / "boundary" if folder.name == "qwen4" else None
    return acceptance(
        folder / "train-allowed",
        folder / "train-disabled",
        folder / "profile",
        boundary,
    )


def fit_models(folder):
    from uni3sim_pro.tp8_fit import fit

    return {k: fit(folder / f"train-{k}") for k in AR}


def report_for(folder, spec, token, accepted):
    from uni3sim_pro.tp8_fit import evaluate

    artifacts = unseal(folder, token)
    sessions = check_sessions(folder, spec)
    evaluations = {k: evaluate(artifacts[k], folder / f"holdout-{k}") for k in AR}
    unseal(folder, token)
    return {
        "schema": 1,
        "family": folder.name,
        "target": spec["target"],
        "hardware_run_performed": spec["mode"] == "gpu",
        "freeze_sha256": token,
        "sessions": sessions,
        "acceptance": accepted,
        "evaluation": evaluations,
    }


def summary(folder):
    from uni3sim_pro.tp8_summary import render

    data = render(
        read(folder / "report.json"),
        {arm: read(folder / f"fit-{arm}.json") for arm in AR},
    )
    with (folder / "summary.md").open("x") as f:
        f.write(data)


def run(a):
    spec = prepare(a, "dry_run" if a.dry_run else "cpu" if a.cpu else "gpu")
    for family, queue in spec["workflows"].items():
        folder = a.out / family
        for job in queue:
            if job["role"] != "holdout":
                capture(a, spec, family, job)
        if not a.dry_run:
            acc = acceptance_for(folder)
            save_new(folder / "acceptance.json", acc)
            token = seal(folder, fit_models(folder))
        for job in queue:
            if job["role"] == "holdout":
                capture(a, spec, family, job)
        if not a.dry_run:
            report = report_for(folder, spec, token, acc)
            save_new(folder / "report.json", report)
            summary(folder)
            print(folder / "report.json", flush=True)


def main():
    run(arguments())


if __name__ == "__main__":
    main()
