"""Two synchronous text sessions and a paired resource-timeline report in one allocation."""

import argparse
import json
import os
from pathlib import Path

from scripts.glm_session import session
from scripts.measure_collectives import save_new
from uni3sim_pro import ds41_probe, qwen4_probe
from uni3sim_pro.calibration import METRICS
from uni3sim_pro.metrics import score
from uni3sim_pro.text_replay import digest

ROOT = Path(__file__).resolve().parents[1]
MODES = ("observed", "control")


def read(path):
    return json.loads(path.read_text())


def summarize(folder):
    launch = read(folder / "launch.json")
    replay = read(folder / "observed" / "replay.json")
    scores = {name: replay[name]["scores"] for name in ("fixed", "free")}
    cohorts, outputs, times, runs = {}, {}, {}, {}
    for mode in MODES:
        run = runs[mode] = read(folder / mode / "session.json")
        client = read(folder / mode / "client.json")
        spec = launch[mode]
        workload = client["workload"]
        if (
            not run["completed"]
            or run["scheduler_observed"] != (mode == "observed")
            or not run["session_id"]
            or run["session_id"] != client["session_id"]
            or run["session_id"] != workload["session_id"]
            or client["world_size"] != spec["world_size"]
            or workload["model"] != spec["model"]
            or workload["revision"] != spec["revision"]
            or workload["modality"] != "text"
            or workload["speculative_tokens"] != 0
            or digest(read(folder / mode / "plan.json")) != launch["plan_sha256"]
        ):
            raise ValueError(
                "expected complete client and scheduler contracts for the pinned text workload"
            )
        cohorts[mode] = {}
        outputs[mode] = {}
        times[mode] = {}
        for r in workload["requests"]:
            cohorts[mode][r["id"]] = (
                r["scheduled_at_ns"],
                r["prompt_ids"],
                len(r["output_ids"]),
            )
            outputs[mode][r["id"]] = r["output_ids"]
            times[mode][r["id"]] = r["at_ns"] - r["scheduled_at_ns"]
        scores[mode] = {
            profile: score(client["client_trace"], profile)
            for profile in ("inferencex", "mlperf-server")
        }
    if (
        runs["observed"]["session_id"] == runs["control"]["session_id"]
        or cohorts["observed"] != cohorts["control"]
    ):
        raise ValueError(
            "expected separate sessions with the same target arrivals, prompt IDs and output counts"
        )
    if replay["timing_source"] != "uncalibrated_resource_timeline":
        raise ValueError("replay must use resource timeline")
    relative_errors = {}
    for baseline in MODES:
        rows = {}
        for name, candidate in scores.items():
            if name == baseline:
                continue
            rows[name] = {}
            for profile, ref in scores[baseline].items():
                metrics = candidate[profile]
                if ref.get("available") is False or metrics.get("available") is False:
                    continue
                rows[name][profile] = {
                    k: metrics[k] / ref[k] - 1
                    if ref.get(k) and metrics.get(k) is not None
                    else None
                    for k in METRICS
                }
        relative_errors[baseline] = rows
    return {
        "model": launch["observed"]["model"],
        "revision": launch["observed"]["revision"],
        "target": launch["observed"]["target"],
        "world_size": launch["observed"]["world_size"],
        "timing_source": replay["timing_source"],
        "hardware_run_performed": all(
            run["hardware_run_performed"] for run in runs.values()
        ),
        "plan_sha256": launch["plan_sha256"],
        "issue_minus_scheduled_ns": times,
        "matched_output_ids": outputs["observed"] == outputs["control"],
        "first_shape_difference": replay["first_shape_difference"],
        "scores": scores,
        "signed_relative_errors_by_baseline": relative_errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("qwen4", "ds41"))
    p.add_argument("target", choices=("h20-sxm-141gb", "h100-sxm-80gb"))
    p.add_argument("tp", type=int, choices=(4, 8))
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, default=ROOT / "config" / "ds41-text-plan.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--startup-timeout", type=int, default=3600)
    a = p.parse_args()
    if min(a.budget, a.cap, a.max_len, a.startup_timeout) < 1 or a.budget < a.cap:
        p.error("invalid scheduler limits")
    folder = a.out.resolve()
    plan = read(a.plan)
    if not plan.get("requests"):
        p.error("empty arrival plan")
    a.max_seqs, a.port = a.cap, 0
    a.engram_placement, a.dspark_k = "host", 0
    a.resource_timeline = True
    a.plan = folder / "plan.json"
    launch = {
        "plan_sha256": digest(plan),
        "dry_run": a.dry_run,
        "resource_timeline": True,
    }
    probe = ds41_probe if a.family == "ds41" else qwen4_probe
    key = f"UNI3SIM_{a.family.upper()}_JOURNAL"
    os.environ.pop("UNI3SIM_PHASECAL", None)
    for mode in MODES:
        os.environ.pop(key, None)
        if mode == "observed":
            os.environ[key] = str(folder / mode / "scheduler.jsonl")
        launch[mode] = probe.plan(a)
        if launch[mode]["full_model_status"] == "unsupported":
            p.error("unsupported full-model placement")
    folder.mkdir(parents=True, exist_ok=False)
    save_new(a.plan, plan)
    save_new(folder / "launch.json", launch)
    if a.dry_run:
        return
    for mode in MODES:
        a.out, a.mode = folder / mode, mode
        session(a)
    save_new(folder / "comparison.json", summarize(folder))


if __name__ == "__main__":
    main()
