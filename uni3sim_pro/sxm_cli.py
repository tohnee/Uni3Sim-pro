"""Exact-SKU operator profiles and matched two-rank serving experiments."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.measure_collectives import save_new
from .calibration import METRICS, ROOT, compare_runs, free_replay, score_errors
from .calibration_cli import add_options
from .metrics import score
from .sxm_model import Bank, CONTRACT, KV_BLOCK, NodeCosts, cases, fit, validate_service
from .sxm_probe import movement, overlap
from .sxm_sku import CATALOG
from .tp2_analysis import cohort
from .tp2_cli import checked_capture, comparison, read


def panel_workload():
    lengths = (4, 16, 128, 512, 2048, 32, 384, 12)
    at_ms = (0, 0, 1, 2, 4, 8, 16, 25)
    out = (24, 12, 16, 12, 8, 24, 12, 20)
    return dict(
        schema=1,
        requests=[
            dict(
                id=f"r{i}",
                at_ns=t * 1_000_000,
                prompt_ids=[64 + (i * 941 + j * 17) % 30000 for j in range(n)],
                output_tokens=o,
            )
            for i, (n, t, o) in enumerate(zip(lengths, at_ms, out, strict=True))
        ],
    )


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def predict(profile, workload, args):
    from .vllm_client import check_plan

    check_plan(workload, args.max_len)
    if not 0 < args.cap <= args.budget or args.blocks * 16 < args.max_len:
        raise ValueError("inconsistent scheduler or KV capacity")
    arch = dict(
        max_seqs=args.cap,
        max_batched_tokens=args.budget,
        max_model_len=args.max_len,
        kv_blocks=args.blocks,
        kv_mode="resident",
        block_size=16,
        tensor_parallel=2,
    )
    requests = []
    shell = dict(
        schema=1,
        endpoint="virtual_engine_zero_delivery",
        window_start_ns=0,
        allocated_gpus=2,
        output_denominator_gpus=2,
        requests=[],
    )
    for r in sorted(workload["requests"], key=lambda row: row["at_ns"]):
        # The resident scheduler needs deterministic output IDs only for its RequestSpec.
        length = r["output_tokens"]
        requests.append(
            dict(id=r["id"], prompt_ids=r["prompt_ids"], output_tokens=length, chunks=[[0, [42] * length]])
        )
        shell["requests"].append(
            dict(
                id=r["id"],
                input_tokens=len(r["prompt_ids"]),
                issue_ns=r["at_ns"],
                scheduled_ns=r["at_ns"],
                status="ok",
            )
        )
    shell["final_query_id"] = max(shell["requests"], key=lambda r: r["issue_ns"])["id"]
    costs = NodeCosts(Bank(profile))
    trace, steps, backend, signature = free_replay(
        dict(profile=arch, requests=requests), shell, costs, args.backend
    )
    for step in steps:
        step["pricing"] = costs.explain(step["reference_shape"])
    from .__main__ import scores

    return dict(
        schema=1,
        target=profile["target"],
        source_kind="simulation",
        cost_profile_source=profile["source_kind"],
        hardware_run_performed=False,
        backend=backend,
        replay_input_sha256=signature,
        trace=trace,
        steps=steps,
        scores=scores(trace),
    )


def storage_profile(profile):
    training = profile["training_cells"]
    values = {tuple(r["case"]): r["gpu_p50_by_rank_ns"] for r in training}
    traffic = []
    for (op, x, b, q), times in values.items():
        paths = movement(op, x)
        if paths:
            traffic.append(
                dict(
                    case=[op, x, b, q],
                    logical_bytes_per_rank=paths,
                    effective_logical_GB_s_by_direction={k: [n / t for t in times] for k, n in paths.items()},
                    working_set_bytes=2 * x if op in ("cache_copy", "stream_copy") else None,
                )
            )
    return dict(
        logical_kv_bytes_per_token_per_rank=KV_BLOCK // 16,
        block_bytes_per_rank=KV_BLOCK,
        physical_counters="uncollected",
        traffic=traffic,
        combined_streams=overlap(values),
    )


def summarize_model(raw, training, costs, backend):
    result = compare_runs(raw, training, backend, costs=costs)
    ml = {k: score(v, "mlperf-server") for k, v in result["traces"].items()}
    keys = (*METRICS, "output_tok_s_per_allocated_gpu")
    return dict(
        branches={b: {k: values[k] for k in keys} for b, values in result["branches"].items()},
        errors=result["errors"],
        mlperf_server_projection_errors=score_errors(ml),
        coverage=result["coverage"],
        free_backend=result["free_backend"],
        first_shape_difference=result["first_shape_difference"],
        deltas=result["delta_components"],
        replay_input_sha256=result["replay_input_sha256"],
        request_diagnostics=result["request_diagnostics"],
        by_step=[
            dict(
                step_id=s["id"],
                observed_rankmax_ns=s["gpu_ns"],
                predicted_rankmax_ns=s["predicted_ns"],
                **costs.explain(tuple(tuple(x) for x in s["reference_shape"])),
            )
            for s in result["observed_steps"]
        ],
    )


def replay(profile, serving, backend):
    caps = {
        arm: {s: checked_capture(serving / (arm + "-" + s)) for s in ("train", "eval")}
        for arm in ("on", "off")
    }
    # Rebuild the dispatch and layout evidence from the same journals as the operator view.
    from .tp2_analysis import compare_pair

    extra = serving / "micro-service.json"
    paired = compare_pair(
        caps, read(serving / "micro.json"), backend, supplemental=read(extra) if extra.exists() else None
    )
    bank = Bank(profile)
    arms = {}
    timing = {}
    for arm, raws in caps.items():
        train, evaluation = raws["train"], raws["eval"]
        for raw in (train, evaluation):
            validate_service(profile, raw)
        if (
            profile["source_kind"] == "cuda"
            and profile["runtime"]["attention"] != evaluation["profile"]["attention"]
        ):
            raise ValueError("operator and service attention backends differ")
        models = {}
        for name, training in (("operators", None), ("service_adjusted", train)):
            models[name] = summarize_model(evaluation, train, NodeCosts(bank, training), backend)
        base = paired["arms"][arm]
        arms[arm] = dict(
            train_run=train["run_id"],
            eval_run=evaluation["run_id"],
            dispatch=base["dispatch"],
            allgather=[r for r in base["collectives"] if r["kind"] == "all_gather"],
            gather_to_root=[r for r in base["collectives"] if r["kind"] == "gather"],
            missing_shapes=base["missing_service_reference_shapes"],
            cost_models=models,
        )
        timing[arm] = {
            k: dict(issue_offset_ns=v[arm]["issue_offset_ns"], output_digest=digest(v[arm]["output_ids"]))
            for k, v in paired["paired_requests"].items()
        }
    raw = caps["off"]["eval"]
    contract = {
        k: raw["profile"][k]
        for k in (
            "model",
            "revision",
            "vllm",
            "dtype",
            "tensor_parallel",
            "kv_mode",
            "attention",
            "max_seqs",
            "max_batched_tokens",
            "max_model_len",
            "kv_blocks",
            "block_size",
            "prefix_caching",
        )
    }
    errors = {}
    for model in ("operators", "service_adjusted"):
        errors[model] = {}
        for branch in ("locked_profile", "free"):
            changes = {}
            for metric in METRICS:
                on, off = (
                    arms[a]["cost_models"][model]["errors"][branch][metric]["percent"] for a in ("on", "off")
                )
                changes[metric] = None if on is None or off is None else on - off
            errors[model][branch] = changes
    stat = serving / "summary.json"
    summary = read(stat) if stat.exists() else {}
    return dict(
        schema=1,
        contract=CONTRACT,
        target=profile["target"],
        source_kind=profile["source_kind"],
        hardware_run_performed=profile["hardware_run_performed"],
        machine=profile["machine"],
        runtime=profile["runtime"],
        cohort_sha256=digest(cohort(raw)),
        service_contract=contract,
        requests=len(raw["requests"]),
        observed_request_pairs=timing,
        arms=arms,
        operator_error_change_on_minus_off_pp=errors,
        control={a: summary.get("arms", {}).get(a, {}).get("observer_overhead") for a in arms},
        operators=dict(
            train_cells=len(profile["training_cells"]),
            holdout_cells=len(profile["holdout_cells"]),
            holdout=profile["holdout"],
            train_id=profile["train_id"],
            holdout_id=profile["holdout_id"],
        ),
        storage=storage_profile(profile),
        reference_messages=paired["reference_messages"],
    )


def cross_board(h20, h100):
    if (h20["target"], h100["target"]) != ("h20-sxm-141gb", "h100-sxm-80gb"):
        raise ValueError("expected distinct H20 141GB and H100 80GB results in target order")
    if any(
        h20[key] != h100[key]
        for key in (
            "schema",
            "contract",
            "service_contract",
            "cohort_sha256",
            "source_kind",
            "hardware_run_performed",
        )
    ):
        raise ValueError("workload, runtime contract or evidence category differs")
    real = h20["source_kind"] == "cuda"
    if real != h20["hardware_run_performed"]:
        raise ValueError("inconsistent evidence category")
    runtime = {
        k: [h20["machine"][k], h100["machine"][k]]
        for k in ("driver", "cuda", "torch", "nccl", "topology", "nccl_env")
        if h20["machine"][k] != h100["machine"][k]
    }
    if h20["runtime"] != h100["runtime"]:
        runtime["operator_runtime"] = [h20["runtime"], h100["runtime"]]
    ratios = {}
    pairs = {}
    for arm in ("on", "off"):
        a, b = [r["arms"][arm]["cost_models"]["operators"]["branches"]["client"] for r in (h20, h100)]
        ratios[arm] = {k: b[k] / a[k] if a[k] else None for k in a}
        req = h20["observed_request_pairs"][arm]
        other = h100["observed_request_pairs"][arm]
        if req.keys() != other.keys():
            raise ValueError("request IDs differ")
        pairs[arm] = {
            k: dict(
                same_output=req[k]["output_digest"] == other[k]["output_digest"],
                issue_h100_minus_h20_ns=other[k]["issue_offset_ns"] - req[k]["issue_offset_ns"],
            )
            for k in req
        }
    return dict(
        schema=1,
        source_kind=h20["source_kind"],
        hardware_run_performed=real,
        cohort_sha256=h20["cohort_sha256"],
        service_contract=h20["service_contract"],
        runtime_differences=runtime,
        paired_requests=pairs,
        observed_h100_over_h20=ratios if real else None,
        targets={
            r["target"]: dict(
                holdout=r["operators"]["holdout"],
                train_cells=r["operators"]["train_cells"],
                holdout_cells=r["operators"]["holdout_cells"],
                arms={
                    arm: {
                        name: {"locked_profile": m["errors"]["locked_profile"], "free": m["errors"]["free"]}
                        for name, m in item["cost_models"].items()
                    }
                    for arm, item in r["arms"].items()
                },
            )
            for r in (h20, h100)
        },
    )


def diagnostic_commands(python, target, out, offload, counters):
    base = [python, "-m", "uni3sim_pro"]
    jobs = []
    if offload:
        jobs.append(
            [
                *base,
                "tp2",
                "capture",
                "--target",
                target,
                "--arm",
                "off",
                "--kv",
                "cpu-offload",
                "--max-len",
                "128",
                "--blocks",
                "10",
                "--cap",
                "1",
                "--budget",
                "64",
                "--workload",
                str(ROOT / "config/qwen-vllm-eviction.json"),
                "--require-copy",
                "H2D",
                "--require-copy",
                "D2H",
                "--out",
                str(out / "eviction"),
            ]
        )
    if counters:
        jobs.append(
            [*base, "sxm", "counters", "--profile", str(out / "profile.json"), "--out", str(out / "counters")]
        )
    return jobs


def run_scenario(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = [sys.executable, "-m", "uni3sim_pro"]
    env = dict(os.environ, NCCL_ALGO="Ring")
    smoke = a.action == "smoke"
    for split in ("train", "holdout"):
        path = out / (split + ".json")
        if smoke:
            from tests.sxm_fixture import measurement

            save_new(path, measurement(a.target, split))
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node",
                    "2",
                    "-m",
                    "uni3sim_pro.sxm_probe",
                    "--target",
                    a.target,
                    "--split",
                    split,
                    "--out",
                    str(path),
                    "--warmup",
                    str(a.warmup),
                    "--repeats",
                    str(a.repeats),
                ],
                env=env,
                cwd=ROOT,
                check=True,
            )
    profile = fit(read(out / "train.json"), read(out / "holdout.json"))
    save_new(out / "profile.json", profile)
    serving = out / "serving"
    if smoke:
        from tests.tp2_fixture import write_fixture

        serving.mkdir()
        write_fixture(serving, a.target)
        comparison(serving, "conformance")
        save_new(out / "sxm-report.json", replay(profile, serving, "conformance"))
    else:
        workload = a.workload
        if workload is None:
            workload = out / "workload.json"
            save_new(workload, panel_workload())
        extra = [
            v
            for k in ("cap", "budget", "max_len", "blocks", "deadline", "warmup", "repeats", "port")
            for v in ("--" + k.replace("_", "-"), str(getattr(a, k)))
        ]
        subprocess.run(
            [
                *base,
                "tp2",
                "live",
                "--target",
                a.target,
                "--out",
                str(serving),
                "--workload",
                str(workload.resolve()),
                *extra,
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                *base,
                "sxm",
                "replay",
                "--profile",
                str(out / "profile.json"),
                "--run",
                str(serving),
                "--out",
                str(out / "sxm-report.json"),
                "--backend",
                "vllm",
            ],
            cwd=ROOT,
            env=dict(env, CUDA_VISIBLE_DEVICES=""),
            check=True,
        )
        jobs = diagnostic_commands(sys.executable, a.target, out, a.with_offload, a.with_counters)
        for cmd in jobs:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        if jobs:
            report = read(out / "sxm-report.json")
            if a.with_offload:
                capture = checked_capture(out / "eviction")
                validate_service(profile, capture)
                from .calibration import kv_summary

                report["storage"]["observed_tp2_offload"] = kv_summary(capture)
            if a.with_counters:
                from .sxm_counters import attach

                attach(report, profile, read(out / "counters/counters.json"))
            save_new(out / "sxm-report-with-diagnostics.json", report)


def configure(commands):
    p = commands.add_parser("sxm", help="calibrate and compare exact H20/H100 SXM boards")
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "live", "smoke", "fit", "replay", "compare", "counters", "predict"):
        c = sub.add_parser(action)
        if action in ("plan", "live", "smoke"):
            c.add_argument("--target", choices=tuple(CATALOG), required=True)
        if action != "plan":
            c.add_argument("--out", type=Path, required=True)
        if action == "live":
            add_options(c)
            c.set_defaults(workload=None, max_len=2304, blocks=640, budget=512, cap=4)
            c.add_argument(
                "--with-offload",
                action="store_true",
                help="run the two-rank eviction workload on this allocation",
            )
            c.add_argument(
                "--with-counters",
                action="store_true",
                help="collect Nsight Compute counters for isolated kernels",
            )
            c.add_argument("--warmup", type=int, default=5)
            c.add_argument("--repeats", type=int, default=20)
        if action == "fit":
            c.add_argument("--train", type=Path, required=True)
            c.add_argument("--holdout", type=Path, required=True)
        if action in ("replay", "counters", "predict"):
            c.add_argument("--profile", type=Path, required=True)
        if action == "predict":
            c.add_argument("--workload", type=Path, required=True)
            c.add_argument("--cap", type=int, default=4)
            c.add_argument("--budget", type=int, default=512)
            c.add_argument("--max-len", type=int, default=2304)
            c.add_argument("--blocks", type=int, default=640)
            c.add_argument("--backend", choices=("conformance", "vllm"), default="conformance")
        if action == "replay":
            c.add_argument("--counters", type=Path)
            c.add_argument("--run", type=Path, required=True)
            c.add_argument("--backend", choices=("conformance", "vllm"), required=True)
        if action == "compare":
            for name in ("h20", "h100"):
                c.add_argument("--" + name, type=Path, required=True)


def execute(a):
    if a.action == "plan":
        print(
            json.dumps(
                dict(
                    sku=CATALOG[a.target],
                    contract=CONTRACT,
                    train_cells=len(cases("train")),
                    holdout_cells=len(cases("holdout")),
                    primitives=dict(Counter(k[0] for k in cases("train"))),
                    service_panel=[
                        dict(
                            id=r["id"],
                            input=len(r["prompt_ids"]),
                            output=r["output_tokens"],
                            at_ns=r["at_ns"],
                        )
                        for r in panel_workload()["requests"]
                    ],
                    hardware_run_performed=False,
                ),
                indent=2,
            )
        )
    elif a.action in ("live", "smoke"):
        if a.action == "live" and (a.require_copy or a.kv != "resident"):
            raise ValueError(
                "paired operator replay uses resident KV; run the eviction experiment separately"
            )
        run_scenario(a)
    elif a.action == "fit":
        save_new(a.out, fit(read(a.train), read(a.holdout)))
    elif a.action == "predict":
        save_new(a.out, predict(read(a.profile), read(a.workload), a))
    elif a.action == "replay":
        profile = read(a.profile)
        result = replay(profile, a.run, a.backend)
        if a.counters:
            from .sxm_counters import attach

            attach(result, profile, read(a.counters))
        save_new(a.out, result)
    elif a.action == "counters":
        from .sxm_counters import collect

        collect(read(a.profile), a.out)
    elif a.action == "compare":
        save_new(a.out, cross_board(read(a.h20), read(a.h100)))
