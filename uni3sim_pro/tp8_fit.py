"""Train on one observed TP8 session and score a separate, disjoint pair."""

from collections import defaultdict
from math import ceil
from statistics import median

from .rank_analysis import need
from .text_replay import digest

ALL = tuple(range(8))


def message_key(op):
    return (op["kind"], op["payload_bytes"])


def _group(events):
    by = defaultdict(list)
    for e in events:
        if (
            e.get("kind") in ("all_reduce", "all_gather")
            and tuple(e.get("ranks") or ()) == ALL
        ):
            by[message_key(e)].append(e)
    return by


def message_fit(batches, ranks):
    samples = defaultdict(list)
    rejected = set()
    expected = 0
    for events, rows in zip(batches, ranks, strict=True):
        need(len(rows) == 8, "message fitting requires 8 ranks")
        predictions = _group(e["operation"] for e in events if e["operation"])
        actual = [_group(row["events"]) for row in rows]
        for key, group in predictions.items():
            expected += len(group)
            if any(len(by[key]) != len(group) for by in actual):
                rejected.add(key)
                continue
            for devices in zip(*(by[key] for by in actual), strict=True):
                backends = {m.get("backend") for m in devices}
                d = max(m["end_ns"] - m["start_ns"] for m in devices)
                if (
                    len(backends) != 1
                    or any(b in ("unknown", "", None) for b in backends)
                    or d <= 0
                ):
                    rejected.add(key)
                else:
                    samples[key].append((devices[0]["backend"], d))
    prices = []
    coverage = []
    for key, vs in sorted(samples.items()):
        if key in rejected or len({b for b, _ in vs}) != 1:
            continue
        kind, size = key
        ns = ceil(median(v[1] for v in vs))
        prices.append({"kind": kind, "input_bytes": size, "ns": ns})
        coverage.append(
            {"kind": kind, "input_bytes": size, "backend": vs[0][0], "samples": len(vs)}
        )
    return {"backend": "tp8_sizes", "prices": prices}, {
        "expected_calls": expected,
        "usable_group_samples": sum(x["samples"] for x in coverage),
        "coverage": coverage,
    }


def _compile(events, rates, prices):
    positions = {}
    tasks = []
    all_ids = {e["id"] for e in events}
    for e in events:
        pred = [p for p in [*e["after"], e["resource_predecessor"]] if p in all_ids]
        need(all(p in positions for p in pred), "non-topological training graph")
        dependencies = tuple(positions[x] for x in pred)
        gpu = 0.0
        fixed = e["end_ns"] - e["start_ns"]
        if e["resource"] == "gpu":
            gpu = max(
                e["flops"] / (8000 * rates["compute_tflops"]),
                e["hbm_bytes"] / (8 * rates["hbm_gbytes_s"]),
            )
            fixed = 0
        elif e["operation"] and tuple(e["operation"]["ranks"]) == ALL:
            fixed = prices.get(message_key(e["operation"]), fixed)
        positions[e["id"]] = len(tasks)
        tasks.append((dependencies, gpu, fixed))
    return tasks


def _time(tasks, scale):
    ends = []
    for deps, gpu, fixed in tasks:
        begin = 0
        for j in deps:
            begin = max(begin, ends[j])
        ends.append(begin + ceil(gpu * scale) + fixed)
    return max(ends)


def optimize(graphs, targets, rates, messages):
    from .metrics import integer

    need(len(targets) == len(graphs) >= 2, "need two or more batches")
    for t in targets:
        integer(t, "observed batch time", 1)
    prices = {(p["kind"], p["input_bytes"]): p["ns"] for p in messages["prices"]}
    tasks = [_compile(g, rates, prices) for g in graphs]
    # No separate local slope when the samples all have the same local sensitivity.
    fit_scale = len({_time(ts, 2) - _time(ts, 1) for ts in tasks}) > 1

    def at(scale):
        residuals = [t - _time(ts, scale) for ts, t in zip(tasks, targets, strict=True)]
        launch = max(0, round(median(residuals)))
        norm = sum(abs(launch - x) for x in residuals)
        return norm, abs(1 - scale), scale, launch

    lo, hi = 1 / 64, 64
    best = at(1.0)
    if fit_scale:
        grid = [2.0**k * (1 + i / 4) for k in range(-6, 6) for i in range(4)] + [hi]
        best = min(at(x) for x in grid)
        j = grid.index(best[2])
        radius = (grid[min(j + 1, len(grid) - 1)] - grid[max(j - 1, 0)]) / 2
        for _ in range(6):
            base = best[2]
            best = min(
                best,
                *(
                    at(max(lo, min(hi, base + i * radius / 4)))
                    for i in (-4, -3, -2, -1, 1, 2, 3, 4)
                ),
            )
            radius /= 4
    _, _, scale, launch = best
    new = dict(
        rates,
        compute_tflops=rates["compute_tflops"] / scale,
        hbm_gbytes_s=rates["hbm_gbytes_s"] / scale,
        step_launch_ns=launch,
    )
    return {
        "rates": new,
        "gpu_time_scale": scale,
        "scale_bounds": [lo, hi],
        "on_boundary": scale in (lo, hi),
        "fit_scale": fit_scale,
        "predicted_ns": [_time(ts, scale) + launch for ts in tasks],
    }


METRICS = ("p90_ttft_ns", "p90_tpot_ns", "output_tok_s")
PROFILES = ("inferencex", "mlperf-server")


def seal(data):
    return dict(data, sha256=digest(data))


def validate_split(artifact, identity):
    payload = {k: v for k, v in artifact.items() if k != "sha256"}
    need(digest(payload) == artifact["sha256"], "frozen calibration checksum differs")
    train = artifact["training"]
    need(
        digest(train["contract"]) == digest(identity["contract"]),
        "model, device, provenance, switch or engine configuration differs",
    )
    sids = [
        x[k] for x in (train, identity) for k in ("observed_session", "control_session")
    ]
    need(
        all(sids) and len(set(sids)) == 4,
        "holdout sessions must be disjoint from training",
    )
    need(
        train["plan_digest"] != identity["plan_digest"]
        and train["prompt_digests"]
        and identity["prompt_digests"]
        and not set(train["prompt_digests"]).intersection(identity["prompt_digests"]),
        "training and holdout require disjoint prompts",
    )


def errors(actual, pred):
    out = {}
    for k in METRICS:
        ref = actual.get(k)
        values = {name: row.get(k) for name, row in pred.items()}
        delta = {
            name: (v - ref if ref is not None and v is not None else None)
            for name, v in values.items()
        }
        rel = {
            name: (x / ref if ref and x is not None else None)
            for name, x in delta.items()
        }
        a, b = delta["baseline"], delta["calibrated"]
        out[k] = {
            "actual": ref,
            "predicted": values,
            "signed_error": delta,
            "relative_error": rel,
            "absolute_error_reduction": abs(a) - abs(b)
            if a is not None and b is not None
            else None,
        }
    return out


def read(path):
    import json

    return json.loads(path.read_text())


def _raw(folder):
    import json
    from pathlib import Path

    from . import ds41_cli, ds41_model, qwen4_cli
    from .rank_analysis import analyze_session, options

    folder = Path(folder)
    o = folder / "observed"
    need(
        not any(folder.glob("*/kernels-*.json")),
        "separate profiler sessions from calibration",
    )
    ana = analyze_session(folder)
    need(ana["world_size"] == 8, "expected TP8")
    need(ana["independent_control"]["matched_output_ids"], "unpaired token outputs")
    lag = (ana.get("admission") or {}).get("lag_ns")
    need(lag, "admission observations required")
    trace = read(o / "trace.json")
    control = read(folder / "control" / "client.json")
    rep = read(o / "replay.json")
    launch = read(folder / "launch.json")
    disabled = launch["disable_custom_all_reduce"]
    need(type(disabled) is bool, "invalid custom AR switch")
    argv = launch["observed"].get("serve_argv", [])
    need(
        ("--disable-custom-all-reduce" in argv) == disabled,
        "switch disagrees with launch",
    )
    for data in (trace, control["workload"]):
        need(
            not any(
                k in data
                for k in (
                    "qsa_blocks",
                    "routes",
                    "engram",
                    "rank_observation_provenance",
                    "ledger_provenance",
                    "admission_lags_ns",
                )
            ),
            "expected input without conditional decisions or admitted times",
        )
    need(set(lag) == {r["id"] for r in trace["requests"]}, "admission count mismatch")
    contract = {
        k: ana[k]
        for k in ("target", "model", "revision", "hardware_run_performed", "world_size")
    }
    contract.update(
        options=options(rep),
        disabled=disabled,
        warmup=bool(launch.get("warmup")),
        launch_config_sha256=digest([argv, launch["observed"].get("serve_env")]),
    )
    if ana["hardware_run_performed"]:
        server = read(o / "server.json")
        need(
            ("--disable-custom-all-reduce" in server["serve_argv"]) == disabled,
            "worker switch differs",
        )
        contract["runtime_sha256"] = digest(
            [
                server["vllm_version"],
                {
                    k: server["hardware"][k]
                    for k in ("devices", "cuda", "driver", "torch", "nccl")
                },
            ]
        )
    identity = {
        "contract": contract,
        "observed_session": ana["session_id"],
        "control_session": ana["control_session"],
        "plan_digest": launch["plan_sha256"],
        "prompt_digests": sorted({digest(r["prompt_ids"]) for r in trace["requests"]}),
        "workload_sha256": ana["workload_sha256"],
        "schedule_sha256": ana["schedule_sha256"],
    }
    diag = ana["diagnosis"]["batches"]
    ranks = []
    for i in range(8):
        with (o / f"rank-{i}.jsonl").open() as stream:
            rows = [json.loads(s) for s in stream]
        need(
            not any(r.get("profiler_batches") for r in rows),
            "exclude profiler configurations",
        )
        ranks.append([rows[b["worker_batch_index"]] for b in diag])
    return {
        "identity": identity,
        "rank_records": list(zip(*ranks, strict=True)),
        "cli": ds41_cli if trace["model"] == ds41_model.MODEL else qwen4_cli,
        "analysis": ana,
        "rep": rep,
        "opts": contract["options"],
        "lag": lag,
        "trace": trace,
        "control": control,
    }


def fit(training):
    data = _raw(training)
    batches = data["analysis"]["diagnosis"]["batches"]
    wall = [b["observed_wall_ns"] for b in batches]
    graphs = [s["resource_timeline"]["events"] for s in data["rep"]["fixed"]["steps"]]
    message_model, coverage = message_fit(graphs, data["rank_records"])
    solution = optimize(graphs, wall, data["opts"]["rates"], message_model)
    lag = round(median(data["lag"].values()))
    params = {
        "rates": solution.pop("rates"),
        "message_model": message_model,
        "admission_lag_ns": lag,
    }
    updated = _simulate(data, params, data["trace"], True)
    costs = [s["cost_ns"] for s in updated["fixed"]["steps"]]
    projected = solution.pop("predicted_ns")
    discrepancy = max(abs(a - b) for a, b in zip(costs, projected, strict=True))
    return seal(
        {
            "schema": 1,
            "training": data["identity"],
            "parameters": params,
            "fit": dict(
                **solution,
                scope="effective local GPU-time scale and launch on observed scheduler wall; unprofiled",
                targets_ns=wall,
                baseline_ns=[b["predicted_ns"] for b in batches],
                calibrated_ns=costs,
                lag_samples=len(data["lag"]),
                messages=coverage,
                projection_max_abs_delta_ns=discrepancy,
                target_sha256=digest([wall, data["lag"], message_model]),
                control_metrics_used=False,
                holdout_used=False,
            ),
        }
    )


def _simulate(data, params, trace, fixed, mode="calibrated"):
    from .admission import simulate_admitted

    opts = dict(data["opts"])
    if mode in ("cost_only", "calibrated"):
        opts.update(rates=params["rates"], message_model=params["message_model"])
    if mode in ("lag_only", "calibrated"):
        lag = dict.fromkeys(
            (r["id"] for r in trace["requests"]), params["admission_lag_ns"]
        )
        return simulate_admitted(data["cli"], trace, 8, lag, fixed=fixed, **opts)
    return data["cli"].simulate(trace, 8, fixed=fixed, **opts)


def message_hits(steps, params):
    known = {(p["kind"], p["input_bytes"]) for p in params["message_model"]["prices"]}
    total = hits = 0
    for s in steps:
        for e in s["resource_timeline"]["events"]:
            op = e["operation"]
            if op:
                total += 1
                hits += int(tuple(op["ranks"]) == ALL and message_key(op) in known)
    return {"exact_size_hits": hits, "calls": total}


def _fixed_diagnosis(pred, ref):
    steps = pred["fixed"]["steps"]
    free = pred["free"]["steps"]
    rows = []
    for b, s in zip(ref, steps, strict=True):
        rows.append(
            {
                "index": b["index"],
                "target_ns": b["observed_wall_ns"],
                "predicted_ns": s["cost_ns"],
                "signed_cost_error_ns": s["cost_ns"] - b["observed_wall_ns"],
                "start_drift_ns": s["start_ns"] - b["observed_start_ns"],
                "end_drift_ns": s["end_ns"] - b["observed_end_ns"],
            }
        )
    diff = pred["first_shape_difference"]
    if diff:
        i = diff["index"]
        diff = dict(
            diff,
            observed_start_ns=ref[i]["observed_start_ns"] if i < len(ref) else None,
            free_start_ns=free[i]["start_ns"] if i < len(free) else None,
            prefix_end_drift_ns=free[i - 1]["end_ns"] - ref[i - 1]["observed_end_ns"]
            if i
            else None,
        )
    total = sum(abs(r["signed_cost_error_ns"]) for r in rows)
    return {
        "batches": rows,
        "mae_ns": total / len(rows),
        "wape": total / sum(r["target_ns"] for r in rows),
        "first_free_divergence": diff,
    }


def _profile_errors(actual, predictions):
    return {
        p: errors(actual[p], {k: row[p] for k, row in predictions.items()})
        for p in PROFILES
    }


def evaluate(artifact, holdout):
    data = _raw(holdout)
    validate_split(artifact, data["identity"])
    params = artifact["parameters"]
    target = data["analysis"]["independent_control"]["scores"]["control"]
    controls = {}
    fixed = {}
    obs = {}
    ref = data["analysis"]["diagnosis"]["batches"]
    for mode in ("baseline", "lag_only", "cost_only", "calibrated"):
        pred = _simulate(data, params, data["control"]["workload"], False, mode)
        controls[mode] = pred["free"]["scores"]
        batch = (
            _simulate(data, params, data["trace"], True, mode)
            if mode != "baseline"
            else data["rep"]
        )
        obs[mode] = _fixed_diagnosis(batch, ref)
        fixed[mode] = batch["fixed"]["scores"]
        if mode == "calibrated":
            hits = message_hits(pred["free"]["steps"], params)
    return {
        "schema": 1,
        "artifact_sha256": artifact["sha256"],
        "holdout": data["identity"],
        "hardware_run_performed": data["analysis"]["hardware_run_performed"],
        "observed": obs,
        "control": _profile_errors(target, controls),
        "fixed_vs_paired_control": _profile_errors(target, fixed),
        "control_message_coverage": hits,
        "control_uses_observation_ledger": False,
        "issue_minus_observed_ns": data["analysis"]["independent_control"][
            "issue_minus_observed_ns"
        ],
        "control_input_sha256": digest(data["control"]["workload"]["requests"]),
        "control_scope": "free uses independent unhooked actual issues, provided tokens and frozen parameters; fixed uses observed schedule and issues",
        "holdout_refitted": False,
    }


def main():
    import argparse
    from pathlib import Path

    from scripts.measure_collectives import save_new

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for cmd in ("fit", "evaluate"):
        p = sub.add_parser(cmd)
        p.add_argument("folder", type=Path)
        if cmd == "evaluate":
            p.add_argument("--artifact", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    result = (
        fit(a.folder) if a.action == "fit" else evaluate(read(a.artifact), a.folder)
    )
    save_new(a.out, result)


if __name__ == "__main__":
    main()
