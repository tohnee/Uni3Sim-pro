"""Held-out TP2 service calibration against independent per-rank NCCL samples."""

import json
from collections import Counter, defaultdict
from copy import copy
from math import isfinite
from statistics import median

from scripts.measure_collectives import distribution, plan, supplemental_plan

from .calibration import METRICS, ROOT, StepCosts, compare_runs, score_errors
from .metrics import score


def micro_index(raw, micro, expected=None):
    p = raw["profile"]
    real = raw["kind"] == "vllm_cuda"
    reference = expected if expected is not None else plan(ROOT / "evidence/interconnect/qwen-packet")
    fields = ("source_artifact_sha256", "backend", "world_size")
    fields += (
        ("training_run_ids",) if expected is not None else ("source_commit", "dtype", "reference_hardware")
    )
    if (
        micro.get("hardware_run_performed") is not real
        or (not real and micro.get("source_kind") != "synthetic_fixture")
        or (real and micro.get("source_kind", "vllm_cuda") == "synthetic_fixture")
        or any(micro.get(k) != reference[k] for k in fields)
    ):
        raise ValueError("microbenchmark evidence kind, geometry source, world size or dtype mismatch")
    if (
        micro["hardware"] != p["devices"]
        or not p["topology"]
        or micro["topology"] != p["topology"]
        or micro["nccl_env"] != p["nccl_env"]
        or any(micro["versions"][k] != p[k] for k in ("torch", "cuda", "nccl"))
        or (real and (micro.get("host_boot_id") != raw["clock_id"] or micro.get("driver") != p["driver"]))
    ):
        raise ValueError("microbenchmark and service must share GPU identities, runtime and topology")
    index = {}
    for shape in micro["shapes"]:
        ref = next((s for s in reference["shapes"] if s["shape_id"] == shape["shape_id"]), None)
        if not ref or any(shape.get(k) != v for k, v in ref.items()):
            raise ValueError("unrecognized shape, bytes or reference prediction")
        samples = shape["samples_by_rank_ns"]
        if (
            len(samples) != 2
            or micro["repeats"] < 1
            or any(len(s) != micro["repeats"] for s in samples)
            or any(not isfinite(n) or n <= 0 for s in samples for n in s)
            or shape["samples_rank_max_ns"] != [max(x) for x in zip(*samples, strict=True)]
        ):
            raise ValueError("invalid paired microbenchmark replicates or rank maximum")
        key = shape["kind"], shape["input_bytes"], shape.get("dtype", micro.get("dtype"))
        if key in index:
            raise ValueError("duplicate microbenchmark shape")
        index[key] = dict(
            per_rank=[median(s) for s in samples],
            rank_max=median(shape["samples_rank_max_ns"]),
            packet=ref["predicted_ns"],
            repeats=micro["repeats"],
        )
    if len(index) != len(reference["shapes"]):
        raise ValueError("missing contracted microbenchmark shape")
    return index


def key_for(op):
    return op["kind"], op["input_bytes"], op["dtype"]


def train_prices(raw, micro):
    # Each inner time is removed once on its own stream. Recompute the slowest rank after substitution.
    steps = []
    counts = Counter()
    rank_prices = []
    for step in raw["steps"]:
        prices = []
        for rank, worker in enumerate(step["rank_steps"]):
            predicted = worker["gpu_ns"]
            for index, op in enumerate(worker["ops"]):
                shape = micro.get(key_for(op))
                contiguous = all(r["ops"][index]["input_contiguous"] for r in step["rank_steps"])
                use = shape is not None and contiguous and op["path"] in ("torch_nccl", "pynccl")
                if rank == 0:
                    counts[("micro:" if use else "service_only:") + op["path"]] += 1
                if use:
                    predicted += shape["per_rank"][rank] - (op["core_end_ns"] - op["core_begin_ns"])
            prices.append(round(predicted))
        if min(prices) <= 0:
            raise ValueError("nonpositive fitted step after collective substitution")
        steps.append(dict(step, gpu_ns=max(prices)))
        rank_prices.append(dict(id=step["id"], per_rank_ns=prices, measured_rankmax_ns=step["gpu_ns"]))
    return StepCosts(dict(raw, steps=steps)), dict(counts=dict(counts), steps=rank_prices)


def op_summary(raw, micro):
    samples = defaultdict(list)
    for step in raw["steps"]:
        for pair in zip(*(r["ops"] for r in step["rank_steps"]), strict=True):
            a = pair[0]
            result = pair[a.get("dst", 0)]["output_shape"]
            k = (
                *key_for(a),
                a["path"],
                tuple(a["input_shape"]),
                tuple(result),
                a["dim"],
                tuple(o["input_contiguous"] for o in pair),
            )
            outer = [o["end_ns"] - o["begin_ns"] for o in pair]
            inner = [
                None if o["core_end_ns"] is None else o["core_end_ns"] - o["core_begin_ns"] for o in pair
            ]
            slow = max(range(2), key=outer.__getitem__)
            samples[k].append(
                (max(outer), inner, None if inner[slow] is None else outer[slow] - inner[slow])
            )
    rows = []
    for (kind, size, dtype, path, shape, output, dim, layouts), obs in sorted(samples.items()):
        ref = micro.get((kind, size, dtype))
        inners = [r[1] for r in obs if None not in r[1]]
        inner = median(max(x) for x in inners) if inners else None
        comparable = (
            ref is not None and all(layouts) and path in ("torch_nccl", "pynccl") and inner is not None
        )
        residual = [r[2] for r in obs if r[2] is not None]
        rows.append(
            dict(
                kind=kind,
                input_bytes=size,
                output_bytes=(size if kind == "all_reduce" else 2 * size),
                output_scope="root" if kind == "gather" else "each_rank",
                dtype=dtype,
                path=path,
                input_shape=shape,
                output_shape=list(output),
                dim=dim,
                input_contiguous=all(layouts),
                contiguous_by_rank=list(layouts),
                calls=len(obs),
                wrapper_rankmax_p50_ns=median(r[0] for r in obs),
                inner_rankmax_p50_ns=inner,
                inner_per_rank_p50_ns=[median(s) for s in zip(*inners)] if inners else None,
                outer_minus_inner_same_rank_p50_ns=median(residual) if residual else None,
                micro_rankmax_p50_ns=ref["rank_max"] if ref else None,
                packet_h200_ns=ref["packet"] if ref else None,
                service_inner_minus_micro_pct=100 * (inner / ref["rank_max"] - 1) if comparable else None,
                target_packet_minus_micro_pct=100 * (ref["packet"] / ref["rank_max"] - 1)
                if ref
                and ref["packet"] is not None
                and raw["profile"]["target"] == "h200"
                and raw["kind"] == "vllm_cuda"
                else None,
            )
        )
    return rows


def cohort(raw):
    prefix = "cmpl-" + raw["run_id"] + "-"
    result = {}
    for r in raw["requests"]:
        if not r["id"].startswith(prefix) or not r["id"].endswith("-0"):
            raise ValueError("request ID does not identify the capture")
        logical = r["id"][len(prefix) : -2]
        result[logical] = (r["prompt_ids"], r["output_tokens"], r["scheduled_ns"] - raw["window_start_ns"])
    return result


def reference_messages(micro, raw):
    graph = json.loads((ROOT / "evidence/interconnect/qwen-surrogate/interconnect.json").read_text())
    surrogate = {s["shape_id"]: s["ns"] for s in graph["shapes"]}
    rows = []
    for s in micro["shapes"]:
        packet = s["predicted_ns"]
        dist = distribution(s["samples_rank_max_ns"])
        proxy = surrogate[s["shape_id"]]
        rows.append(
            dict(
                kind=s["kind"],
                per_rank_input_bytes=s["input_bytes"],
                per_rank_output_bytes=s["output_bf16_elements"] * 2,
                packet_h200_ns=packet,
                surrogate_h200_ns=proxy,
                surrogate_minus_packet_ns=proxy - packet,
                micro_rankmax=dist,
                target_packet_minus_micro_pct=100 * (packet / dist["p50_ns"] - 1)
                if raw["kind"] == "vllm_cuda" and raw["profile"]["target"] == "h200"
                else None,
            )
        )
    return rows


def compare_pair(captures, micro, backend, *, supplemental=None):
    runs = [captures[arm][role] for arm in ("on", "off") for role in ("train", "eval")]
    if len({r["run_id"] for r in runs}) != 4:
        raise ValueError("four independent capture IDs are required")
    ref = runs[0]
    request_plan = cohort(ref)
    base = {k: v for k, v in ref["profile"].items() if k != "custom_all_reduce"}
    arms = {}
    for arm in ("on", "off"):
        train, evaluation = (captures[arm][role] for role in ("train", "eval"))
        for raw in (train, evaluation):
            p = copy(raw["profile"])
            if (
                p.pop("custom_all_reduce") != arm
                or p != base
                or raw["kind"] != ref["kind"]
                or raw["clock_id"] != ref["clock_id"]
                or cohort(raw) != request_plan
            ):
                raise ValueError("paired runs differ in workload, machine, runtime or arm")
        lookup = micro_index(train, micro)
        reference_keys = tuple(lookup)
        if supplemental is not None:
            expected = supplemental_plan(micro, [captures[a]["train"] for a in ("on", "off")])
            lookup.update(micro_index(train, supplemental, expected))
        costs, repriced = train_prices(train, lookup)
        replay = compare_runs(evaluation, train, backend, costs=costs)
        metric_views = {
            "mlperf-server": {k: score(t, "mlperf-server") for k, t in replay["traces"].items()}
        }
        collectives = op_summary(evaluation, lookup)
        arms[arm] = dict(
            replay=replay,
            training_repriced=repriced,
            collectives=collectives,
            metric_views=metric_views,
            metric_errors={"mlperf-server": score_errors(metric_views["mlperf-server"])},
            metric_endpoints={
                "mlperf-server": "SSE and virtual engine projection",
                "inferencex": "choices and virtual release",
            },
            policy_delta=replay["delta_components"]["free_batch_policy"],
            dispatch=dict(
                actual_custom_calls=sum(row["calls"] for row in collectives if row["path"] == "custom"),
                unresolved_calls=sum(row["calls"] for row in collectives if row["path"] == "unresolved"),
            ),
            missing_service_reference_shapes=[
                list(k)
                for k in reference_keys
                if not any((op["kind"], op["input_bytes"], op["dtype"]) == k for op in collectives)
            ],
        )
    differences = {
        branch: {
            m: arms["on"]["replay"]["branches"][branch][m] - arms["off"]["replay"]["branches"][branch][m]
            for m in METRICS
        }
        for branch in arms["on"]["replay"]["branches"]
    }
    paired = {}
    for raw in (captures["on"]["eval"], captures["off"]["eval"]):
        arm = raw["profile"]["custom_all_reduce"]
        for r in raw["requests"]:
            key = r["id"][len("cmpl-" + raw["run_id"] + "-") : -2]
            paired.setdefault(key, {})[arm] = dict(
                request_id=r["id"],
                issue_offset_ns=r["issue_ns"] - raw["window_start_ns"],
                output_ids=[v for _, ids in r["chunks"] for v in ids],
            )
    for values in paired.values():
        values["same_output_ids"] = values["on"]["output_ids"] == values["off"]["output_ids"]
    change = {}
    for branch in arms["on"]["replay"]["errors"]:
        change[branch] = {}
        for metric in METRICS:
            on, off = (arms[arm]["replay"]["errors"][branch][metric]["percent"] for arm in ("on", "off"))
            change[branch][metric] = None if on is None or off is None else on - off
    return dict(
        schema=1,
        target=base["target"],
        hardware_run_performed=ref["kind"] == "vllm_cuda",
        source_kind=ref["kind"],
        arms=arms,
        on_minus_off=differences,
        paired_requests=paired,
        error_change_on_minus_off_pp=change,
        reference_messages=reference_messages(micro, ref),
    )
