"""Common trace accounting and Uni³Sim schedule driver for synchronous text-only MoE models."""

import json
from copy import deepcopy
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path

from scripts.measure_collectives import save_new

from .calibration import METRICS, first_shape_difference, free_replay
from .metrics import integer, validate


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def request_hashes(requests):
    """Hash the compact UTF-8 JSON prompt and output token arrays independently."""
    return {
        r["id"]: {
            "prompt_sha256": digest(r["prompt_ids"]),
            "output_sha256": digest(r["output_ids"]),
        }
        for r in requests
    }


def check_text_input(data, fixed, model, revision, config):

    if (
        type(data.get("schema")) is not int
        or data["schema"] != 1
        or data.get("model") != model
        or data.get("revision") != revision
        or data.get("modality") != "text"
        or type(data.get("speculative_tokens")) is not int
        or data["speculative_tokens"] != 0
    ):
        raise ValueError(
            f"expected pinned {model} text-only input with speculative_tokens=0"
        )
    kinds = (
        ("external_schedule", "synthetic_fixture")
        if fixed
        else ("external_schedule", "external_workload", "synthetic_fixture")
    )
    if data.get("source_kind") not in kinds:
        raise ValueError("invalid trace source or missing independent fixed schedule")
    if fixed and not data.get("steps"):
        raise ValueError("fixed replay needs an explicit schedule")
    if "routes" in data and not isinstance(data["routes"], dict):
        raise ValueError("routes must map request IDs to observed top-k experts")
    lookup = {}
    cfg = config
    for r in data.get("requests", []):
        key = r["id"]
        if not isinstance(key, str) or not key or key in lookup:
            raise ValueError("invalid or duplicate request ID")
        lookup[key] = r
        issue = integer(r["at_ns"], "arrival time")
        if integer(r.get("scheduled_at_ns", issue), "scheduled arrival") > issue:
            raise ValueError("scheduled arrival exceeds actual issue time")
        for field in ("prompt_ids", "output_ids"):
            ids = r[field]
            if (
                not isinstance(ids, list)
                or not ids
                or any(
                    type(x) is not int or not 0 <= x < cfg["vocab_size"] for x in ids
                )
            ):
                raise ValueError("missing or out-of-range text token IDs")
        if (
            len(r["prompt_ids"]) + len(r["output_ids"]) - 1
            > cfg["max_position_embeddings"]
        ):
            raise ValueError("request exceeds model position limit")
    if not lookup or ("routes" in data and set(data["routes"]) != set(lookup)):
        raise ValueError("missing requests or route ledger request mismatch")
    return lookup


def fixed_schedule(steps, requests, budget, cap):
    positions = dict.fromkeys(requests, 0)
    checked = []
    for step in steps:
        members = []
        keys = set()
        for m in step["members"]:
            key = m["id"]
            if (
                key not in requests
                or key in keys
                or integer(m["before"], "position") != positions[key]
            ):
                raise ValueError(
                    "invalid fixed schedule request, duplicate member or discontinuous position"
                )
            keys.add(key)
            n = integer(m["scheduled"], "scheduled tokens", 1)
            r = requests[key]
            prompt = len(r["prompt_ids"])
            before = positions[key]
            phase = "prefill" if before < prompt else "decode"
            after = before + n
            new = int(after >= prompt)
            if (
                phase == "prefill"
                and after > prompt
                or phase == "decode"
                and n != 1
                or after > prompt + len(r["output_ids"]) - 1
                or m.get("phase", phase) != phase
                or (
                    "generated" in m
                    and integer(m["generated"], "generated count") != new
                )
            ):
                raise ValueError(
                    "invalid fixed schedule phase, boundary or output count"
                )
            members.append(
                {
                    "id": key,
                    "before": before,
                    "scheduled": n,
                    "phase": phase,
                    "generated": new,
                }
            )
            positions[key] = after
        if (
            not members
            or len(members) > cap
            or sum(m["scheduled"] for m in members) > budget
        ):
            raise ValueError("empty fixed batch or scheduler limits exceeded")
        checked.append(members)
    if any(
        positions[k] != len(r["prompt_ids"]) + len(r["output_ids"]) - 1
        for k, r in requests.items()
    ):
        raise ValueError("incomplete fixed schedule")
    return checked


def work_duration(work, world, rates):
    traffic = work["bytes_by_op"]
    local = sum(
        x for k, x in traffic.items() if k not in {"tp_collective", "engram_host"}
    )
    compute = sum(work["flops_by_op"].values()) / (
        world * rates["compute_tflops"] * 1000
    )
    hbm = local / (world * rates["hbm_gbytes_s"])
    link = traffic["tp_collective"] / (world * rates["link_gbytes_s"])
    components = {"compute_ns": compute, "hbm_ns": hbm, "collective_ns": link}
    cost = rates["step_launch_ns"] + max(compute, hbm) + link
    if "engram_host" in traffic:
        # This is one shared host-bandwidth budget for the whole node.
        host_ns = traffic["engram_host"] / rates["host_gbytes_s"]
        components["host_ns"] = host_ns
        cost += host_ns
    ns = max(1, ceil(cost))
    return ns, components


class BatchCosts:
    def __init__(
        self,
        requests,
        world,
        rates,
        state_limit_bytes,
        work_for,
        state_for,
        *,
        graph_for=None,
    ):
        from .state_timeline import StateTimeline

        self.graph_for = graph_for
        self.calendar = StateTimeline(world, rates) if graph_for else None
        self.world = world
        self.requests = requests
        self.rates = rates
        self.limit = state_limit_bytes
        self.work_for = work_for
        self.state_for = state_for
        self.resident = {}
        self.peak = 0
        self.rows = []

    def price(self, members):
        work = self.work_for(members)
        live = self.resident.copy()
        for m in members:
            live[m["id"]] = m["before"] + m["scheduled"]
        state = self.state_for(list(live.values()), self.world)
        if self.limit is not None and state["total"] > self.limit:
            raise ValueError(
                "step exceeds logical per-rank state budget; reduce concurrency or context"
            )
        released = []
        for m in members:
            r = self.requests[m["id"]]
            if live[m["id"]] == len(r["prompt_ids"]) + len(r["output_ids"]) - 1:
                released.append(m["id"])
                del live[m["id"]]
        if self.graph_for:
            graph = self.calendar.new_step()
            self.graph_for(graph, members, work)
            traffic = work["bytes_by_op"]
            host = sum(n for k, n in traffic.items() if k.endswith("_host"))
            network = traffic["tp_collective"]
            expected = {
                "flops": sum(work["flops_by_op"].values()),
                "hbm_bytes": sum(traffic.values()) - host - network,
                "host_bytes": host,
                "logical_tx_bytes": network,
            }
            report = graph.finish(release=released, expected=expected)
            ns, components = report["duration_ns"], {"resource_timeline": report}
        else:
            ns, components = work_duration(work, self.world, self.rates)
        self.peak = max(self.peak, state["total"])
        self.resident = live
        self.rows.append(
            {"work": work, "live_state_bytes_per_rank": state, **components}
        )
        return ns


def fixed_timeline(schedule, shell, pricer):
    trace = deepcopy(shell)
    rows = {r["id"]: r for r in trace["requests"]}
    steps = []
    current = 0
    for index, members in enumerate(schedule):
        start = max(
            current,
            *(
                rows[m["id"]].get("admitted_ns", rows[m["id"]]["issue_ns"])
                for m in members
            ),
        )
        cost = pricer.price(members)
        current = start + cost
        step_id = f"fixed:{index}"
        steps.append(
            {
                "id": step_id,
                "members": members,
                "start_ns": start,
                "end_ns": current,
                "cost_ns": cost,
            }
        )
        for m in members:
            r = rows[m["id"]]
            if m["generated"]:
                r["chunks"].append([current, 1])
            r["complete_ns"] = current
            r["steps"].append(
                {
                    "step_id": step_id,
                    "phase": m["phase"],
                    "before_tokens": m["before"],
                    "scheduled_input_tokens": m["scheduled"]
                    if m["phase"] == "prefill"
                    else 0,
                    "generated_tokens": m["generated"],
                    "start_ns": start,
                    "end_ns": current,
                }
            )
    trace["window_end_ns"] = current
    return trace, steps


def branch(trace, steps, pricer):
    from .__main__ import scores
    from .state_timeline import summarize

    for step, costs in zip(steps, pricer.rows, strict=True):
        step.update(costs)
        if "resource_timeline" in costs:
            costs["resource_timeline"]["origin_ns"] = step["start_ns"]
    return {
        "trace": trace,
        "steps": steps,
        "scores": scores(trace),
        "peak_state_bytes_per_rank": pricer.peak,
        **({"resource_summary": summarize(steps)} if pricer.graph_for else {}),
    }


def compare_client(client, data, world, branches):
    from .__main__ import scores

    workload = client["workload"]
    if client.get("session_id") != data.get("session_id"):
        raise ValueError("client and replay acquisition session IDs differ")
    if client["world_size"] != world or any(
        workload[k] != data[k]
        for k in ("model", "revision", "speculative_tokens", "modality", "requests")
    ):
        raise ValueError("client cohort, revision, token IDs or world size differs")
    trace = client["client_trace"]
    validate(trace)
    if (
        trace["endpoint"] != "client"
        or trace["allocated_gpus"] != world
        or trace["output_denominator_gpus"] != world
    ):
        raise ValueError("invalid client endpoint or GPU denominator")
    rows = {row["id"]: row for row in trace["requests"]}
    if rows.keys() != {r["id"] for r in data["requests"]}:
        raise ValueError("client request IDs differ")
    for r in data["requests"]:
        row = rows[r["id"]]
        if (
            row["status"] != "ok"
            or row["input_tokens"] != len(r["prompt_ids"])
            or sum(n for _, n in row["chunks"]) != len(r["output_ids"])
            or row["issue_ns"] - trace["window_start_ns"] != r["at_ns"]
            or row["scheduled_ns"] - trace["window_start_ns"]
            != r.get("scheduled_at_ns", r["at_ns"])
        ):
            raise ValueError(
                "inconsistent client time origin, token count or completion"
            )
    actual = scores(trace)
    errors = {}
    for profile, observed in actual.items():
        if observed.get("available") is False:
            continue
        errors[profile] = {}
        for name, branch_report in branches.items():
            predicted = branch_report["scores"][profile]
            if predicted.get("available") is False:
                continue
            result = {}
            for metric in (*METRICS, "output_tok_s_per_allocated_gpu"):
                a, b = predicted[metric], observed[metric]
                diff = a - b if a is not None and b is not None else None
                result[metric] = {
                    "signed": diff,
                    "percent": 100 * diff / b if b and diff is not None else None,
                }
            errors[profile][name] = result
    return {
        "endpoint": "client",
        "predicted_endpoint": "virtual_engine_zero_delivery",
        "trace_sha256": digest(trace),
        "scores": actual,
        "errors": errors,
    }


def simulate_text(
    data,
    world,
    *,
    check_input,
    make_costs,
    default_rates,
    duration_formula,
    fixed=True,
    budget=16,
    cap=4,
    rates=None,
    state_limit_bytes=None,
    client=None,
    message_model=None,
    admission_lags_ns=None,
):
    from .state_timeline import message_backend

    if world not in (4, 8) or type(world) is not int:
        raise ValueError("text replay expects TP4 or TP8")
    if (
        fixed
        and "world_size" in data
        and (type(data["world_size"]) is not int or data["world_size"] != world)
    ):
        raise ValueError("fixed schedule world size must match the recorded run")
    integer(cap, "sequence cap", 1)
    integer(budget, "step token budget", 1)
    if state_limit_bytes is not None:
        integer(state_limit_bytes, "per-rank logical state limit", 1)
    rates = default_rates if rates is None else rates
    if set(rates) != set(default_rates) or any(
        type(v) not in (int, float)
        or not isfinite(v)
        or (v < 0 if k == "step_launch_ns" else v <= 0)
        for k, v in rates.items()
    ):
        raise ValueError(
            "expected finite positive compute/HBM/link rates and nonnegative launch time"
        )
    req = check_input(data, fixed)
    schedule = fixed_schedule(data["steps"], req, budget, cap) if fixed else None
    if admission_lags_ns is not None:
        if (
            not isinstance(admission_lags_ns, dict)
            or req.keys() != admission_lags_ns.keys()
        ):
            raise ValueError("admission lags must cover exactly the workload")
        for delay in admission_lags_ns.values():
            integer(delay, "admission lag")

    def eligible(r):
        return r["at_ns"] + (
            admission_lags_ns[r["id"]] if admission_lags_ns is not None else 0
        )

    order = sorted(req.values(), key=eligible)
    shell = {
        "schema": 1,
        "endpoint": "virtual_engine_zero_delivery",
        "allocated_gpus": world,
        "output_denominator_gpus": world,
        "window_start_ns": 0,
        "final_query_id": max(req.values(), key=lambda r: r["at_ns"])["id"],
        "requests": [
            {
                "id": r["id"],
                "input_tokens": len(r["prompt_ids"]),
                "issue_ns": r["at_ns"],
                **(
                    {"admitted_ns": eligible(r)}
                    if admission_lags_ns is not None
                    else {}
                ),
                "scheduled_ns": r.get("scheduled_at_ns", r["at_ns"]),
                "chunks": [],
                "steps": [],
                "status": "ok",
            }
            for r in order
        ],
    }
    message_info, price = message_backend(message_model)

    def fresh_costs():
        costs = make_costs(data, req, world, rates, state_limit_bytes)
        if costs.calendar:
            costs.calendar.message_price = price
        elif price:
            raise ValueError("a message model requires --resource-timeline")
        return costs

    fixed_report = None
    if fixed:
        costs = fresh_costs()
        locked_trace, locked_steps = fixed_timeline(schedule, shell, costs)
        fixed_report = branch(locked_trace, locked_steps, costs)
    costs = fresh_costs()
    profile = {
        "max_batched_tokens": budget,
        "max_seqs": cap,
        "kv_blocks": 1,
        "block_size": 16,
        "tensor_parallel": world,
        "kv_bytes_per_token_per_rank": 0,
    }
    raw = {
        "profile": profile,
        "requests": [
            {
                "id": r["id"],
                "prompt_ids": r["prompt_ids"],
                "chunks": [[0, r["output_ids"]]],
                "output_tokens": len(r["output_ids"]),
            }
            for r in order
        ],
    }
    free_trace, free_steps, backend, stream_sha = free_replay(
        raw, shell, None, "conformance", price_members=costs.price
    )
    free = branch(free_trace, free_steps, costs)
    diff = deltas = None
    if fixed:
        diff = first_shape_difference(fixed_report["steps"], free_steps)
        fs = free["scores"]["inferencex"]
        ls = fixed_report["scores"]["inferencex"]
        deltas = {
            k: fs[k] - ls[k] if fs[k] is not None and ls[k] is not None else None
            for k in (*METRICS, "output_tok_s_per_allocated_gpu")
        }
    return {
        "schema": 1,
        "model": data["model"],
        "revision": data["revision"],
        **({"session_id": data["session_id"]} if "session_id" in data else {}),
        "modality": "text",
        "speculative_tokens": 0,
        "world_size": world,
        "tensor_parallel": world,
        "expert_parallel": 1,
        "source_kind": data["source_kind"],
        "timing_source": (
            "uncalibrated_resource_timeline"
            if costs.graph_for
            else "uncalibrated_analytical_scenario"
        ),
        "hardware_run_performed": False,
        "assumptions": {
            "per_rank_rates": rates,
            **({"messages": message_info} if costs.graph_for else {}),
            "step_duration": (
                "launch + makespan on TP-group GPU, shared host and fabric"
                if costs.graph_for
                else duration_formula
            ),
            "state_budget": "resident logical bytes per rank, checked before release",
            "state_limit_bytes": state_limit_bytes,
            "max_batched_tokens": budget,
            "max_seqs": cap,
        },
        "workload_sha256": digest(data["requests"]),
        **(
            {"admission_lags_sha256": digest(admission_lags_ns)}
            if admission_lags_ns is not None
            else {}
        ),
        "native_stream_sha256": stream_sha,
        "schedule_sha256": digest(data["steps"]) if fixed else None,
        "routes_sha256": digest(data["routes"]) if "routes" in data else None,
        "routing_source": "provided_expert_ids"
        if "routes" in data
        else "synthetic_deterministic",
        "free_backend": backend,
        "first_shape_difference": diff,
        "fixed": fixed_report,
        "free": free,
        "free_minus_fixed": deltas,
        "client_comparison": compare_client(
            client,
            data,
            world,
            {"fixed": fixed_report, "free": free} if fixed else {"free": free},
        )
        if client is not None
        else None,
    }


def configure_text(commands, command, title):
    root = commands.add_parser(command, help=title)
    sub = root.add_subparsers(dest="action", required=True)
    actions = []
    for name in ("smoke", "replay", "predict"):
        p = sub.add_parser(name)
        actions.append(p)
        if command in ("ds41", "qwen4"):
            p.add_argument(
                "--message-model",
                type=Path,
                help="per-message backend and design JSON for the resource timeline",
            )
        p.add_argument("--world-size", type=int, choices=(4, 8), default=4)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument(
            "--budget", type=int, default=16, help="scheduled tokens per step"
        )
        p.add_argument("--cap", type=int, default=4, help="scheduled requests per step")
        p.add_argument(
            "--rates", type=Path, help="uncalibrated per-rank scenario rate JSON"
        )
        p.add_argument(
            "--state-limit-bytes",
            type=int,
            help="fail above the per-rank logical state budget",
        )
        if name != "smoke":
            p.add_argument(
                "--client",
                type=Path,
                help="same-cohort captured client report for signed metric errors",
            )
        if name == "smoke":
            p.add_argument("--trace-out", type=Path)
        else:
            p.add_argument(
                "--trace" if name == "replay" else "--workload",
                dest="input",
                type=Path,
                required=True,
            )

    return actions


def execute_text(a, smoke_input, simulate, **options):
    data = smoke_input() if a.action == "smoke" else json.loads(a.input.read_text())
    result = simulate(
        data,
        a.world_size,
        fixed=a.action != "predict",
        **options,
        budget=a.budget,
        cap=a.cap,
        rates=json.loads(a.rates.read_text()) if a.rates else None,
        message_model=json.loads(a.message_model.read_text())
        if getattr(a, "message_model", None)
        else None,
        state_limit_bytes=a.state_limit_bytes,
        client=json.loads(a.client.read_text()) if getattr(a, "client", None) else None,
    )
    if a.action == "smoke" and a.trace_out:
        if a.trace_out.resolve() == a.out.resolve() or a.out.exists():
            raise ValueError(
                "choose separate new paths for report and exported schedule"
            )
        save_new(a.trace_out, data)
    save_new(a.out, result)
