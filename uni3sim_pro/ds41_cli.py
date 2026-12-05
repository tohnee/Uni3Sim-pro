"""Text-only DeepSeek-V4.1-Flash-1017 trace replay, tensor parallel and DSpark disabled."""

from functools import partial

from . import text_replay
from .metrics import integer

RATES = {
    "compute_tflops": 100.0,
    "hbm_gbytes_s": 1000.0,
    "link_gbytes_s": 100.0,
    "host_gbytes_s": 32.0,  # aggregate bandwidth from pinned host memory, GB/s
    "step_launch_ns": 1000,
}


def smoke_input():
    from .ds41_model import MODEL, REVISION

    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "source_kind": "synthetic_fixture",
        "modality": "text",
        "speculative_tokens": 0,
        "requests": [
            {
                "id": "long",
                "at_ns": 0,
                "prompt_ids": [61, 62, 63, 64, 61, 62, 63, 64, 65],
                "output_ids": [74, 75, 76],
            },
            {
                "id": "short",
                "at_ns": 0,
                "prompt_ids": [61, 62, 63],
                "output_ids": [81, 82],
            },
            {
                "id": "later",
                "at_ns": 100_000,
                "prompt_ids": [61, 62, 63, 64, 65],
                "output_ids": [73, 92, 93],
            },
        ],
        "steps": [
            {
                "members": [
                    {"id": key, "before": p, "scheduled": n} for key, p, n in group
                ]
            }
            for group in (
                [("long", 0, 4)],
                [("long", 4, 5), ("short", 0, 3)],
                [("long", 9, 1), ("later", 0, 2)],
                [("long", 10, 1), ("short", 3, 1), ("later", 2, 3)],
                [("later", 5, 1)],
                [("later", 6, 1)],
            )
        ],
    }


def check_input(data, fixed):
    from .ds41_model import MODEL, REVISION, text_config

    requests = text_replay.check_text_input(data, fixed, MODEL, REVISION, text_config())
    if "engram" in data and (
        not isinstance(data["engram"], dict) or set(data["engram"]) != set(requests)
    ):
        raise ValueError("Engram row ledger request IDs differ from workload")
    if (
        fixed
        and data["source_kind"] == "external_schedule"
        and "world_size" not in data
    ):
        raise ValueError("external fixed schedule requires its measured TP world size")
    if provenance := data.get("ledger_provenance"):
        if not isinstance(provenance, dict):
            raise ValueError("invalid observation provenance")
        expected = {
            "workload_sha256": text_replay.digest(data["requests"]),
            "schedule_sha256": text_replay.digest(data.get("steps")),
            "world_size": data.get("world_size"),
            "model": MODEL,
            "revision": REVISION,
        }
        for target, meta in provenance.items():
            if (
                target not in ("routes", "engram")
                or not isinstance(meta, dict)
                or target not in data
                or meta.get("ledger_sha256") != text_replay.digest(data[target])
                or any(meta.get(k) != v for k, v in expected.items())
            ):
                raise ValueError(
                    "imported observation provenance differs from replay input"
                )
    return requests


def phase_accounting(steps):
    tokens = {"prefill": 0, "decode": 0}
    busy = {"prefill": 0, "decode": 0, "mixed": 0}
    host_bytes = 0
    for step in steps:
        phases = set()
        for member in step["members"]:
            phase = member["phase"]
            phases.add(phase)
            tokens[phase] += member["scheduled"]
        group = next(iter(phases)) if len(phases) == 1 else "mixed"
        busy[group] += step["cost_ns"]
        host_bytes += step["work"]["bytes_by_op"]["engram_host"]
    return {
        "scheduled_tokens": tokens,
        "batch_busy_ns": busy,
        "host_read_bytes": host_bytes,
    }


def with_engram_cache(attention, cache_bytes_by_rank):
    """Add the per-rank attention state to the largest local row-cache occupancy."""
    return {
        **attention,
        "attention_total": attention["total"],
        "engram_cache_bytes_by_rank": list(cache_bytes_by_rank),
        "total": attention["total"] + max(cache_bytes_by_rank),
    }


def simulate(
    data,
    world,
    *,
    engram_placement="host",
    prefill_policy="reference",
    engram_cache_rows=0,
    resource_timeline=False,
    **options,
):
    from .ds41_model import EngramCache, state_bytes, step_work

    if data.get("ledger_provenance") and data.get("world_size") != world:
        raise ValueError("observation provenance world size differs from requested TP")

    if engram_placement not in ("device", "host") or prefill_policy not in (
        "reference",
        "ced_bounded",
    ):
        raise ValueError("unknown Engram placement or prefill policy")
    integer(engram_cache_rows, "Engram cache rows")

    def make_costs(data, requests, world, rates, limit):
        # Requests retain their absolute positions and token IDs across both branches.
        # Each branch gets a fresh cache; its state persists across that branch's steps.
        cache = EngramCache(engram_cache_rows)
        work = partial(
            step_work,
            tp=world,
            requests=requests,
            routes=data.get("routes"),
            engram=data.get("engram"),
            cache=cache,
            prefill_policy=prefill_policy,
            placement=engram_placement,
            layer_detail=resource_timeline,
        )

        def resident(lengths, tp):
            return with_engram_cache(state_bytes(lengths, tp), cache.resident_bytes(tp))

        graph_for = None
        if resource_timeline:
            from .ds41_graph import populate

            graph_for = partial(
                populate, tp=world, requests=requests, prefill_policy=prefill_policy
            )
        return text_replay.BatchCosts(
            requests, world, rates, limit, work, resident, graph_for=graph_for
        )

    result = text_replay.simulate_text(
        data,
        world,
        check_input=check_input,
        make_costs=make_costs,
        default_rates=RATES,
        duration_formula="launch + max(compute, HBM) + TP collective + host Engram",
        **options,
    )
    result["assumptions"].update(
        prefill_policy=prefill_policy,
        engram_placement=engram_placement,
        engram_cache_rows=engram_cache_rows,
        host_bandwidth_scope="all TP ranks share one assumed effective host read bandwidth",
        state_budget="full-backbone logical attention state plus occupied Engram cache rows on the busiest rank; conservative for unfinished bounded-CED prompts; excludes weights, allocator padding and workspaces",
    )
    for branch in (result["free"], result["fixed"]):
        if branch is not None:
            branch["phase_accounting"] = phase_accounting(branch["steps"])
    # The other rates are per rank. Keep this distinction explicit for fitting.
    result["assumptions"]["per_node_rates"] = {
        "host_gbytes_s": result["assumptions"]["per_rank_rates"]["host_gbytes_s"]
    }
    result["assumptions"]["per_rank_rates"] = {
        k: v
        for k, v in result["assumptions"]["per_rank_rates"].items()
        if k != "host_gbytes_s"
    }
    result["engram_source"] = (
        "provided_row_ids" if "engram" in data else "checkpoint_token_hash"
    )
    result["engram_sha256"] = (
        text_replay.digest(data["engram"]) if "engram" in data else None
    )
    result["ledger_provenance"] = data.get("ledger_provenance", {})
    return result


def configure(commands):
    actions = text_replay.configure_text(
        commands, "ds41", "DeepSeek-V4.1-Flash-1017 text-only replay"
    )
    for p in actions:
        p.add_argument(
            "--resource-timeline",
            action="store_true",
            help="price explicit state and TP message dependencies",
        )
        p.add_argument("--engram-placement", choices=("host", "device"), default="host")
        p.add_argument("--engram-cache-rows", type=int, default=0)
        p.add_argument(
            "--prefill-policy",
            choices=("reference", "ced_bounded"),
            default="reference",
        )


def execute(a):
    text_replay.execute_text(
        a,
        smoke_input,
        simulate,
        engram_placement=a.engram_placement,
        prefill_policy=a.prefill_policy,
        engram_cache_rows=a.engram_cache_rows,
        resource_timeline=a.resource_timeline,
    )
