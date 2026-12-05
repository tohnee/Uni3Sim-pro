"""Text-only Qwen4 schedule simulation, pinned checkpoint, MTP disabled."""

from functools import partial

from . import ds41_cli, text_replay
from .qwen4_model import MODEL, REVISION, graph_for, state_bytes, step_work, text_config

RATES = ds41_cli.RATES.copy()


def smoke_input():
    data = ds41_cli.smoke_input()
    return {**data, "model": MODEL, "revision": REVISION}


def check_input(data, fixed):
    requests = text_replay.check_text_input(data, fixed, MODEL, REVISION, text_config())
    if (
        data.get("mtp")
        or data.get("enable_mtp")
        or data.get("speculative_config") is not None
    ):
        raise ValueError("Qwen4 replay requires MTP disabled")
    # Pinned vision start/end, pad, image and video IDs.
    for r in requests.values():
        if r.get("multi_modal_data") or any(
            248053 <= t <= 248057
            for field in ("prompt_ids", "output_ids")
            for t in r[field]
        ):
            raise ValueError("Qwen4 replay requires text-only tokens")
    return requests


def simulate(data, world, *, ngram_placement="host", resource_timeline=True, **options):
    from .qwen4_observe import check_provenance

    check_provenance(data, world)
    if resource_timeline is not True:
        raise ValueError("Qwen4 requires resource_timeline=True")

    def costs(data, req, tp, rates, limit):
        work = partial(
            step_work,
            tp=tp,
            requests=req,
            routes=data.get("routes"),
            qsa_blocks=data.get("qsa_blocks"),
            ngram_placement=ngram_placement,
        )
        return text_replay.BatchCosts(
            req, tp, rates, limit, work, state_bytes, graph_for=graph_for
        )

    report = text_replay.simulate_text(
        data,
        world,
        check_input=check_input,
        make_costs=costs,
        default_rates=RATES,
        duration_formula="TP-group resource timeline",
        **options,
    )
    report["assumptions"].update(
        mtp=False,
        ngram_placement=ngram_placement,
        ngram_policy="exact hashed keys, cold logical rows, early lookup",
        qsa="replicated BF16 KV and index, cardinality of selected blocks plus tail",
        gdn="FP32 state and BF16 conv, recurrent-equivalent arithmetic",
        parallelism="TP only, replicated HC, ring collectives, BF16 logits gather",
    )
    if "rank_observation_provenance" in data:
        report["rank_observation_provenance"] = data["rank_observation_provenance"]
        report["assumptions"]["rank_observation_policy"] = (
            "conditional replay assuming batch-invariant choices for the given token IDs"
        )
    return report


def configure(commands):
    for p in text_replay.configure_text(
        commands, "qwen4", "Qwen4-35B-A3B text-only MTP-off replay"
    ):
        p.add_argument("--ngram-placement", choices=("host", "device"), default="host")
        p.add_argument(
            "--resource-timeline",
            action="store_true",
            default=True,
            help="always enabled for Qwen4",
        )


def execute(a):
    text_replay.execute_text(
        a, smoke_input, simulate, ngram_placement=a.ngram_placement
    )
