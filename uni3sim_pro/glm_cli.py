"""Text-only GLM-5.3-Flash schedule replay with scenario costs and no speculative tokens."""

from functools import partial

from . import text_replay

# Preserve the existing GLM Python entry points as well as the CLI.
digest = text_replay.digest
fixed_schedule = text_replay.fixed_schedule
fixed_timeline = text_replay.fixed_timeline
branch = text_replay.branch
compare_client = text_replay.compare_client

# Common scenario for all boards. Rates are per GPU; no measured timing is implied.
RATES = {
    "compute_tflops": 100.0,
    "hbm_gbytes_s": 1000.0,
    "link_gbytes_s": 100.0,
    "step_launch_ns": 1000,
}


def smoke_input():
    from .glm_model import MODEL, REVISION

    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "source_kind": "synthetic_fixture",
        "modality": "text",
        "speculative_tokens": 0,
        "requests": [
            {
                "id": "short",
                "at_ns": 0,
                "prompt_ids": [46, 100, 91],
                "output_ids": [72, 70],
            },
            {
                "id": "long",
                "at_ns": 0,
                "prompt_ids": [200, 888, 89, 99, 71],
                "output_ids": [82, 33, 77],
            },
        ],
        "steps": [
            {"members": [{"id": key, "before": before, "scheduled": n}]}
            for key, before, n in [
                ("short", 0, 3),
                ("short", 3, 1),
                ("long", 0, 4),
                ("long", 4, 1),
                ("long", 5, 1),
                ("long", 6, 1),
            ]
        ],
    }


def check_input(data, fixed):
    from .glm_model import MODEL, REVISION, text_config

    return text_replay.check_text_input(data, fixed, MODEL, REVISION, text_config())


class BatchCosts(text_replay.BatchCosts):
    def __init__(self, data, requests, world, rates, state_limit_bytes):
        from .glm_model import state_bytes, step_work

        self.routes = data.get("routes")
        super().__init__(
            requests,
            world,
            rates,
            state_limit_bytes,
            partial(step_work, tp=world, routes=self.routes),
            state_bytes,
        )


def simulate(data, world, **kwargs):
    return text_replay.simulate_text(
        data,
        world,
        check_input=check_input,
        make_costs=BatchCosts,
        default_rates=RATES,
        duration_formula="launch + max(compute, HBM) + collective",
        **kwargs,
    )


def configure(commands):
    text_replay.configure_text(
        commands, "glm", "GLM-5.3-Flash text-only CPU schedule simulation"
    )


def execute(a):
    text_replay.execute_text(a, smoke_input, simulate)
