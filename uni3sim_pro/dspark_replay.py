"""Trace-conditioned DSpark serving experiments for DeepSeek-V4.1-Flash-1017."""

import json
from math import isfinite
from pathlib import Path

from scripts.measure_collectives import save_new

from .calibration import METRICS, first_shape_difference
from .ds41_cli import RATES
from .ds41_model import MODEL, REVISION, EngramCache, step_work, text_config
from .dspark_state import RequestState
from .metrics import integer
from .text_replay import check_text_input, digest, work_duration


def smoke_input():
    requests = [
        {
            "id": "a",
            "at_ns": 0,
            "prompt_ids": [10, 11, 10, 12, 13, 14, 15],
            "output_ids": list(range(20, 28)),
        },
        {
            "id": "b",
            "at_ns": 0,
            "prompt_ids": [12, 13, 14],
            "output_ids": [40, 42, 43, 44],
        },
        {"id": "c", "at_ns": 9_000_000, "prompt_ids": [14, 15], "output_ids": [52, 53]},
    ]
    raw = {
        "a": [([21, 90, 91, 92, 93], 1, 22), ([23, 24, 25], 3, 26), ([], 0, 27)],
        "b": [([80, 81], 0, 42), ([43, 44, 90], 2, 45)],
        "c": [([], 0, 53)],
    }
    drafts = {
        key: [
            {"proposed_ids": p, "accepted_count": n, "sampled_id": s}
            for p, n, s in rows
        ]
        for key, rows in raw.items()
    }
    # Independent, explicitly prescribed singleton batches; A's prefill is chunked.
    fixed = {
        "off": {
            "a": [(0, 3), (3, 4)] + [(p, 1) for p in range(7, 14)],
            "b": [(0, 3), (3, 1), (4, 1), (5, 1)],
            "c": [(0, 2), (2, 1)],
        },
        "on": {
            "a": [(0, 3), (3, 4), (7, 6), (9, 4), (13, 1)],
            "b": [(0, 3), (3, 3), (4, 4)],
            "c": [(0, 2), (2, 1)],
        },
    }
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "modality": "text",
        "source_kind": "synthetic_fixture",
        "speculative_tokens": 5,
        "requests": requests,
        "drafts": drafts,
        "drafter_after": {
            "a": {
                "7": [21, 90, 91, 92, 93],
                "9": [23, 24, 25, 35, 36],
                "14": [68, 69, 70, 71, 72],
            },
            "b": {"3": [80, 81, 82, 83, 84], "4": [43, 44, 90, 91, 92]},
            "c": {},
        },
        "schedules": {
            arm: [
                {"members": [{"id": k, "before": p, "scheduled": q}]}
                for k, turns in by_req.items()
                for p, q in turns
            ]
            for arm, by_req in fixed.items()
        },
    }


def draft_work(context_tokens, blocks, world, block):
    """Logical seed traffic and fixed-size parallel draft blocks; uniform expert coverage prior."""
    c = text_config()
    h, d, v = c["hidden_size"], c["head_dim"], c["vocab_size"]
    layers = c["num_nextn_predict_layers"]
    top, experts = c["dspark_num_experts_per_tok"], c["dspark_n_routed_experts"]
    n = len(blocks) * block
    main = len(c["dspark_target_layer_ids"]) * h * h
    seed = main + layers * h * d
    qr, heads, out = c["q_lora_rank"], c["num_attention_heads"], c["o_lora_rank"]
    proj = h * (qr + d) + qr * heads * d + heads * d * out + c["o_groups"] * out * h
    expert = 3 * h * c["moe_intermediate_size"]
    markov = c["dspark_markov_rank"]
    shared = c["n_shared_experts"]
    distinct = experts * (1 - (1 - top / experts) ** n)
    flops = {
        "context_projection": 2 * context_tokens * seed * world,
        "draft_attention": layers
        * (
            2 * n * proj
            + 4
            * heads
            * d
            * block
            * sum(min(x, c["sliding_window"]) + block for x in blocks)
        ),
        "draft_moe": 2 * layers * n * (expert * (top + shared) + h * experts),
        "draft_heads": 2 * n * (h * v + world * (h + markov)),
        "markov_head": 2 * n * markov * v * world,
    }
    traffic = {
        "context_weights": seed * world * int(context_tokens > 0),
        "context_rows": context_tokens * layers * d * world,
        "draft_weights": int(n > 0)
        * (layers * (proj + shared * expert + h * experts) + 2 * v * h),
        "markov_head": int(n > 0) * 2 * markov * world * (v + n),
        "routed_expert_weights": round(layers * distinct * expert * (0.5 + 1 / 32)),
        "tp_collective": 2 * (world - 1) * n * (2 * layers * h * 2 + 4 * v),
    }
    return {
        "context_tokens": context_tokens,
        "block_rows": n,
        "proposals_requested": len(blocks),
        "flops_by_op": flops,
        "bytes_by_op": traffic,
    }


def _validate(data, world, budget, cap, rates):
    if (
        type(world) is not int
        or world not in (4, 8)
        or (
            ("world_size" in data or data.get("source_kind") == "external_schedule")
            and data.get("world_size") != world
        )
    ):
        raise ValueError("paired trace world size must match TP4/8")
    integer(budget, "budget", 1)
    integer(cap, "cap", 1)
    k = integer(data["speculative_tokens"], "draft depth", 1)
    if k > text_config()["dspark_block_size"] or data["source_kind"] not in (
        "synthetic_fixture",
        "external_schedule",
    ):
        raise ValueError("invalid 1017 DSpark depth or schedule provenance")
    if set(rates) != set(RATES) or any(
        type(v) not in (float, int)
        or not isfinite(v)
        or (v < 0 if key == "step_launch_ns" else v <= 0)
        for key, v in rates.items()
    ):
        raise ValueError("invalid hardware rate scenario")
    if set(data["schedules"]) != {"off", "on"}:
        raise ValueError("provide independent fixed schedules for both arms")
    for arm in ("off", "on"):
        rs = [
            dict(
                r,
                output_ids=r.get("off_output_ids", r["output_ids"])
                if arm == "off"
                else r["output_ids"],
            )
            for r in data["requests"]
        ]
        checked = check_text_input(
            dict(data, speculative_tokens=0, requests=rs, steps=data["schedules"][arm]),
            True,
            MODEL,
            REVISION,
            text_config(),
        )
    if set(data["drafts"]) != set(checked):
        raise ValueError("provide draft ledger for each request (may be empty)")
    if "drafter_after" in data:
        produced = data["drafter_after"]
        if not isinstance(produced, dict) or not set(produced).issubset(checked):
            raise ValueError("invalid produced draft request IDs")
        for frontiers in produced.values():
            if not isinstance(frontiers, dict):
                raise TypeError("map produced drafts by post-target frontier")
            for frontier, ids in frontiers.items():
                if (
                    not isinstance(frontier, str)
                    or not frontier.isascii()
                    or not frontier.isdecimal()
                    or str(int(frontier)) != frontier
                    or not isinstance(ids, list)
                    or len(ids) > k
                    or any(
                        type(t) is not int or not 0 <= t < text_config()["vocab_size"]
                        for t in ids
                    )
                ):
                    raise ValueError(
                        "invalid produced draft IDs, width or logical frontier"
                    )
    for rounds in data["drafts"].values():
        if not isinstance(rounds, list) or any(
            not isinstance(t.get("proposed_ids"), list) or len(t["proposed_ids"]) > k
            for t in rounds
        ):
            raise ValueError("invalid verified proposal width")


class _Arm:
    def __init__(
        self, data, arm, world, budget, cap, rates, placement, phase_pricer=None
    ):
        self.phase_pricer = phase_pricer
        self.on = arm == "on"
        self.depth = data["speculative_tokens"]
        self.produced = data.get("drafter_after") if self.on else None
        self.produced_visited = set()
        self.requests = {r["id"]: r for r in data["requests"]}
        self.outputs = {
            k: r["output_ids"] if self.on else r.get("off_output_ids", r["output_ids"])
            for k, r in self.requests.items()
        }
        self.rounds = data["drafts"]
        self.world, self.budget, self.cap, self.rates, self.placement = (
            world,
            budget,
            cap,
            rates,
            placement,
        )
        self.pos = dict.fromkeys(self.requests, 0)
        self.events = {k: [] for k in self.requests}
        self.rows = {
            k: {
                "id": k,
                "input_tokens": len(r["prompt_ids"]),
                "issue_ns": r["at_ns"],
                "scheduled_ns": r.get("scheduled_at_ns", r["at_ns"]),
                "chunks": [],
                "status": "ok",
            }
            for k, r in self.requests.items()
        }
        self.states = {}
        self.steps = []
        self.now = 0
        self.cache = EngramCache(0)

    def decode(self, k):
        st = self.states[k]
        if not self.on:
            return {
                "proposed_ids": [],
                "accepted_count": 0,
                "sampled_id": self.outputs[k][len(st.output_ids)],
            }
        if st.round_index >= len(self.rounds[k]):
            raise ValueError(
                f"missing verification decision for {k} round {st.round_index}"
            )
        return self.rounds[k][st.round_index]

    def live(self, k):
        return k not in self.states or not self.states[k].finished

    def free(self):
        # A ready verifier reserves the full recorded input block. A short budget defers it,
        # rather than using its future accepted count to admit a wider batch.
        order = sorted(self.requests, key=lambda k: self.requests[k]["at_ns"])
        while live := [k for k in order if self.live(k)]:
            self.now = max(self.now, self.requests[live[0]]["at_ns"])
            remaining = self.budget
            members = []
            for k in live[: self.cap]:
                if (
                    self.requests[k]["at_ns"] > self.now
                    or len(members) == self.cap
                    or remaining == 0
                ):
                    break
                if k in self.states:
                    width = 1 + len(self.decode(k)["proposed_ids"])
                else:
                    width = min(
                        len(self.requests[k]["prompt_ids"]) - self.pos[k], remaining
                    )
                if width <= remaining:
                    members.append({"id": k, "before": self.pos[k], "scheduled": width})
                    remaining -= width
            if not members:
                raise ValueError("verify width exceeds the entire target token budget")
            self.batch(members)

    def batch(self, raw):
        if (
            not raw
            or len(raw) > self.cap
            or sum(integer(m["scheduled"], "scheduled", 1) for m in raw) > self.budget
        ):
            raise ValueError("empty batch or scheduler limits exceeded")
        ids = [m["id"] for m in raw]
        if len(set(ids)) != len(ids) or any(
            k not in self.requests or not self.live(k) for k in ids
        ):
            raise ValueError("unknown, completed or duplicate batch member")
        active = {k for k in self.pos if self.pos[k] > 0 and self.live(k)}
        if len(active.union(ids)) > self.cap:
            raise ValueError("fixed batch exceeds the active request admission limit")
        start = max(self.now, *(self.requests[k]["at_ns"] for k in ids))
        members = []
        transient = {}
        events = {}
        seed_tokens = 0
        blocks = []
        drafted_after = {}
        for src in raw:
            k = src["id"]
            r = self.requests[k]
            before, q = integer(src["before"], "logical context"), src["scheduled"]
            if before != self.pos[k]:
                raise ValueError("discontinuous logical KV frontier")
            prompt = r["prompt_ids"]
            prefill = k not in self.states
            phase = "prefill" if prefill else "decode"
            if prefill:
                if before + q > len(prompt):
                    raise ValueError(
                        "mixed prefill and speculative verify within one member"
                    )
                self.pos[k] += q
                first = self.pos[k] == len(prompt)
                sampled = int(first)
                transient[k] = {"prompt_ids": prompt, "output_ids": self.outputs[k]}
                if first:
                    maximum = r.get("max_output_tokens", len(self.outputs[k]))
                    st = RequestState(
                        k,
                        prompt,
                        self.outputs[k][0],
                        maximum,
                        r.get("eos_ids", ()),
                        self.world,
                    )
                    self.states[k] = st
                    events[k] = {
                        "kind": "prefill_first_token",
                        "before": before,
                        "committed_ids": st.output_ids.copy(),
                        "proposed_ids": [],
                        "accepted_ids": [],
                        "rejected_ids": [],
                    }
                # Seed even a chunk before the first sample. All seed costs precede the step callback.
                if self.on:
                    seed_tokens += q
            else:
                st = self.states[k]
                record = self.decode(k)
                proposed = record["proposed_ids"]
                if self.produced is not None:
                    previous = self.produced.get(k, {}).get(str(before), [])
                    if proposed != previous[: len(proposed)]:
                        raise ValueError(
                            "verified IDs differ from the preceding produced draft"
                        )

                if q != 1 + len(proposed):
                    raise ValueError(
                        "scheduled verification width differs from proposed inputs"
                    )
                # Target attention, Engram n-grams and LM head see all trial rows, including discarded ones.
                transient[k] = {
                    "prompt_ids": prompt,
                    "output_ids": st.output_ids + proposed + [0],
                }
                event = st.apply_round(
                    proposed, record["accepted_count"], record["sampled_id"]
                )
                events[k] = dict(event, kind="verify" if proposed else "decode")
                self.pos[k] = st.before
                sampled = q

            if k in events:
                st = self.states[k]
                n = len(st.output_ids)
                committed = events[k]["committed_ids"]
                if committed != self.outputs[k][
                    n - len(committed) : n
                ] or st.finished != (n == len(self.outputs[k])):
                    raise ValueError(
                        f"committed output or stopping condition differs for request {k}"
                    )
            if self.on:
                frontier = str(self.pos[k])
                if self.produced is not None:
                    produced = self.produced.get(k, {}).get(frontier, [])
                    if frontier in self.produced.get(k, {}):
                        self.produced_visited.add((k, frontier))
                    drafted_after[k] = produced
                elif k in events and not self.states[k].finished:
                    drafted_after[k] = self.decode(k)["proposed_ids"]
                if drafted_after.get(k):
                    blocks.append(self.pos[k])
                if not prefill and (
                    not self.states[k].finished or drafted_after.get(k)
                ):
                    seed_tokens += len(events[k]["committed_ids"])
            members.append(
                {
                    "id": k,
                    "before": before,
                    "scheduled": q,
                    "phase": phase,
                    "generated": sampled,
                }
            )
        work = step_work(
            members,
            self.world,
            requests=transient,
            placement=self.placement,
            verify=True,
            cache=self.cache,
        )
        target_ns, target_components = work_duration(work, self.world, self.rates)
        draft = draft_work(seed_tokens, blocks, self.world, self.depth)
        draft_ns = (
            work_duration(draft, self.world, self.rates)[0]
            if (seed_tokens or blocks)
            else 0
        )
        samples = sum(m["generated"] for m in members)
        phase_price = None
        duration = target_ns + draft_ns
        if self.phase_pricer is not None:
            phase_price = self.phase_pricer(
                {
                    "members": members,
                    "target_samples": samples,
                    "drafted_after": drafted_after,
                    "target_ns": target_ns,
                    "draft_ns": draft_ns,
                }
            )
            duration = sum(
                integer(phase_price[p], p)
                for p in ("target", "verify", "draft", "host_residual")
            )
            if duration <= 0:
                raise ValueError("calibrated step has no duration")
        end = start + duration
        for m in members:
            k = m["id"]
            event = events.get(k)
            m["generated"] = len(event["committed_ids"]) if event else 0
            if event:
                self.events[k].append(
                    dict(event, step_index=len(self.steps), commit_ns=end)
                )
                self.rows[k]["chunks"].append([end, m["generated"]])
                self.rows[k]["complete_ns"] = end
        self.steps.append(
            {
                "members": members,
                "start_ns": start,
                "end_ns": end,
                "cost_ns": end - start,
                **({"phase_price": phase_price} if phase_price is not None else {}),
                "target_ns": target_ns,
                "target_components": target_components,
                "target_samples": samples,
                "drafted_after": drafted_after,
                "target_flops": sum(work["flops_by_op"].values()),
                "target_bytes_by_op": work["bytes_by_op"],
                "draft_ns": draft_ns,
                "draft_work": draft,
            }
        )
        self.now = end

    def report(self, fixed):
        from .__main__ import scores

        if any(self.live(k) for k in self.requests) or (
            self.on
            and any(
                self.states[k].round_index != len(self.rounds[k]) for k in self.requests
            )
        ):
            raise ValueError(
                "incomplete fixed schedule or unused verification decisions"
            )
        if fixed and self.produced is not None:
            known = {
                (k, p) for k, frontiers in self.produced.items() for p in frontiers
            }
            if self.produced_visited != known:
                raise ValueError(
                    "produced drafts do not match fixed post-target frontiers"
                )
        trace = {
            "schema": 1,
            "endpoint": "virtual_engine_zero_delivery",
            "allocated_gpus": self.world,
            "output_denominator_gpus": self.world,
            "window_start_ns": 0,
            "window_end_ns": self.now,
            "final_query_id": max(self.rows, key=lambda k: self.rows[k]["issue_ns"]),
            "requests": list(self.rows.values()),
        }
        return {
            "steps": self.steps,
            "trace": trace,
            "scores": scores(trace),
            "events": self.events,
            "output_ids": {k: st.output_ids for k, st in self.states.items()},
        }


def delta(a, b):
    aa, bb = a["scores"]["inferencex"], b["scores"]["inferencex"]
    return {
        k: None if aa[k] is None or bb[k] is None else aa[k] - bb[k]
        for k in (*METRICS, "output_tok_s_per_allocated_gpu")
    }


def compare(
    data,
    world=4,
    budget=16,
    cap=4,
    rates=None,
    engram_placement="host",
    *,
    phase_pricers=None,
):
    rates = RATES if rates is None else rates
    _validate(data, world, budget, cap, rates)
    result = {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "world_size": world,
        "source_kind": data["source_kind"],
        "hardware_run_performed": False,
        "timing_source": "training_session_phase_profile"
        if phase_pricers is not None
        else "uncalibrated_analytical_scenario",
        "workload_sha256": digest(data["requests"]),
        "drafts_sha256": digest(data["drafts"]),
        "drafter_after_sha256": digest(data["drafter_after"])
        if "drafter_after" in data
        else None,
        "draft_production_source": "observed_post_target_frontier"
        if "drafter_after" in data
        else "inferred_from_next_verify",
        "schedule_sha256": {
            arm: digest(sched) for arm, sched in data["schedules"].items()
        },
        "assumptions": {
            "rates": rates,
            "simulated_prefill_policy": "reference",
            "engram_placement": engram_placement,
            "budget": budget,
            "cap": cap,
            "free_policy": "FCFS token-budget packing; fixed observed proposal widths and per-request decisions",
            "commit_clock": "synchronous end of target verification plus next proposal generation",
            "draft_work": "reference block-wide projection, SWA, MoE, LM and Markov heads; configured query depth, replicated seed and Markov sampling, analytical weights and uniform expert coverage; zero host callback, no overlap",
        },
    }
    for arm in ("off", "on"):
        result[arm] = {}
        for mode in ("fixed", "free"):
            engine = _Arm(
                data,
                arm,
                world,
                budget,
                cap,
                rates,
                engram_placement,
                phase_pricers[arm] if phase_pricers is not None else None,
            )
            if mode == "fixed":
                for step in data["schedules"][arm]:
                    engine.batch(step["members"])
            else:
                engine.free()
            result[arm][mode] = engine.report(mode == "fixed")
        branches = result[arm]
        branches["first_shape_difference"] = first_shape_difference(
            branches["fixed"]["steps"], branches["free"]["steps"]
        )
        branches["free_minus_fixed"] = delta(branches["free"], branches["fixed"])
    result["comparisons"] = {
        "on_minus_off": {
            m: delta(result["on"][m], result["off"][m]) for m in ("fixed", "free")
        }
    }
    result["same_committed_outputs"] = (
        result["on"]["fixed"]["output_ids"] == result["off"]["fixed"]["output_ids"]
    )
    return result


def configure(commands):
    root = commands.add_parser("dspark", help="DeepSeek 1017 paired speculative replay")
    sub = root.add_subparsers(dest="action", required=True)
    for name in ("smoke", "replay"):
        p = sub.add_parser(name)
        if name == "smoke":
            p.add_argument("--trace-out", type=Path)
        else:
            p.add_argument("--trace", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--world-size", type=int, choices=(4, 8), default=4)
        p.add_argument("--budget", type=int, default=16)
        p.add_argument("--cap", type=int, default=4)
        p.add_argument("--engram-placement", choices=("host", "device"), default="host")
        p.add_argument(
            "--rates",
            type=Path,
            help="per-rank compute, HBM and link plus shared node host rate JSON",
        )


def execute(a):
    data = smoke_input() if a.action == "smoke" else json.loads(a.trace.read_text())
    result = compare(
        data,
        a.world_size,
        a.budget,
        a.cap,
        json.loads(a.rates.read_text()) if a.rates else None,
        a.engram_placement,
    )
    if a.action == "smoke" and a.trace_out:
        if a.trace_out.resolve() == a.out.resolve() or a.out.exists():
            raise ValueError("choose separate, unused output paths")
        save_new(a.trace_out, data)
    save_new(a.out, result)
