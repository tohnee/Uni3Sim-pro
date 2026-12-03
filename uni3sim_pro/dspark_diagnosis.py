"""Train same-node DSpark stage durations and diagnose a separately captured holdout."""

import argparse
from collections import Counter, defaultdict
from math import floor
from pathlib import Path
from statistics import median

from scripts.measure_collectives import save_new

from .dspark_pair import _errors, _session, pair_traces, read
from .dspark_replay import compare
from .text_replay import digest

PHASES = ("target", "verify", "draft", "host_residual")
ARMS = ("off", "on")
METRICS = ("p90_ttft_ns", "p90_tpot_ns", "output_tok_s")


def _identity(members):
    return sorted((m["id"], m["before"], m["scheduled"]) for m in members)


def _shape(step):
    return (
        tuple(
            sorted((m["phase"], m["before"], m["scheduled"]) for m in step["members"])
        ),
        step["target_samples"],
        tuple(sorted(len(row) for row in step["drafted_after"].values() if row)),
    )


def _family(step):
    return tuple(sorted({m["phase"] for m in step["members"]}))


def _basis(step):
    # The engine samples target rows in groups. Some partial prefills have no sampled row.
    return (step["target_ns"], max(1, step["target_samples"]), step["draft_ns"], 1)


def _phase_observation(step, batch):
    if _identity(step["members"]) != _identity(batch["members"]):
        raise ValueError("fixed replay and timed batch members differ")
    phases = {p: batch["critical_phase_ns"][p] for p in PHASES[:3]}
    if min(phases.values()) < 0 or sum(phases.values()) != batch["critical_gpu_ns"]:
        raise ValueError("invalid critical-rank stages")
    phases["host_residual"] = max(
        0, batch["update_end_ns"] - batch["schedule_ns"] - sum(phases.values())
    )
    return phases


class PhaseProfile:
    """Per-arm median stages at an exact shape; scale analytical work for unseen shapes."""

    def __init__(self, steps, timeline):
        self.exact = defaultdict(list)
        self.family = defaultdict(list)
        self.all = []
        if not steps or len(steps) != len(timeline["batches"]):
            raise ValueError("fixed/timed training batch counts differ")
        for step, b in zip(steps, timeline["batches"], strict=True):
            parts = list(_phase_observation(step, b).values())
            self.exact[_shape(step)].append(parts)
            samples = list(zip(parts, _basis(step), strict=True))
            self.family[_family(step)].append(samples)
            self.all.append(samples)

    def price(self, step):
        exact = self.exact.get(_shape(step))
        if exact:
            stages = [round(median(column)) for column in zip(*exact, strict=True)]
            return {**dict(zip(PHASES, stages, strict=True)), "coverage": "exact"}
        local = self.family.get(_family(step))
        pool = local or self.all
        coverage = "scaled" if local else "global_scaled"
        stages = []
        for i, base in enumerate(_basis(step)):
            ratios = [s[i][0] / s[i][1] for s in pool if s[i][1] > 0]
            if base and not ratios:
                # E.g. only observed terminal fallbacks with zero draft work. No fitted factor.
                ratios = [s[i][0] / s[i][1] for s in self.all if s[i][1] > 0]
                coverage = "global_scaled" if ratios else "analytic_fallback"
            stages.append(max(0, round(base * (median(ratios) if ratios else 1))))
        return {**dict(zip(PHASES, stages, strict=True)), "coverage": coverage}


def _p90(rows):
    rows = sorted(
        (r for r in rows if r["tpot_ns"] is not None),
        key=lambda r: (r["tpot_ns"], r["id"]),
    )
    if not rows:
        return [], {}
    frac = (len(rows) - 1) * 0.9
    index = floor(frac)
    upper_weight = frac - index
    mix = [(rows[index], 1 - upper_weight)]
    if upper_weight:
        mix.append((rows[index + 1], upper_weight))
    parts = {
        k: sum(
            row["span_parts_ns"][k] * weight / row["decode_intervals"]
            for row, weight in mix
        )
        for k in mix[0][0]["span_parts_ns"]
    }
    return [{"id": r["id"], "weight": w} for r, w in mix], parts


def _summarize(rows, trace):
    weights, parts = _p90(rows)
    return {
        "per_request": rows,
        "p90_contributors": weights,
        "p90_parts_ns": parts,
        "window_ns": trace["window_end_ns"] - trace["window_start_ns"],
        "output_tokens": sum(r["output_tokens"] for r in rows),
    }


def branch_statistics(branch):
    """Partition each simulated first-to-last output interval, including time spent serving peers."""
    steps = branch["steps"]
    rows = []
    for rid, events in branch["events"].items():
        first, last = events[0], events[-1]
        span = last["commit_ns"] - first["commit_ns"]
        count = sum(len(e["committed_ids"]) for e in events)
        interval = steps[first["step_index"] + 1 : last["step_index"] + 1]
        times = {p: 0 for p in PHASES}
        for step in interval:
            phases = step.get("phase_price") or {
                "target": step["target_ns"],
                "verify": 0,
                "draft": step["draft_ns"],
                "host_residual": 0,
            }
            for p in PHASES:
                times[p] += phases[p]
        times["idle"] = span - sum(times.values())
        rows.append(
            {
                "id": rid,
                "span_ns": span,
                "decode_intervals": count - 1,
                "tpot_ns": span / (count - 1) if count > 1 else None,
                "output_tokens": count,
                "commit_batches": len(events),
                "span_parts_ns": times,
                "peer_only_batch_ns": sum(
                    s["cost_ns"]
                    for s in interval
                    if rid not in {m["id"] for m in s["members"]}
                ),
                "first_batch": first["step_index"] + 1,
                "last_batch": last["step_index"] + 1,
            }
        )
    coverage = Counter(
        s["phase_price"]["coverage"] for s in steps if "phase_price" in s
    )
    return {
        **_summarize(rows, branch["trace"]),
        "coverage": dict(coverage),
        "batch_count": len(steps),
        "batch_widths": [len(s["members"]) for s in steps],
        "stages_ns": {
            p: sum(s["phase_price"][p] for s in steps if "phase_price" in s)
            for p in PHASES
        },
    }


def client_statistics(trace, timeline=None):
    """Report exact additive packet/commit endpoint identity; stage spans can overlap host time."""
    rows = []
    batches = {b["batch"]: b for b in timeline["batches"]} if timeline else {}
    for r in trace["requests"]:
        chunks = r["chunks"]
        count = sum(n for _, n in chunks)
        first = r.get("infx_first_choice_ns", chunks[0][0])
        last = r.get("infx_last_choice_ns", chunks[-1][0])
        span = last - first
        row = {
            "id": r["id"],
            "span_ns": span,
            "decode_intervals": count - 1,
            "tpot_ns": span / (count - 1) if count > 1 else None,
            "output_tokens": count,
            "token_chunks": len(chunks),
            "tokens_per_chunk": [n for _, n in chunks],
            "tail_after_last_choice_ns": r["complete_ns"] - last,
            "span_parts_ns": {"client_choice_interval": span},
        }
        if timeline:
            rounds = [e for e in timeline["requests"][r["id"]] if e["committed_ids"]]
            first_batch, last_batch = (
                batches[e["batch"]] for e in (rounds[0], rounds[-1])
            )
            # Absolute timestamps are comparable on the one host for this session only.
            server = last_batch["update_end_ns"] - first_batch["update_end_ns"]
            packet_edge = (chunks[-1][0] - last_batch["update_end_ns"]) - (
                chunks[0][0] - first_batch["update_end_ns"]
            )
            row["span_parts_ns"] = {
                "host_update_span": server,
                "delivery_lag_change": packet_edge,
                "empty_choice_frame_edges": span - (chunks[-1][0] - chunks[0][0]),
            }
            row["first_update_to_packet_ns"] = (
                chunks[0][0] - first_batch["update_end_ns"]
            )
            row["last_update_to_packet_ns"] = (
                chunks[-1][0] - last_batch["update_end_ns"]
            )
            row["commit_batches"] = len(rounds)
        rows.append(row)
    return _summarize(rows, trace)


def check_split(train_ids, holdout_ids, train_contract, holdout_contract):
    ids = [*train_ids, *holdout_ids]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("training and held-out sessions must be independent")
    if train_contract != holdout_contract:
        raise ValueError(
            "training and holdout hardware, serving or phase contract differs"
        )


def _load_pair(directory):
    directory = Path(directory)
    for arm in ARMS:
        control = directory / f"{arm}-control"
        if (
            any(control.glob("phases-*.jsonl"))
            or (control / "scheduler.drafts.jsonl").exists()
        ):
            raise ValueError("no-hook control contains an observation sidecar")
    sessions = {
        arm: {
            mode: _session(directory / f"{arm}-{mode}", mode)
            for mode in ("observed", "control")
        }
        for arm in ARMS
    }
    first = sessions["off"]["observed"]
    for records in sessions.values():
        for rec in records.values():
            if (
                rec[1] != first[1]
                or rec[0]["dspark_k"] != records["observed"][0]["dspark_k"]
            ):
                raise ValueError("session cohort, runtime or device mismatch")
    paired = pair_traces(*(sessions[arm]["observed"][2] for arm in ARMS))
    ids = {
        f"{arm}-{mode}": sessions[arm][mode][0]["session_id"]
        for arm in ARMS
        for mode in ("observed", "control")
    }
    s = first[0]
    if (
        s["world_size"] != 8
        or first[1][5] != "host"
        or s["target"] not in ("h20-sxm-141gb", "h100-sxm-80gb")
    ):
        raise ValueError("expected host Engram TP8 H20/H100")
    return sessions, paired, ids, (*first[1][:-2], paired["speculative_tokens"])


def experiment_metadata(directory, paired, contract):
    return {
        "model": paired["model"],
        "revision": paired["revision"],
        "dspark_k": paired["speculative_tokens"],
        "budget": contract[2],
        "cap": contract[3],
        "max_len": contract[4],
        "holdout_plan_sha256": digest(
            read(Path(directory) / "on-observed" / "plan.json")
        ),
    }


def _delta(a, b):
    return {
        k: a[k] - b[k] if a[k] is not None and b[k] is not None else None
        for k in METRICS
    }


def phase_residuals(steps, timeline, profile):
    rows = []
    for step, b in zip(steps, timeline["batches"], strict=True):
        measured = _phase_observation(step, b)
        predicted = profile.price(step)
        rows.append(
            {
                "batch": b["batch"],
                "coverage": predicted["coverage"],
                "measured_ns": measured,
                "predicted_ns": {k: predicted[k] for k in PHASES},
                "signed_ns": {k: predicted[k] - measured[k] for k in PHASES},
            }
        )
    if not rows:
        raise ValueError("empty held-out phase ledger")
    errors = {}
    for k in PHASES:
        absolute = sum(abs(r["signed_ns"][k]) for r in rows)
        total = sum(r["measured_ns"][k] for r in rows)
        errors[k] = {
            "absolute_ns_sum": absolute,
            "mae_ns": absolute / len(rows),
            "wape_percent": 100 * absolute / total if total else None,
        }
    return {"batches": rows, "error": errors}


def contrast(arms, mode):
    off, on = (arms[a]["accounting"][mode] for a in ARMS)
    scores_off, scores_on = (arms[a]["scores"][mode] for a in ARMS)
    delta = _delta(scores_on, scores_off)
    return {
        "throughput_up_and_tpot_worse": delta["output_tok_s"] > 0
        and delta["p90_tpot_ns"] is not None
        and delta["p90_tpot_ns"] > 0,
        "output_tokens_delta": on["output_tokens"] - off["output_tokens"],
        "throughput_window_delta_ns": on["window_ns"] - off["window_ns"],
        "p90_tpot_component_delta_ns": {
            k: v - off["p90_parts_ns"][k] for k, v in on["p90_parts_ns"].items()
        }
        if off["p90_parts_ns"]
        else {},
        "p90_contributors_off": off["p90_contributors"],
        "p90_contributors_on": on["p90_contributors"],
    }


def analyze(train_pair_dir, holdout_pair_dir):
    from .dspark_timeline import build_timeline

    train, train_trace, train_ids, contract = _load_pair(train_pair_dir)
    held, held_trace, held_ids, held_contract = _load_pair(holdout_pair_dir)
    check_split(train_ids.values(), held_ids.values(), contract, held_contract)
    options = {
        "world": 8,
        "budget": contract[2],
        "cap": contract[3],
        "engram_placement": "host",
    }
    reference = compare(train_trace, **options)
    profiles = {}
    for arm in ARMS:
        timeline = build_timeline(Path(train_pair_dir) / f"{arm}-observed")
        profiles[arm] = PhaseProfile(reference[arm]["fixed"]["steps"], timeline)
    analytic = compare(held_trace, **options)
    priced = compare(
        held_trace, phase_pricers={a: p.price for a, p in profiles.items()}, **options
    )
    results = {}
    for arm in ARMS:
        measured = build_timeline(Path(holdout_pair_dir) / f"{arm}-observed")
        client = held[arm]
        scores = {
            mode: client[mode][3]["inferencex"] for mode in ("control", "observed")
        }
        scores.update(
            {
                mode: priced[arm][mode]["scores"]["inferencex"]
                for mode in ("fixed", "free")
            }
        )
        accounting = {
            mode: branch_statistics(priced[arm][mode]) for mode in ("fixed", "free")
        }
        for mode in ("observed", "control"):
            trace = read(Path(holdout_pair_dir) / f"{arm}-{mode}" / "client.json")[
                "client_trace"
            ]
            accounting[mode] = client_statistics(
                trace, measured if mode == "observed" else None
            )
        original = {
            mode: analytic[arm][mode]["scores"]["inferencex"]
            for mode in ("fixed", "free")
        }
        results[arm] = {
            "scores": scores,
            "analytic_scores": original,
            "accounting": accounting,
            "timeline": measured,
            "first_shape_difference": priced[arm]["first_shape_difference"],
            "analytic_first_shape_difference": analytic[arm]["first_shape_difference"],
            "heldout_errors": {
                mode: {
                    ref: _errors(scores[mode], scores[ref])
                    for ref in ("observed", "control")
                }
                for mode in ("fixed", "free")
            },
            "analytic_errors_vs_control": {
                mode: _errors(s, scores["control"]) for mode, s in original.items()
            },
            "observer_effect_vs_control": _errors(
                scores["observed"], scores["control"]
            ),
            "heldout_stage_errors": phase_residuals(
                analytic[arm]["fixed"]["steps"], measured, profiles[arm]
            ),
            "training": {
                "batches": len(profiles[arm].all),
                "distinct_shapes": len(profiles[arm].exact),
            },
        }
    comparisons = {
        m: _delta(results["on"]["scores"][m], results["off"]["scores"][m])
        for m in ("fixed", "free", "observed", "control")
    }
    return {
        "schema": 1,
        "experiment": experiment_metadata(holdout_pair_dir, held_trace, held_contract),
        "target": contract[0],
        "world_size": 8,
        "engram_placement": "host",
        "hardware_run_performed": train["on"]["observed"][0]["hardware_run_performed"],
        "planned_arrival_sha256": held_trace["planned_arrival_sha256"],
        "training_session_ids": train_ids,
        "holdout_session_ids": held_ids,
        "arms": results,
        "on_minus_off": comparisons,
        "mechanism_contrast": {m: contrast(results, m) for m in comparisons},
        "profile_method": "median of same-rank phases at exact batch shape, otherwise median work ratios within phase family then whole arm",
        "clock_model": "serialized target, verification, draft and nonnegative host-wall residual; no between-batch gaps or client delivery model",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "holdout", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    save_new(args.out, analyze(args.train, args.holdout))


if __name__ == "__main__":
    main()
