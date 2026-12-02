"""Select among two SKUs and custom AllReduce on/off under predeclared latency limits."""

from math import isfinite
from statistics import mean

MODELS = ("operators", "service_adjusted")
BRANCHES = ("locked_profile", "free")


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
    if h20["source_kind"] not in ("cuda", "synthetic_fixture") or real is not h20["hardware_run_performed"]:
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
            k: {
                "same_output": req[k]["output_digest"] == other[k]["output_digest"],
                "issue_h100_minus_h20_ns": other[k]["issue_offset_ns"] - req[k]["issue_offset_ns"],
            }
            for k in req
        }
    return {
        "schema": 1,
        "source_kind": h20["source_kind"],
        "hardware_run_performed": real,
        "cohort_sha256": h20["cohort_sha256"],
        "service_contract": h20["service_contract"],
        "runtime_differences": runtime,
        "paired_requests": pairs,
        "observed_h100_over_h20": ratios if real else None,
        "targets": {
            r["target"]: {
                "holdout": r["operators"]["holdout"],
                "train_cells": r["operators"]["train_cells"],
                "holdout_cells": r["operators"]["holdout_cells"],
                "arms": {
                    arm: {
                        name: {"locked_profile": m["errors"]["locked_profile"], "free": m["errors"]["free"]}
                        for name, m in item["cost_models"].items()
                    }
                    for arm, item in r["arms"].items()
                },
            }
            for r in (h20, h100)
        },
    }


def decision_loss(predictions, observations, quantile, ttft_ns, tpot_ns):
    """Utility is output tokens/s/allocated GPU for an SLO-feasible system, else zero."""
    if not predictions or set(predictions) != set(observations):
        raise ValueError("prediction and control candidate sets must match")

    def utilities(scores):
        result = {}
        for key, row in scores.items():
            ttft, tpot, rate = (
                row[f"p{quantile}_ttft_ns"],
                row[f"p{quantile}_tpot_ns"],
                row["output_tok_s_per_allocated_gpu"],
            )
            if (
                any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in (ttft, tpot, rate))
                or rate == 0
            ):
                raise ValueError("invalid latency or throughput observation")
            result[key] = rate if ttft <= ttft_ns and tpot <= tpot_ns else 0
        return result

    def best(values):
        top = max(values.values())
        return sorted(k for k, v in values.items() if v == top) if top else []

    predicted = utilities(predictions)
    measured = utilities(observations)
    choices, optimal = best(predicted), best(measured)
    chosen = choices[0] if choices else None
    oracle = optimal[0] if optimal else None
    realized = measured[chosen] if chosen else 0
    loss = 100 * (measured[oracle] - realized) / measured[oracle] if oracle else None
    return {
        "chosen": chosen,
        "predicted_ties": choices,
        "oracle_best": oracle,
        "oracle_ties": optimal,
        "false_feasible": sorted(k for k in measured if predicted[k] and not measured[k]),
        "false_infeasible": sorted(k for k in measured if measured[k] and not predicted[k]),
        "realized_tok_s_per_gpu": realized,
        "best_feasible_tok_s_per_gpu": measured.get(oracle),
        "loss_pct": loss,
    }


def evaluate_branches(mode, predictions, controls, quantile, ttft_ms, tpot_ms):
    if any(predictions[mode, m, b].keys() != controls.keys() for m in MODELS for b in BRANCHES):
        return None
    return {
        m: {
            b: decision_loss(predictions[mode, m, b], controls, quantile, ttft_ms * 1e6, tpot_ms * 1e6)
            for b in BRANCHES
        }
        for m in MODELS
    }


def select_sessions(pairs, quantile, ttft_ms, tpot_ms):
    if (
        not pairs
        or quantile not in (90, 99)
        or any(type(v) not in (float, int) or not isfinite(v) or v <= 0 for v in (ttft_ms, tpot_ms))
    ):
        raise ValueError("matched sessions and positive finite TTFT/TPOT limits required")
    reference = pairs[0][0]
    all_train, all_eval = set(), set()
    sessions = []
    for h20, h100 in pairs:
        comparison = cross_board(h20, h100)
        if any(
            h20[k] != reference[k] for k in ("cohort_sha256", "source_kind", "service_contract", "contract")
        ):
            raise ValueError("test sessions must use the same workload, contract and evidence category")
        predictions = {
            (mode, m, b): {}
            for mode in ("cost_models", "legacy_cost_models")
            for m in MODELS
            for b in BRANCHES
        }
        controls, runs, sequences = {}, {}, []
        status = "paired"
        for r in (h20, h100):
            target = r["target"]
            train = {(target, r["operators"]["train_id"])}
            evaluation = [(target, r["operators"]["holdout_id"])]
            for arm, data in r["arms"].items():
                name = target + "/" + arm
                train.add((target, data["train_run"]))
                evaluation.append((target, data["eval_run"]))
                ctl = (r.get("control") or {}).get(arm)
                runs[name] = {"train": data["train_run"], "eval": data["eval_run"], "control": None}
                if not ctl or ctl.get("status") != "paired":
                    status = "missing_uninstrumented_control"
                else:
                    evaluation.append((target, ctl["control_run_id"]))
                    runs[name]["control"] = ctl["control_run_id"]
                    if not ctl["same_output_ids"] and status == "paired":
                        status = "different_output_tokens"
                    control = ctl["control"]
                    if (
                        control["endpoint"] != "client"
                        or control["failed_count"]
                        or control["completed_count"] != r["requests"]
                    ):
                        raise ValueError("incomplete or non-client control score")
                    controls[name] = {
                        k: control[k]
                        for k in (
                            f"p{quantile}_ttft_ns",
                            f"p{quantile}_tpot_ns",
                            "output_tok_s_per_allocated_gpu",
                        )
                    }
                sequences.append(
                    {key: v["output_digest"] for key, v in r["observed_request_pairs"][arm].items()}
                )
                for (mode, m, b), prices in predictions.items():
                    if mode in data:
                        prices[name] = data[mode][m]["branches"][b]
            tested = set(evaluation)
            if len(tested) != len(evaluation) or tested & (all_eval | all_train | train) or train & all_eval:
                raise ValueError("test, control or holdout reused across evaluation or training")
            all_train.update(train)
            all_eval.update(tested)
        if status == "paired" and any(s != sequences[0] for s in sequences):
            status = "different_output_tokens"
        decisions = legacy = change = None
        if status == "paired":
            decisions, legacy = (
                evaluate_branches(mode, predictions, controls, quantile, ttft_ms, tpot_ms)
                for mode in ("cost_models", "legacy_cost_models")
            )
            if decisions and legacy:
                change = {
                    m: {
                        b: (
                            decisions[m][b]["loss_pct"] - legacy[m][b]["loss_pct"]
                            if decisions[m][b]["loss_pct"] is not None
                            else None
                        )
                        for b in BRANCHES
                    }
                    for m in MODELS
                }
        real = comparison["hardware_run_performed"]
        sessions.append(
            {
                "status": status,
                "runs": runs,
                "control_endpoints": controls,
                "runtime_differences": comparison["runtime_differences"],
                "observed_decisions": decisions if real else None,
                "fixture_decisions": decisions if not real else None,
                "observed_legacy_decisions": legacy if real else None,
                "fixture_legacy_decisions": legacy if not real else None,
                "observed_loss_change_pp": change if real else None,
                "fixture_loss_change_pp": change if not real else None,
            }
        )
    means = None
    if all(s["observed_decisions"] is not None for s in sessions):
        means = {}
        for m in MODELS:
            means[m] = {}
            for b in BRANCHES:
                losses = [s["observed_decisions"][m][b]["loss_pct"] for s in sessions]
                means[m][b] = mean(losses) if all(v is not None for v in losses) else None
    return {
        "schema": 1,
        "source_kind": reference["source_kind"],
        "hardware_run_performed": reference["hardware_run_performed"],
        "cohort_sha256": reference["cohort_sha256"],
        "quantile": quantile,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "objective": "maximum output tokens/s/allocated GPU subject to both run-level latency limits",
        "predicted_endpoint": "virtual_engine_zero_delivery",
        "observation_endpoint": "uninstrumented_http_client",
        "sessions": sessions,
        "mean_observed_loss_pct": means,
    }
