"""Retrospective free replay of four ablations of frozen Qwen4 light parameters."""

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from scripts.tp8_perturbation import ROOT, checksum, end_inventory, read, rounds, unseal
from uni3sim_pro.perturbation import compact, contributions, need, phase
from uni3sim_pro.tp8_fit import _simulate

MODES = ("baseline", "lag_only", "cost_only", "calibrated")
SOURCE = ROOT / "evidence/tp8-perturbation/qwen4"


def session(d, params, expected):
    predictions = {}
    times = {}
    first_issue = min(r["at_ns"] for r in d["w"]["requests"])
    outputs = sum(len(r["output_ids"]) for r in d["w"]["requests"])
    for mode in MODES:
        p = _simulate(d, params, d["w"], False, mode)["free"]
        predictions[mode] = compact(p["scores"])
        ss = p["steps"]
        busy = sum(s["cost_ns"] for s in ss)
        times[mode] = {
            "batches": len(ss),
            "work_ns": busy,
            "initial_wait_ns": ss[0]["start_ns"] - first_issue,
            "between_batches_idle_ns": ss[-1]["end_ns"] - ss[0]["start_ns"] - busy,
            "last_step_ns": ss[-1]["end_ns"],
            "window_ns": round(
                outputs * 1e9 / p["scores"]["inferencex"]["output_tok_s"]
            ),
        }
    metrics = {}
    for name, actual in compact(d["scores"]).items():
        metrics[name] = {}
        for metric, value in actual.items():
            pred = {k: p[name][metric] for k, p in predictions.items()}
            row = expected[name][metric]
            need(
                row["actual"] == value
                and row["predicted"]["baseline"] == pred["baseline"]
                and row["predicted"]["light"] == pred["calibrated"],
                "endpoint changed",
            )
            err = {k: v - value for k, v in pred.items()}
            metrics[name][metric] = {
                "actual": value,
                "predicted": pred,
                "signed_error": err,
                "attribution": contributions(err),
            }
    return {
        "session_id": d["sid"],
        "admission_upper_bound_ns": {
            r["id"]: r["infx_first_choice_ns"] - r["issue_ns"]
            for r in d["client"]["client_trace"]["requests"]
        },
        "first_issue_ns": first_issue,
        "outputs": outputs,
        "actual_window_ns": round(
            outputs * 1e9 / d["scores"]["inferencex"]["output_tok_s"]
        ),
        "times": times,
        "metrics": metrics,
    }


def report():
    sha = checksum(SOURCE / "raw.zip")
    need((SOURCE / "raw.zip.sha256").read_text().split()[0] == sha, "archive changed")
    with tempfile.TemporaryDirectory() as t, ZipFile(SOURCE / "raw.zip") as z:
        z.extractall(t)
        spec = read(Path(t) / "pipeline.json")
        d = Path(t) / "qwen4"
        index = read(d / "result-index.json")
        need(index == end_inventory(d, spec), "heldout changed")
        frozen = unseal(d, spec, index["freeze_sha256"])
        params = frozen["models"]["light"]["parameters"]
        ref = read(SOURCE / "report.json")
        need(
            ref == read(d / "report.json")
            and ref["artifact_sha256"] == frozen["sha256"],
            "reference changed",
        )
        trials, identity = phase(rounds(d, spec, "holdout"))
        need(identity == ref["holdout"], "identity changed")
        return {
            "raw_sha256": sha,
            "artifact_sha256": frozen["sha256"],
            "hardware_run_performed": ref["hardware_run_performed"],
            "holdout_refitted": False,
            "lag_ns": params["admission_lag_ns"],
            "sessions": [
                session(trial["none"], params, prev["none"]["errors"])
                for trial, prev in zip(trials, ref["sessions"], strict=True)
            ],
        }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
