"""Arithmetic attribution of the prior TP8 regression using archived paired sessions."""

import json
from pathlib import Path
from zipfile import ZipFile

from uni3sim_pro.perturbation import contributions, digest, need
from uni3sim_pro.tp8_fit import read


def report():
    root = Path(__file__).resolve().parents[1] / "evidence" / "tp8-calibration"
    models = {}
    for model in ("ds41", "qwen4"):
        arms = {}
        with ZipFile(root / model / "raw.zip") as z:

            def original(name, model=model, z=z):
                return json.loads(z.read(model + "/" + name + ".json"))

            original_report = original("report")
            need(
                digest(original_report) == digest(read(root / model / "report.json")),
                "archive differs",
            )
            for arm, e in original_report["evaluation"].items():
                fitted = original("fit-" + arm)
                stages = {
                    s: original(f"{s}-{arm}/comparison")["scores"]
                    for s in ("train", "holdout")
                }
                metrics = {}
                for k, row in e["control"]["inferencex"].items():
                    need(
                        stages["holdout"]["control"]["inferencex"][k] == row["actual"],
                        "heldout target differs",
                    )
                    metrics[k] = {
                        "actual": {
                            s: {
                                level: src[level]["inferencex"][k]
                                for level in ("observed", "control")
                            }
                            for s, src in stages.items()
                        },
                        "signed_errors": row["signed_error"],
                        "attribution": contributions(row["signed_error"]),
                    }
                arms[arm] = {
                    "metrics": metrics,
                    "training_lag_ns": fitted["parameters"]["admission_lag_ns"],
                    "gpu_time_scale": fitted["fit"]["gpu_time_scale"],
                    "step_launch_ns": fitted["parameters"]["rates"]["step_launch_ns"],
                    "prices_used": fitted["fit"]["messages"]["usable_group_samples"],
                    "fixed_mae_ns": {v: s["mae_ns"] for v, s in e["observed"].items()},
                }
        models[model] = arms
    return {
        "commit": "c03143f6818ce9aff153c07259b7b899f237f994",
        "models": models,
        "interpretation": "arithmetic decomposition of change in absolute error in the simulator; CPU fixture with asymmetric worker processes",
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
