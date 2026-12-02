"""Subprocess entry point. The caller sets cwd and PYTHONPATH to the pinned checkout."""

from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys

from evaluation.serving.experiments.experiment_manifest import load_experiment_manifest
from evaluation.serving.experiments.experiment_plan import materialize_cpu_simulation_plan


def main():
    raw, cap, workload = sys.argv[1:]
    root = Path.cwd()
    manifest = root / "configs/evaluation/experiments/cpu_qwen3_conformance_example.json"
    cell = load_experiment_manifest(manifest, project_root=root).cells[0]
    opts = dict(cell.options)
    opts.update({"max-requests": int(cap), "workload": workload})
    if os.environ.get("UNI3SIM_PRO_FABRIC_CONFIG"):
        opts.update({"prefill-tp-size":2,"hardware-config":"configs/hardware/nvidia_h200.yaml"})
    opts.pop("interactive-report", None)
    plan = materialize_cpu_simulation_plan(replace(cell, options=opts), Path(raw))
    subprocess.run(plan["command"], check=True)


if __name__ == "__main__":
    main()
