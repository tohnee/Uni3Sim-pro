#!/usr/bin/env bash
#SBATCH --job-name=uni3-tp2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo 'Usage: bash / sbatch scripts/calibrate-tp2.slurm {plan|smoke|live} {h200|h20|h20-sxm-141gb|h100-sxm-80gb} NEW_OUTPUT [options]' >&2
  exit 2
fi
action="$1"
target="$2"
output="$3"
shift 3
project_dir="${UNI3SIM_PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$project_dir"
sim_python="${SIM_PYTHON:-$PWD/.venv/bin/python}"
gpu_python="${VLLM_PYTHON:-$PWD/.venv-vllm/bin/python}"
case "$action" in
  plan)
    mkdir -p "$(dirname "$output")"
    "$sim_python" -m uni3sim_pro tp2 plan --target "$target" "$@" |
      "$sim_python" -c 'import json,sys; from pathlib import Path; from scripts.measure_collectives import save_new; save_new(Path(sys.argv[1]),json.load(sys.stdin))' "$output" ;;
  smoke) exec "$sim_python" -m uni3sim_pro tp2 smoke --target "$target" --out "$output" "$@" ;;
  live) exec "$gpu_python" -m uni3sim_pro tp2 live --target "$target" --out "$output" "$@" ;;
  *) echo "Unknown mode $action" >&2; exit 2 ;;
esac
