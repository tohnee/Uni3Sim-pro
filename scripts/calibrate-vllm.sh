#!/usr/bin/env bash
# Run from a checkout or a Slurm allocation. The vLLM environment is separate from the CPU simulator.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/calibrate-vllm.sh {smoke|plan|capture|control|report|overhead} OUTPUT [options]" >&2
  exit 2
fi
action="$1"
result_path="$2"
shift 2
sim_python="${SIM_PYTHON:-$project_dir/.venv/bin/python}"
gpu_python="${VLLM_PYTHON:-$project_dir/.venv-vllm/bin/python}"
case "$action" in
  smoke) exec "$sim_python" -m uni3sim_pro calibration smoke --out "$result_path" "$@" ;;
  plan) "$sim_python" -m uni3sim_pro calibration plan "$@" > "$result_path" ;;
  capture|control) exec "$gpu_python" -m uni3sim_pro calibration "$action" --out "$result_path" "$@" ;;
  report) CUDA_VISIBLE_DEVICES="" exec "$gpu_python" -m uni3sim_pro calibration report --backend vllm --out "$result_path" "$@" ;;
  overhead) exec "$sim_python" -m uni3sim_pro calibration overhead --out "$result_path" "$@" ;;
  *) echo "Unknown calibration action: $action" >&2; exit 2 ;;
esac
