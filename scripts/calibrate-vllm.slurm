#!/usr/bin/env bash
#SBATCH --job-name=uni3-qwen4b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "Usage: sbatch scripts/calibrate-vllm.slurm {live|offload|smoke} NEW_OUTPUT_DIR" >&2
  exit 2
fi
mode="$1"
project_dir="${UNI3SIM_PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$project_dir"
case "$2" in
  /*) result_dir="$2" ;;
  *) result_dir="$PWD/$2" ;;
esac
run=(bash scripts/calibrate-vllm.sh)
case "$mode" in
  smoke) exec "${run[@]}" smoke "$result_dir" ;;
  live) config=(--kv resident); required=() ;;
  offload)
    config=(--kv cpu-offload --blocks 10 --cap 1 --workload config/qwen-vllm-eviction.json)
    required=(--require-copy D2H --require-copy H2D) ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$result_dir")"
mkdir "$result_dir"
"${run[@]}" control "$result_dir/control" "${config[@]}"
"${run[@]}" capture "$result_dir/training" "${config[@]}" ${required[@]+"${required[@]}"}
"${run[@]}" capture "$result_dir/evaluation" "${config[@]}" ${required[@]+"${required[@]}"}
"${run[@]}" report "$result_dir/report.json" --capture "$result_dir/evaluation/capture.json" \
    --train "$result_dir/training/capture.json" ${required[@]+"${required[@]}"}
"${run[@]}" overhead "$result_dir/observer-overhead.json" \
    --instrumented "$result_dir/evaluation" --control "$result_dir/control"
