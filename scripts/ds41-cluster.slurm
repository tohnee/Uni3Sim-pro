#!/usr/bin/env bash
#SBATCH --job-name=uni3-ds41
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
set -euo pipefail
if (( $# < 4 )); then
  echo 'Usage: sbatch --gpus=4|8 scripts/ds41-cluster.slurm plan|cpu|micro|serve SKU TP OUT [options]' >&2
  exit 2
fi
action="$1"
sku="$2"
tp="$3"
out="$4"
shift 4
cd "${UNI3SIM_PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec "${DS41_PYTHON:-python3.11}" -m uni3sim_pro.ds41_probe "$action" --target "$sku" --tp "$tp" --out "$out" "$@"
