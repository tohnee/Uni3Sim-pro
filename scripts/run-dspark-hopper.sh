#!/usr/bin/env bash
# Submit two single-node allocations; project, plan and output must be on shared storage.
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
  echo "Usage: bash scripts/run-dspark-hopper.sh NEW_DIRECTORY [ARRIVAL_PLAN]" >&2
  exit 2
fi
: "${H20_QUEUE:?set H20_QUEUE to the H20 Slurm partition}"
: "${H100_QUEUE:?set H100_QUEUE to the H100 Slurm partition}"
project="$(cd "$(dirname "$0")/.." && pwd)"
plan="${2:-$project/config/dspark-phasecal-arrivals.json}"
mkdir -p "$(dirname "$1")"
mkdir "$1"
out="$(cd "$1" && pwd)"
cp "$plan" "$out/arrivals.json"
cd "$project"
for sku in h20-sxm-141gb h100-sxm-80gb; do
  queue="$H20_QUEUE"
  if [[ "$sku" == h100-sxm-80gb ]]; then queue="$H100_QUEUE"; fi
  sbatch --wait --nodes=1 --ntasks=1 --gpus=8 --exclusive --mem=0 --partition="$queue" \
    --output="$out/$sku-%j.log" --chdir="$project" scripts/dspark-phasecal.slurm "$sku" "$out/$sku" "$out/arrivals.json"
done
exec "${SIM_PYTHON:-$project/.venv/bin/python}" -m uni3sim_pro.phasecal_boards \
  --h20 "$out/h20-sxm-141gb/diagnosis.json" --h100 "$out/h100-sxm-80gb/diagnosis.json" --out "$out/boards.json"
