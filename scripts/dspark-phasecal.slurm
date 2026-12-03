#!/usr/bin/env bash
#SBATCH --job-name=uni3-dspark-phasecal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
set -euo pipefail
if (( $# != 3 )); then
  echo "Usage: sbatch --gpus=8 scripts/dspark-phasecal.slurm SKU NEW_DIRECTORY ARRIVAL_PLAN" >&2
  exit 2
fi
sku="$1"
out="$2"
plan="$3"
case "$sku" in h20-sxm-141gb|h100-sxm-80gb) ;; *) echo "unknown Hopper SKU" >&2; exit 2;; esac
cd "${UNI3SIM_PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
cp "$plan" "$out/arrivals.json"
export UNI3SIM_PHASECAL=1
for fold in train holdout; do
  reverse=0
  if [[ "$fold" == holdout ]]; then reverse=1; fi
  DSPARK_REVERSE_ORDER="$reverse" bash scripts/dspark-paired.slurm "$sku" 8 "$out/$fold" 5 \
    --engram-placement host --max-len 4096 --budget 512 --cap 4 --plan "$out/arrivals.json"
  for arm in off on; do
    session="$out/$fold/$arm-observed"
    "${SIM_PYTHON:-$PWD/.venv/bin/python}" -m uni3sim_pro.dspark_timeline --session "$session" --out "$session/timeline.json"
  done
done
exec "${SIM_PYTHON:-$PWD/.venv/bin/python}" -m uni3sim_pro.dspark_diagnosis \
  --train "$out/train" --holdout "$out/holdout" --out "$out/diagnosis.json"
