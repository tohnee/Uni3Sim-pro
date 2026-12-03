#!/usr/bin/env bash
#SBATCH --job-name=uni3-dspark-pair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
set -euo pipefail
if (( $# < 4 )); then
  echo 'Usage: sbatch --gpus=N scripts/dspark-paired.slurm SKU N NEW_DIRECTORY DRAFT_WIDTH [session options]' >&2
  exit 2
fi
sku="$1"
tp="$2"
out="$3"
width="$4"
shift 4
case "$width" in 1|2|3|4|5) ;; *) echo 'Draft width must be 1..5' >&2; exit 2;; esac
cd "${UNI3SIM_PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
arms=(off on)
modes=(observed control)
if [[ "${DSPARK_REVERSE_ORDER:-0}" == 1 ]]; then
  arms=(on off)
  modes=(control observed)
fi
for arm in "${arms[@]}"; do
  k="$width"
  if [[ "$arm" == off ]]; then k=0; fi
  for mode in "${modes[@]}"; do
    bash scripts/ds41-session.slurm "$mode" "$sku" "$tp" "$out/$arm-$mode" "$@" --dspark-k "$k"
  done
done
exec "${SIM_PYTHON:-$PWD/.venv/bin/python}" -m uni3sim_pro.dspark_pair \
  --off "$out/off-observed" --on "$out/on-observed" \
  --off-control "$out/off-control" --on-control "$out/on-control" --out "$out/comparison"
