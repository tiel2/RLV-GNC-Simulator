#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash reports/project4/reproduce.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
report_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
simulator_dir=$(cd -- "$report_dir/../../simulator" && pwd)
python_bin=${PROJECT4_PYTHON:-"$simulator_dir/.venv/bin/python"}
mkdir -p -- "$(dirname -- "$1")"
mkdir -- "$1"
output=$(cd -- "$1" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd -- "$simulator_dir"

"$python_bin" -m analysis.project4 inspect-reference data/project4/saocom1a_pdg_seed0.json \
  > "$output/reference_check.json"

for controller in baseline lqr mpc; do
  for scenario in nominal tvc_rate_limit inertia_mismatch; do
    "$python_bin" -m analysis.project4 run --controller "$controller" --case "$scenario" \
      --output "$output/fixed/$controller/$scenario"
  done
done

mkdir -- "$output/configs"
for name in baseline baseline_repeat lqr mpc; do
  controller=${name%_repeat}
  config="$output/configs/$name.json"
  printf '{"landing_controller":"%s","pdg_solver":"slsqp","record_landing_control":true}\n' \
    "$controller" > "$config"
  "$python_bin" -m analysis.project3 run --model 6dof --suite sensitivity --case nominal \
    --algorithm pdg --seed 0 --workers 1 --config-json "$config" --output "$output/online/$name"
done

"$python_bin" "$report_dir/generate_report_assets.py" --output "$output/results" \
  --baseline "$output/fixed/baseline" --designs "$output/fixed" --online "$output/online"
