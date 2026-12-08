#!/usr/bin/env bash
# Launcher for training experiments (cdrseqgen/ workflow): python -m experiments.
#   ./experiments/run.sh list [--templates]
#   ./experiments/run.sh plan no_partner_baseline --gpus 0
#   ./experiments/run.sh run no_partner_baseline --gpus 0
#   ./experiments/run.sh status results/runs/<batch>
#   ./experiments/run.sh resume results/runs/<batch> --gpus 0
# For cross-model benchmarking and analysis audits, use ./experiments/benchmark.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" && -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate cdrprj
fi
exec "${PYTHON:-python}" -m experiments "$@"
