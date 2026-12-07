#!/usr/bin/env bash
# One launcher for named experiments, legacy suite/sweep commands and the benchmark tools: python -m experiments.
#   ./experiments/run.sh list
#   ./experiments/run.sh plan no_partner_baseline --gpus 0
#   ./experiments/run.sh run no_partner_baseline --gpus 0
#   ./experiments/run.sh status results/runs/<batch>
#   ./experiments/run.sh resume results/runs/<batch> --gpus 0
#   ./experiments/run.sh benchmark plan --stage smoke
#   ./experiments/run.sh benchmark smoke --gpu 0
#   ./experiments/run.sh benchmark followup plan
#   ./experiments/run.sh benchmark followup run --gpu 0
#   ./experiments/run.sh benchmark extend plan --added results/benchmark/<batch of added externals>
#   ./experiments/run.sh benchmark variability run [--references results/benchmark/<retrieval batch>]
#   ./experiments/run.sh benchmark leakage plan
#   ./experiments/run.sh benchmark leakage run --output results/benchmark/<audit>
# The first argument picks the interface (experiments/__main__.py). See --help and experiments/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" && -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate cdrprj
fi
exec "${PYTHON:-python}" -m experiments "$@"
