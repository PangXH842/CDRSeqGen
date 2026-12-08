#!/usr/bin/env bash
# Launcher for the matched benchmark harness and analysis tools: python -m benchmark.
#   ./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_length_free.json --stage smoke
#   ./experiments/benchmark.sh smoke --gpu 0
#   ./experiments/benchmark.sh run --gpu 0
#   ./experiments/benchmark.sh status results/benchmark/<batch>
#   ./experiments/benchmark.sh resume results/benchmark/<batch> --gpu 0
#   ./experiments/benchmark.sh followup plan | run --gpu 0
#   ./experiments/benchmark.sh extend plan --added results/benchmark/<batch>
#   ./experiments/benchmark.sh variability run [--references results/benchmark/<retrieval>]
#   ./experiments/benchmark.sh leakage plan | run --output results/benchmark/<audit>
#   ./experiments/benchmark.sh developability --batch results/benchmark/<batch>
#   ./experiments/benchmark.sh gapped_leakage --manifest <manifest.json> --data <corpus.json>
# See benchmark/README.md for full protocols and adapter contracts.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" && -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate cdrprj
fi
exec "${PYTHON:-python}" -m benchmark "$@"
