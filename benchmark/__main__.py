"""CLI entry point for the benchmark harness: `python -m benchmark ...` (or `./experiments/benchmark.sh ...`).

Dispatches `plan | smoke | run | resume | status | recipe` to `benchmark/run.py`,
and analysis subcommands (`followup`, `variability`, `extend`, `leakage`, `developability`,
`gapped_leakage`) to their modules under `benchmark/analysis/`.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_TOOLS = {
    'followup': 'benchmark/analysis/followup.py',
    'variability': 'benchmark/analysis/variability.py',
    'extend': 'benchmark/analysis/extend.py',
    'leakage': 'benchmark/analysis/leakage.py',
    'developability': 'benchmark/analysis/developability.py',
    'gapped_leakage': 'benchmark/analysis/gapped_leakage.py',
}


def main(argv=None):
    """Dispatch `python -m benchmark ...` to `benchmark/run.py` or a `benchmark/analysis/` tool."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    tool = arguments[0] if arguments and arguments[0] in ANALYSIS_TOOLS else None
    script = ANALYSIS_TOOLS[tool] if tool else 'benchmark/run.py'
    rest = arguments[1:] if tool else arguments
    os.execv(sys.executable, [sys.executable, script, *rest])


if __name__ == '__main__':
    raise SystemExit(main())
