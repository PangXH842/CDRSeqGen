# experiments/

Everything for configuring and running experiments, in one place. Run it from the repository root:

```bash
./experiments/run.sh list
./experiments/run.sh plan no_partner_baseline --gpus 0
./experiments/run.sh run no_partner_baseline --gpus 0
./experiments/run.sh status results/runs/<batch>
./experiments/run.sh resume results/runs/<batch> --gpus 0
./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_length_free.json --stage smoke
```

`experiments/run.sh` activates `cdrprj` (when present) and calls `python -m experiments "$@"` for
training experiments (`cdrseqgen/`), while `experiments/benchmark.sh` calls `python -m benchmark "$@"`
for cross-model benchmarking and audits (`benchmark/`). Recipe, suite, and sweep usage is described in
[configs/templates/README.md](../configs/templates/README.md).

## Layout

| Path | What it holds |
|---|---|
| `run.sh` | Training-experiment launcher: activates `cdrprj` and runs `python -m experiments "$@"` |
| `benchmark.sh` | Benchmark launcher: activates `cdrprj` and runs `python -m benchmark "$@"` |
| `__main__.py` | Thin `python -m experiments` entry stub forwarding to `cli.main` |
| `cli.py` | Training-experiment CLI (`list \| plan \| run \| status \| resume`), override parsers, display |
| `core.py` | Fingerprints, source identity, completion checks, frozen-plan reading, batch status |
| `catalog.py` | Built-in training suites, sweep presets, and grid dimensions |
| `spec.py` | Trial expansion for suites, spec files, and sweep grids |
| `plan.py` | Corpus validation gate, plan freezing, and pre-resume verification |
| `execute.py` | Lock, GPU shards, journal, resume, and post-batch tables/plots |
| `tools/` | `iglm.py` (`replay`, `make-randinit`) |

All training configs and multi-trial experiment templates live under `configs/`: canonical per-backbone
configs in `configs/{mlm,ar,s2s}/`, and parameterized multi-trial templates in `configs/templates/`.

## Provenance & notes

- `experiments/` is outside `source_identity()` (which hashes `cdrseqgen/**/*.py` and root `train.py`),
  so runner maintenance does not invalidate frozen training plans.
- `unit_tests/` imports from `experiments.core`, `.catalog`, `.spec`, `.plan`, and `.cli`; `test_runner.py` exercises the
  full CLI planner, dataset gate, GPU sharding, journal, and resume contracts in an isolated temporary workspace.
