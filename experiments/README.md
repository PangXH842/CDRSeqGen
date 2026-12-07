# experiments/

Everything for configuring and running experiments, in one place. Run it from the repository root:

```bash
python -m experiments list
python -m experiments plan no_partner_baseline --gpus 0
python -m experiments run no_partner_baseline --gpus 0
python -m experiments status results/runs/<batch>
python -m experiments resume results/runs/<batch> --gpus 0
python -m experiments 0,1 compare                 # legacy forms: <gpus> [suite ...] | sweep ... | spec FILE
python -m experiments benchmark followup plan     # forwarded to the benchmark tools
```

The first argument picks the interface, exactly as `experiments/run.sh` does. Recipe, suite and sweep usage
is described in [configs/templates/README.md](../configs/templates/README.md).

## Layout

| Path | What it holds |
|---|---|
| `run.sh` | Shell launcher: activates `cdrprj` (if present) and runs `python -m experiments "$@"` |
| `__main__.py` | The entry point: named commands, legacy commands, `benchmark` forwarding |
| `core.py` | Fingerprints, source identity, completion checks, frozen-plan reading, batch status |
| `spec.py` | Suites, sweep presets and spec files expanded into trials; the corpus gate |
| `plan.py` | Trials into a frozen plan; the re-check before a resume |
| `execute.py` | Lock, GPU shards, journal, resume, then the report |
| `report.py` | Tables and plots after a batch |
| `recipes.py` | Named recipes, plan display, refusal of hidden legacy overrides |
| `tools/` | `iglm.py` (`replay`, `make-randinit`) |

All training configs and multi-trial experiment templates live under `configs/`: canonical per-backbone
configs in `configs/{mlm,ar,s2s}/`, and parameterized multi-trial templates in `configs/templates/`.

## Provenance & notes

- `experiments/run.sh` activates the `cdrprj` environment (when present) and runs `python -m experiments "$@"`.
- `experiments/` is outside `cdrseqgen/`'s `source_identity()` hash (which hashes `.py` files under `cdrseqgen/`),
  so runner maintenance does not invalidate frozen training plans.
- `unit_tests/` imports from `experiments.core`, `.spec`, `.plan`, and `.recipes`; `test_runner.py` exercises the
  full CLI planner, dataset gate, GPU sharding, journal, and resume contracts in an isolated temporary workspace.
