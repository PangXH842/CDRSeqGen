# Experiment Templates (`configs/templates/`)

Use `experiments/run.sh` (or `python -m experiments`) for discovery, planning, execution, status, and resume.
Paths inside configs and relative command arguments resolve from the repository root.

```bash
./experiments/run.sh list                  # templates, suites, sweeps
./experiments/run.sh list --templates      # reusable templates only
./experiments/run.sh plan multiseed --gpus 0
./experiments/run.sh run multiseed --config configs/ar/scratch.json --seeds 42,43,44 --gpus 0
./experiments/run.sh status results/runs/<batch>
./experiments/run.sh resume results/runs/<batch> --gpus 0
```

## Reusable templates

| Template | Default trials | Purpose | Typical overrides |
|---|---:|---|---|
| `multiseed` | 3 | Train one model across replicate seeds (`s42–s44`) | `--config`, `--set target_region=h1`, `--seeds 42,43,44,45,46` |
| `dropout_ablation` | 4 | Partner-trained `context_dropout` `0.0` vs `0.5`, evaluated with + without partner | `--config configs/s2s/esm2.json`, `--set learning_rate=3e-5`, `--seeds 44,45` |
| `no_partner_baseline` | 2 | Heavy-only control trained without partner chain, fixed partner-present judge | `--config`, `--set learning_rate=...`, `--seeds 42,43` |
| `lr_screen` | 4 | Learning-rate screen (`1e-5, 3e-5, 1e-4, 3e-4`) | `--config`, `--set model_type=...`, `--seeds 42,43` |
| `capacity_scan` | 6 | Width/depth ladder `M` (`d=256, L=6`), `L` (`d=384, L=6`), `XL` (`d=512, L=8`) | `--config configs/ar/scratch.json` or `configs/s2s/scratch.json` *(S2S auto-splits `num_layers` evenly into enc + dec)* |
| `repeat_determinism` | 1 | Fixed-seed repeat run (`s42`) for run-to-run nondeterminism audits | `--config`, `--seeds 42`, launch twice with distinct `--output` |
| `three_method_compare` | 3 | Matched length-free MLM vs AR vs S2S scratch comparison | `--set target_region=h1`, `--seeds 42,43,44`, `--data ...` |

Historical dated campaign specs and protocol notes are archived locally outside Git under `local/studies/` (runnable directly by explicit path via `./experiments/run.sh plan local/studies/<file>.json`).

### Parameterizing templates from the CLI

Every override is resolved **before** `plan.json` is frozen, preserving full reproducibility, deduplication fingerprints, `status`, and `resume`:

- `--config PATH` — swap `base_config` on any single-backbone template/spec (rejected on multi-backbone specs like `three_method_compare`).
- `--set KEY=VALUE` — repeatable typed override merged into shared `overrides` (JSON-parsed for numbers/booleans/`null`, strings kept as-is).
- `--seeds 42,43,44` — replace/expand the seed axis across all unique non-seed settings (sets both `seed` and `data_seed`).
- `--data PATH` — relocate the dataset JSON.

Merge order is **base config → spec overrides → CLI `--set` overrides → trial overrides**.

```bash
# 1. Rerun context_dropout on S2S ESM-2 at lr=3e-5 on seeds 44 and 45:
./experiments/run.sh plan dropout_ablation \
    --config configs/s2s/esm2.json \
    --set learning_rate=3e-5 --set warmup_ratio=0.06 --set weight_decay=0.01 \
    --seeds 44,45 --gpus 0

# 2. Rerun multiseed on AR scratch for CDR-H1:
./experiments/run.sh run multiseed \
    --config configs/ar/scratch.json \
    --set target_region=h1 --seeds 42,43,44 --gpus 0

# 3. Rerun the capacity scan on S2S scratch (auto-splits layers into 3+3, 3+3, 4+4):
./experiments/run.sh plan capacity_scan \
    --config configs/s2s/scratch.json --seeds 42,43 --gpus 0,1

# 4. Rerun matched MLM / AR / S2S comparison across 3 seeds on another corpus:
./experiments/run.sh plan three_method_compare \
    --seeds 42,43,44 --data data/processed/processed_oas_multi.json --gpus 0
```

## Reproducing paper studies from templates

All completed paper studies can be reproduced cleanly from `configs/templates/` (see [docs/REPRODUCE.md](../../docs/REPRODUCE.md) for the complete sequence):

| Study | Template reproduction command |
|---|---|
| MLM no-partner controls (`s42–s43`) | `./experiments/run.sh run no_partner_baseline --seeds 42,43 --gpus 0` |
| MLM ESM-2 35M controls (`s42–s43`) | `./experiments/run.sh run no_partner_baseline --config configs/mlm/esm2.json --seeds 42,43 --gpus 0` |
| 7-seed scratch MLM / AR / S2S | `./experiments/run.sh run multiseed --config configs/<mlm\|ar\|s2s>/scratch.json --seeds 42,43,44,45,46,47,48 --gpus 0` |
| Capacity scan (`M/L/XL`, `s42–s43`) | `./experiments/run.sh run capacity_scan --config configs/<mlm\|ar\|s2s>/scratch.json --seeds 42,43 --gpus 0` |
| Context-dropout screen (`d=0` vs `0.5`) | `./experiments/run.sh run dropout_ablation --config configs/s2s/esm2.json --seeds 42,43,44,45 --gpus 0` |
| IgLM-S LR screen / 3-seed adaptation | `./experiments/run.sh run lr_screen --config configs/ar/iglm.json --set model_type=iglm:/path/to/IgLM-S --seeds 42,43,44 --gpus 0` |
| Same-seed determinism repeats (`s42`) | `./experiments/run.sh run repeat_determinism --config configs/<mlm\|ar\|s2s>/scratch.json --seeds 42 --output results/runs/rep1 --gpus 0` |

## IgLM utilities (`experiments/tools/iglm.py`)

```bash
python experiments/tools/iglm.py make-randinit --output results/controls/iglm_s_random_init --seed 0
python experiments/tools/iglm.py replay --batch results/benchmark/oas4_h3_length_free_20261007 --device cuda
```

## Sweeps, suites, and benchmark forwarding

- **Sweeps:** `./experiments/run.sh plan sweep:lr --config configs/s2s/scratch.json --grid lr=1e-4,3e-4 --grid seed=42,43 --gpus 0,1` (dimensions: `lr`, `warmup`, `weight_decay`, `epochs`, `hidden`, `layers`, `loss`, `core_w`, `anchor_w`, `seed`).
- **Suites:** Built-in groups such as `compare`, `mlm_heavy`, `ar_heavy`, `s2s_plm` (`run.sh list`).
- **Benchmarking:** `./experiments/benchmark.sh plan|smoke|run|status|resume` runs the benchmark harness ([benchmark/README.md](../../benchmark/README.md)).
- **Provenance & resume:** `plan` creates no files; `resume` validates frozen `plan.json` source/data/trial hashes and skips completed trials. Named commands reject stale legacy environment variables (`SEED`, `LRS`, `DRY_RUN`, `EXPERIMENT_DIR`, etc.).
