# Running experiments

Use `scripts/run.sh` (or `python -m experiments`) for discovery, planning, execution, status, and resume.
Paths inside configs and relative command arguments resolve from the repository root.

```bash
./scripts/run.sh list                  # templates, archived studies, suites, sweeps
./scripts/run.sh list --templates      # reusable templates only
./scripts/run.sh plan multiseed --gpus 0
./scripts/run.sh run multiseed --config configs/ar/h3_ar_scratch.json --seeds 42,43,44 --gpus 0
./scripts/run.sh status results/runs/<batch>
./scripts/run.sh resume results/runs/<batch> --gpus 0
```

## Directory layout (`experiments/specs/`)

| Subdirectory | Purpose |
|---|---|
| [`templates/`](templates/) | Canonical, parameterized experiment archetypes — pass `--config`, `--set KEY=VALUE`, `--seeds`, and `--data` to rerun any pattern on a new model, loop, LR, or corpus without copy-pasting JSON files. |
| [`bases/`](bases/) | Shared base training configs referenced via `configs/experiments/bases/...`. |
| [`studies/`](studies/) | Frozen historical dated study specs (`2026*.json`), protocol notes (`2026*.md`), and `weekend_20261009/` queues preserved for provenance. |

## Reusable templates (`templates/`)

| Template | Default trials | Purpose | Typical overrides |
|---|---:|---|---|
| `multiseed` | 3 | Train one model across replicate seeds (`s42–s44`) | `--config`, `--set target_region=h1`, `--seeds 42,43,44,45,46` |
| `dropout_ablation` | 4 | Partner-trained `context_dropout` `0.0` vs `0.5`, evaluated with + without partner | `--config configs/s2s/h3_s2s_esm2_lc.json`, `--set learning_rate=3e-5`, `--seeds 44,45` |
| `no_partner_baseline` | 2 | Heavy-only control trained without partner chain, fixed partner-present judge | `--config`, `--set learning_rate=...`, `--seeds 42,43` |
| `lr_screen` | 4 | Learning-rate screen (`1e-5, 3e-5, 1e-4, 3e-4`) | `--config`, `--set model_type=...`, `--seeds 42,43` |
| `capacity_scan` | 6 | Width/depth ladder `M` (`d=256, L=6`), `L` (`d=384, L=6`), `XL` (`d=512, L=8`) | `--config configs/ar/h3_ar_scratch.json` or `configs/s2s/h3_s2s_scratch.json` *(S2S auto-splits `num_layers` evenly into enc + dec)* |
| `repeat_determinism` | 1 | Fixed-seed repeat run (`s42`) for run-to-run nondeterminism audits | `--config`, `--seeds 42`, launch twice with distinct `--output` |
| `three_method_compare` | 3 | Matched length-free MLM vs AR vs S2S scratch comparison | `--set target_region=h1`, `--seeds 42,43,44`, `--data ...` |

### Parameterizing templates from the CLI

Every override is resolved **before** `plan.json` is frozen, preserving full reproducibility, deduplication fingerprints, `status`, and `resume`:

- `--config PATH` — swap `base_config` on any single-backbone template/spec (rejected on multi-backbone specs like `three_method_compare`).
- `--set KEY=VALUE` — repeatable typed override merged into shared `overrides` (JSON-parsed for numbers/booleans/`null`, strings kept as-is).
- `--seeds 42,43,44` — replace/expand the seed axis across all unique non-seed settings (sets both `seed` and `data_seed`).
- `--data PATH` — relocate the dataset JSON.

Merge order is **base config → spec overrides → CLI `--set` overrides → trial overrides**.

```bash
# 1. Rerun context_dropout on S2S ESM-2 at lr=3e-5 on seeds 44 and 45:
./scripts/run.sh plan dropout_ablation \
    --config configs/s2s/h3_s2s_esm2_lc.json \
    --set learning_rate=3e-5 --set warmup_ratio=0.06 --set weight_decay=0.01 \
    --seeds 44,45 --gpus 0

# 2. Rerun multiseed on AR scratch for CDR-H1:
./scripts/run.sh run multiseed \
    --config configs/ar/h3_ar_scratch.json \
    --set target_region=h1 --seeds 42,43,44 --gpus 0

# 3. Rerun the capacity scan on S2S scratch (auto-splits layers into 3+3, 3+3, 4+4):
./scripts/run.sh plan capacity_scan \
    --config configs/s2s/h3_s2s_scratch.json --seeds 42,43 --gpus 0,1

# 4. Rerun matched MLM / AR / S2S comparison across 3 seeds on another corpus:
./scripts/run.sh plan three_method_compare \
    --seeds 42,43,44 --data data/processed/processed_oas_multi.json --gpus 0
```

## Archived dated studies (`studies/`)

Completion status belongs in [RESULTS.md](../../docs/RESULTS.md) and each batch's `runs.tsv`. All historical studies remain runnable/inspectable by name or explicit path under [`studies/`](studies/):

| Name | Runs | Purpose | Recipe / notes |
|---|---:|---|---|
| `mlm_no_partner_controls` | 2 | Scratch MLM no-partner controls, seeds 42/43 | [spec](studies/20261007_mlm_no_partner_controls.json), [protocol](studies/20261007_mlm_context.md) |
| `mlm_esm2_no_partner_controls` | 2 | MLM ESM-2 35M length-free no-partner controls, seeds 42/43 | [spec](studies/20261021_mlm_esm2_no_partner_controls.json), [protocol](studies/20261021_mlm_esm2_no_partner_controls.md) |
| `iglm_zeroshot` | 2 | IgLM-S and IgLM zero-shot (`do_train: false`) | [spec](studies/20261102_iglm_zeroshot.json), [protocol](studies/20261102_iglm_adaptation.md) |
| `iglm_s_finetune` | 4 | IgLM-S fine-tuned on OAS4 H3, lr 1e-5/3e-5/1e-4/3e-4, seed 42 | [spec](studies/20261102_iglm_s_finetune.json), [protocol](studies/20261102_iglm_adaptation.md) |
| `iglm_controls` | 4 | Random-init IgLM-S (3 LRs) + size-matched scratch AR | [spec](studies/20261102_iglm_controls.json), [protocol](studies/20261102_iglm_adaptation.md) |
| `iglm_l_finetune` | 2 | IgLM (12.9M) fine-tuned, lr 1e-5/3e-5 | [spec](studies/20261102_iglm_l_finetune.json), [audit](../../results/reviews/20261106-iglm-large.md) |
| `iglm_s_multiseed` | 8 | IgLM-S + random-init 3-seed confirmation (`s42–s44`) | [spec](studies/20261126_iglm_s_multiseed.json) |
| `mlm_dropout_screen` | 4 | Scratch MLM dropout 0/0.5, seeds 42/43, both contexts | [spec](studies/20261007_mlm_dropout_screen.json), [protocol](studies/20261007_mlm_context.md) |
| `esm2_dropout_confirmation` | 4 | S2S ESM-2 dropout 0/0.5, seeds 44/45 | [spec](studies/20261006_esm2_dropout_confirmation.json), [protocol](studies/20261006_h3_followup.md) |
| `no_partner_controls` | 6 | AR / scratch S2S / ESM-2 S2S no-partner controls, seeds 42/43 | [spec](studies/20261006_no_partner_controls.json), [review](../../results/reviews/20261007-no-partner-controls.md) |
| `context_dropout` | 12 | September AR/S2S screen, both contexts | [spec](studies/20260915_context_dropout.json), [protocol](studies/20260915_context_dropout.md) |
| `igbert_diagnostic` | 3 | S2S IgBert trainable/frozen/lower-LR diagnostic | [spec](studies/20260914_igbert_diagnostic.json), [details](studies/20260915_context_dropout.md) |

## Sweeps, suites, and benchmark forwarding

- **Sweeps:** `./scripts/run.sh plan sweep:lr --config configs/s2s/h3_s2s_scratch.json --grid lr=1e-4,3e-4 --grid seed=42,43 --gpus 0,1` (dimensions: `lr`, `warmup`, `weight_decay`, `epochs`, `hidden`, `layers`, `loss`, `core_w`, `anchor_w`, `seed`).
- **Suites:** Built-in groups such as `compare`, `mlm_heavy`, `ar_heavy`, `s2s_plm` (`run.sh list`).
- **Benchmarking:** `./scripts/run.sh benchmark plan|smoke|run|status|resume` forwards to [benchmark/](../../benchmark/README.md).
- **Provenance & resume:** `plan` creates no files; `resume` validates frozen `plan.json` source/data/trial hashes and skips completed trials. Named commands reject stale legacy environment variables (`SEED`, `LRS`, `DRY_RUN`, `EXPERIMENT_DIR`, etc.).
