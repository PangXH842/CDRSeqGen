# Reproducing Paper Results

[Back to README](../README.md) · [Environment](ENVIRONMENT.md) · [Experiment templates](../configs/templates/README.md) · [Benchmark harness](../benchmark/README.md)

This guide walks through reproducing the paper's held-out OAS4 CDR-H3 infilling benchmark (`n = 1,000` leakage-filtered test frameworks), context-dropout ablations, pretrained/IgLM controls, sequence developability audit, and exact gapped Levenshtein leakage audit from a fresh clone.

---

## 1. Environments & Verification

```bash
# Create the core (cdrprj) and external IgLM (iglm) environments
bash env.sh
bash requirements/verify_env.sh all

# Run the offline CPU unit test suite (no GPU or data download required)
conda run --no-capture-output -n cdrprj bash unit_tests/run.sh
conda activate cdrprj
```

Optional external **IgCraft** baseline: install upstream IgCraft in a separate conda environment (see [benchmark/recipes/README.md](../benchmark/recipes/README.md#running-external-igcraft)) and pass its interpreter via `--external-python igcraft=/path/to/igcraft/bin/python`.

---

## 2. Dataset Preprocessing (4-Donor Paired OAS, `152,727` Antibodies)

Download the paired human naive B-cell OAS donor CSVs into `data/raw/oas/` (or run `bash cdrseqgen/datasets/preprocess/download_oas_paired.sh`) and preprocess into the shared 14-region IMGT clustered 80/10/10 schema:

```bash
python -m cdrseqgen.datasets.preprocess.oas_paired \
  --input_file data/raw/oas/*_Paired_All.csv \
  --output_file data/processed/processed_oas_multi.json \
  --split cluster --test_size 0.1 --validation_size 0.1 --seed 42
```

See [WORKFLOW.md](WORKFLOW.md) for preprocessing flags and SAbDab2 support. The frozen held-out test manifest (`n = 1,000` leakage-filtered frameworks, `999` H3 clusters) and its IMGT flank-region sidecar are shipped under `benchmark/manifests/oas4_h3_test_length_free_n1000_v1{,_regions}.json` (with `.sha256` checksums).

---

## 3. Training Paper Models via Parameterized Templates

All training recipes run through `./experiments/run.sh` and [configs/templates/](../configs/templates/README.md) (swap `--gpus 0` as needed):

```bash
# 3a. 7-seed compact scratch models (MLM, AR, S2S; seeds 42–48, heavy-only no-partner)
./experiments/run.sh run multiseed --config configs/mlm/scratch.json --seeds 42,43,44,45,46,47,48 --gpus 0 --output results/runs/paper_mlm_7s
./experiments/run.sh run multiseed --config configs/ar/scratch.json --seeds 42,43,44,45,46,47,48 --gpus 0 --output results/runs/paper_ar_7s
./experiments/run.sh run multiseed --config configs/s2s/scratch.json --seeds 42,43,44,45,46,47,48 --gpus 0 --output results/runs/paper_s2s_7s

# 3b. Pretrained ESM-2 35M controls (MLM and S2S, seeds 42–43)
./experiments/run.sh run no_partner_baseline --config configs/mlm/esm2.json --seeds 42,43 --gpus 0 --output results/runs/paper_mlm_esm2
./experiments/run.sh run no_partner_baseline --config configs/s2s/esm2.json --seeds 42,43 --gpus 0 --output results/runs/paper_s2s_esm2

# 3c. IgLM-S fine-tuning vs. same-architecture random-init controls (seeds 42–44)
#     Pass --set model_type=iglm:/path/to/IgLM-S if IgLM is installed in a separate environment.
python experiments/tools/iglm.py make-randinit --output results/controls/iglm_s_random_init --seed 0
./experiments/run.sh run lr_screen --config configs/ar/iglm.json --seeds 42,43,44 --gpus 0 --output results/runs/paper_iglm_s
./experiments/run.sh run lr_screen --config configs/ar/iglm.json --set model_type=iglm:results/controls/iglm_s_random_init --seeds 42,43,44 --gpus 0 --output results/runs/paper_iglm_s_randinit

# 3d. Partner-chain context-dropout ablations (d=0.0 vs d=0.5, evaluated with & without partner)
./experiments/run.sh run dropout_ablation --config configs/mlm/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_dropout_mlm
./experiments/run.sh run dropout_ablation --config configs/ar/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_dropout_ar
./experiments/run.sh run dropout_ablation --config configs/s2s/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_dropout_s2s
./experiments/run.sh run dropout_ablation --config configs/s2s/esm2.json --seeds 42,43,44,45 --gpus 0 --output results/runs/paper_dropout_s2s_esm2

# 3e. Capacity scan (M / L / XL, seeds 42–43; S2S auto-splits even layer counts into enc+dec)
./experiments/run.sh run capacity_scan --config configs/mlm/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_cap_mlm
./experiments/run.sh run capacity_scan --config configs/ar/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_cap_ar
./experiments/run.sh run capacity_scan --config configs/s2s/scratch.json --seeds 42,43 --gpus 0 --output results/runs/paper_cap_s2s
```

---

## 4. Frozen Held-Out `n = 1,000` Test Benchmark

Assemble a frozen benchmark recipe directly from your completed training batches using the paper's `n = 1,000` test protocol (`benchmark/recipes/oas4_h3_test_final_n1000.json`), verify hidden-field blindness, and run evaluation:

```bash
# Build a recipe pointing to your trained checkpoints under the frozen n=1,000 test manifest
python benchmark/run.py recipe \
  --name paper_test_n1000 \
  --reference benchmark/recipes/oas4_h3_test_final_n1000.json \
  --batch results/runs/paper_mlm_7s \
  --batch results/runs/paper_ar_7s \
  --batch results/runs/paper_s2s_7s \
  --output results/benchmark/paper_test_n1000_recipe.json

# Plan (CPU), smoke-test (5 frameworks), then run full n=1,000 test evaluation
python benchmark/run.py plan  --recipe results/benchmark/paper_test_n1000_recipe.json --stage full
python benchmark/run.py smoke --recipe results/benchmark/paper_test_n1000_recipe.json --gpu 0
python benchmark/run.py run   --recipe results/benchmark/paper_test_n1000_recipe.json --gpu 0

# Verify zero hidden-field leakage on length-free adapters (A = A' = B)
python benchmark/blind_check.py --help
```

To verify draw-for-draw parity between the native in-process `iglm` backbone and upstream IgLM:

```bash
python experiments/tools/iglm.py replay --batch results/benchmark/<IGLM_BATCH> --device cuda
```

---

## 5. CPU Post-Hoc Audits (Developability, Gapped Leakage & Uncertainty)

All post-hoc analyses run on CPU directly from the saved benchmark JSONs:

```bash
BATCH="results/benchmark/<TIMESTAMP>_paper_test_n1000_full"

# Sequence developability & chemical-liability audit (unpaired Cys, DG, NG, N-glycosylation, etc.)
python benchmark/analysis/developability.py \
  --batch "$BATCH" \
  --output-json "$BATCH/developability_n1000.json" \
  --output-md   "$BATCH/developability_n1000.md"

# Exact length-agnostic (gapped Levenshtein) H3 split-overlap audit + clean-subset sensitivity
python benchmark/analysis/gapped_leakage.py \
  --manifest benchmark/manifests/oas4_h3_test_length_free_n1000_v1.json \
  --data data/processed/processed_oas_multi.json \
  --comparison-json "$BATCH/scores/comparison.json" \
  --thresholds 0.85,0.80 \
  --output-json "$BATCH/gapped_leakage_n1000.json" \
  --output-md   "$BATCH/gapped_leakage_n1000.md"

# Crossed H3-cluster x training-seed bootstrap intervals & plots
python benchmark/analysis/variability.py --help
```
