# CDR-H3 Benchmark Harness

Cross-model evaluation layer for CDRSeqGen:

```text
frozen manifest (manifest.py)
  → adapters (run.py → adapters/{cdrseqgen, iglm, igcraft, retrieval}.py)
  → shared scoring (scorer.py)
  → post-hoc analysis & plots (analysis/)
```

All adapters consume the same frozen, model-independent manifest of antibody strings and emit the same candidate-record JSON schema. Scoring, judging, uncertainty intervals, and plotting operate only on that shared schema, keeping model code and environments isolated.

---

## Layout

| Layer | Path | Responsibility |
|---|---|---|
| **Core** | [`_common.py`](_common.py) | Provenance hashing, resume-safe seeding, atomic JSON writes, manifest/resume checks |
| | [`manifest.py`](manifest.py) | Export frozen CDR-H3 manifests (`export`) and IMGT flank-region sidecars (`regions`) |
| | [`run.py`](run.py) | `plan`, `smoke`, `run`, `resume`, `status`, and `recipe` (build arm recipes from finished training batches) |
| | [`scorer.py`](scorer.py) | Shared validation, metric computation, attempt accounting, and IgBert judge scoring |
| | [`blind_check.py`](blind_check.py) | Information-budget test verifying length-free adapters ignore hidden native fields |
| **Adapters** | [`adapters/README.md`](adapters/README.md) | Adapter contract, information budget, and registration guide |
| | [`adapters/_base.py`](adapters/_base.py) | Shared adapter lifecycle: manifest loading, resume check, checkpointed loop, summary |
| | [`adapters/registry.py`](adapters/registry.py) | External generator registry (`iglm`, `igcraft`, `retrieval`) |
| | [`adapters/cdrseqgen.py`](adapters/cdrseqgen.py), [`iglm.py`](adapters/iglm.py), [`igcraft.py`](adapters/igcraft.py), [`retrieval.py`](adapters/retrieval.py) | Model- and reference-specific candidate producers |
| **Analysis** | [`analysis/stats.py`](analysis/stats.py) | Paired H3-group and crossed-seed bootstrap CIs, parameter/exposure extraction, and 2-arm bootstrap CLI |
| | [`analysis/empirical.py`](analysis/empirical.py) | Training-only H3 repertoire sampler and verified representative H3 clustering |
| | [`analysis/followup.py`](analysis/followup.py) | Empirical baseline, verified-group paired contrasts, and capacity export |
| | [`analysis/extend.py`](analysis/extend.py) | Merge newly scored external batches into a finished comparison |
| | [`analysis/variability.py`](analysis/variability.py) | Seven-seed spread, same-seed determinism, capacity scan, sensitivity, and core-endpoint analysis |
| | [`analysis/leakage.py`](analysis/leakage.py) | Local same-length split-overlap and holdout-eligibility audit (CPU-only) |
| | [`analysis/gapped_leakage.py`](analysis/gapped_leakage.py) | Exact length-agnostic (gapped Levenshtein) H3 split-overlap audit for frozen manifests (CPU-only) |
| | [`analysis/developability.py`](analysis/developability.py) | Pure-Python CDR-H3 sequence developability and chemical liability profiler (CPU-only) |
| | [`analysis/plot_comparison.py`](analysis/plot_comparison.py) | Four-panel matched recovery, length, position, and diversity dashboard |
| | [`analysis/examples/`](analysis/examples/) | Sample rendered outputs (`plot_comparison.png`, `paired_intervals.png`) |
| **Inputs & recipes** | `manifests/` | Frozen OAS4 validation/test manifests + `.sha256` sidecars (plus the one-donor `oas_h3_validation_length_free_v1.json` pilot manifest used by the paper's evidence exporter) |
| | [`recipes/README.md`](recipes/README.md) | Catalog of all 12 matched validation and `n = 1,000` held-out test recipes, plus external IgCraft setup |

---

## Common commands

All batch commands are exposed via `./experiments/benchmark.sh ...` (which invokes `python -m benchmark`):

```bash
# Plan / run / inspect the main matched benchmark (benchmark/run.py)
./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_length_free.json --stage full
./experiments/benchmark.sh smoke --gpu 0
./experiments/benchmark.sh run --gpu 0
./experiments/benchmark.sh status results/benchmark/oas4_h3_length_free_20261007
./experiments/benchmark.sh resume results/benchmark/BATCH --gpu 0

# Build a recipe from completed training batches
python benchmark/run.py recipe --name oas4_h3_seeds --batch results/runs/BATCH \
    --output results/benchmark/recipes/oas4_h3_seeds.json

# Export a manifest or its IMGT flank-region sidecar
python benchmark/manifest.py export --input data/processed/processed_oas_paired.json \
    --output benchmark/manifests/NEW.json --split validation --track length_free --sample-size 150
python benchmark/manifest.py regions --manifest benchmark/manifests/NEW.json \
    --corpus data/processed/processed_oas_paired.json --output benchmark/manifests/NEW_regions.json

# Post-hoc analysis tools (benchmark/analysis/)
./experiments/benchmark.sh followup status results/benchmark/oas4_h3_followup_20261008
./experiments/benchmark.sh extend plan --base results/benchmark/oas4_h3_followup_20261008 --added results/benchmark/BATCH
./experiments/benchmark.sh variability plan
./experiments/benchmark.sh leakage status results/benchmark/oas4_h3_leakage_20261008

# Standalone scoring, plotting, and adapter blind check
python benchmark/scorer.py --manifest M.json --input arm=out.json --output scores.json --judge Exscientia/IgBert --judge-max-len 128
python benchmark/analysis/plot_comparison.py --scores scores.json --output comparison.png
python benchmark/blind_check.py --manifest M.json --plan results/benchmark/BATCH/plan.json --label mlm_s42
```

Plans validate inputs, hashes, and environments without loading models. `smoke`, `run`, and `resume` execute models and remain user-run.

---

## Completed OAS4 benchmark evidence

See [recipes/README.md](recipes/README.md) for the full recipe index and [docs/REPRODUCE.md](../docs/REPRODUCE.md) for end-to-end reproduction commands:

- **Validation development cohort (`n = 150`):** Core 7-arm length-free benchmark (`oas4_h3_length_free.json`), unconditional empirical baseline + paired CIs (`oas4_h3_followup.json`), IgCraft (`oas4_h3_igcraft.json`, `oas4_h3_igcraft_t1.json`), flank-keyed retrieval (`oas4_h3_retrieval.json`), and seven-seed / repeat / capacity aggregation (`oas4_h3_variability.json`).
- **Local split-overlap audits (`leakage.py`, `gapped_leakage.py`):** CPU-only exhaustive same-length H3 search flags 3/150 validation frameworks and retains 14,818/15,273 test records (97.02%); exact gapped Levenshtein auditing confirms 927/1,000 gapped-clean test frameworks at `≥ 0.85` with invariant rankings.
- **Confirmatory held-out test (`n = 1,000`):** Primary 28-arm held-out test (`oas4_h3_test_final_n1000.json`, 560,000 valid draws) plus add-on recipes (`oas4_h3_test_{s2s_esm2,mlm_esm2,iglm_s_multiseed,igcraft_t1}_n1000.json`) and CPU developability profiling (`benchmark/analysis/developability.py`).

---

## Scoring & adapter contract notes

- **Information budget:** On the primary `length_free` track, adapters receive `pt1`, `pt2`, and declared chain/species conditioning only — never `native`, `native_length`, or corpus lookups. [`blind_check.py`](blind_check.py) verifies this empirically.
- **Attempt accounting:** Every requested attempt is accounted for (`attempts == valid_attempts + invalid_attempts`, no replenishment of invalid draws). Runs where more than 5% of frameworks crash (`attempts == 0`) are refused unless `--allow-dead-records` is passed.
- **Metric populations:** Edit similarity, length MAE/match, diversity, unique fraction, and IgBert judge pseudo-perplexity cover all valid retained candidates; positional AAR (whole, 2-residue anchor-trimmed core, anchor) covers length-matched candidates only. Macro means weight each contributing framework equally.
- **Historical fixed-length note:** On the earlier fixed-length pilot track, IgLM `--length-policy constrain` corrupted loop endings by forcing generation into FR4, while `--length-policy filter` exposed matched-population bias; length-free generation is the primary track.

---

## Pretraining overlap and claim boundaries

Local split audits (`leakage.py` and `gapped_leakage.py`) verify separation across **our** OAS4 train/validation/test partitions only; third-party pretraining membership remains explicitly unverified:

| Component | Role | Training provenance | External OAS4 overlap status |
|---|---|---|---|
| Scratch MLM / AR / S2S | Local generators | Trained solely on local OAS4 `train` split | **Audited locally** (same-length + gapped Levenshtein) |
| Empirical & flank retrieval | Reference floors | Sampled solely from local OAS4 `train` split | **Audited locally** (training-only source indices recorded) |
| Frozen IgLM / IgCraft | External generators | Published OAS-pretrained antibody checkpoints | **Unverified** (external training partitions not searched) |
| `Exscientia/IgBert` (rev `81a4abb8...`) | Supporting fluency judge | Unpaired + paired OAS pretraining / fine-tuning | **Unverified** (used as supporting score, not primary endpoint) |

Accordingly, comparisons including external checkpoints are framed as a **matched evaluation of available systems on a locally held-out cohort** with unknown external pretraining exposure; native edit similarity remains the primary endpoint and IgBert perplexity is a supporting score.

---

## Example outputs

Rendered offline from saved benchmark artifacts via `plot_comparison.py` (6 representative held-out `n = 1,000` arms) and `stats.py` (paired edit-similarity bootstrap intervals):

| Matched 2×2 comparison dashboard (`plot_comparison.py`) | Paired bootstrap intervals (`stats.py`) |
|---|---|
| ![Matched benchmark comparison dashboard](analysis/examples/plot_comparison.png) | ![Paired bootstrap intervals](analysis/examples/paired_intervals.png) |
