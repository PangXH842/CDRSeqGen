<!-- Note to AI: Edits allowed OUTSIDE of MANUAL PROTECTION ZONES and INSIDE of AI ACCESS ZONES, and DO NOT COMMIT ON MY BEHALF -->
# CDRSeqGen: Modular Antibody Infilling Framework

CDRSeqGen connects antibody data processing, model training, checkpoint loading,
CDR generation and benchmarking through a shared framework. It currently implements
masked language modeling (MLM), autoregressive generation (AR) and encoder-decoder
generation (S2S), with method-specific objectives and decoders.

**Updated:** 10 December 2026. **Status:** the confirmatory `n = 1,000` held-out OAS4 CDR-H3
benchmark, pretrained/random-init and context-dropout controls, developability audit, and exact
gapped Levenshtein leakage audit are complete. See [docs/REPRODUCE.md](docs/REPRODUCE.md) for
end-to-end reproduction steps.

## Project Overview

| Approach | Generation | Length selection |
|---|---|---|
| MLM | Fill masked loop positions independently or iteratively | Native/fixed length or a fitted length head |
| AR | Generate the loop causally from a prompt containing both flanks | EOS termination |
| S2S | Encode framework context and decode the loop with cross-attention | EOS termination |

The common data schema supports heavy- and light-chain CDR targets, optional partner
and antigen context, and training-time context dropout. Method and backbone registries
connect these inputs to shared configuration, run artifacts and scoring.
Benchmark adapters support local methods, external generators and training-only references.

AR also includes a native [IgLM backbone](docs/MODELS.md#pretrained-ar-backbone-iglm)
supporting draw-for-draw upstream replay, zero-shot evaluation, fine-tuning, and
same-architecture random-initialization controls. See
[docs/REPRODUCE.md](docs/REPRODUCE.md) and [benchmark/README.md](benchmark/README.md)
for the benchmark protocol, claim boundaries, and held-out audit commands.

## Documentation

Supporting guides live in [docs/](docs/README.md).

| Read | Purpose |
|---|---|
| [Reproduce paper results](docs/REPRODUCE.md) | End-to-end steps to reproduce the held-out `n = 1,000` benchmark, context-dropout, developability, and gapped-leakage audits |
| [Environment setup](docs/ENVIRONMENT.md) | Dependencies, offline HuggingFace cache setup, and verification |
| [Workflow manual](docs/WORKFLOW.md) | Preprocessing, training, generation, evaluation, and CLI recipes |
| [Argument reference](docs/ARGUMENTS.md) | Shared and method-specific fields, defaults, validation, and config/CLI overrides |
| [Experiment guide](configs/templates/README.md) | Parameterized templates (`configs/templates/`), planning, execution, status, and resume |
| [Architecture reference](docs/ARCHITECTURE.md) | Full repository map, data layout, and extension points |
| [Model specifications](docs/MODELS.md) | Custom Transformer comparison, native IgLM backbone, defaults, and benchmark architecture counts |
| [Model integration](docs/MODEL_INTEGRATION.md) | Future-model hooks, registry wiring, native protocols, and extension choices |
| [Method workflow map](cdrseqgen/methods/common/README.md) | Call graph and stage ownership across MLM, AR, and S2S |
| [Benchmark guide](benchmark/README.md) | Adapter contracts, matched evaluation, scoring, developability, and leakage audits |
| [Test guide](unit_tests/README.md) | Offline CPU unit tests and coverage (`bash unit_tests/run.sh`) |

## Citation & Reproducibility

- Follow [docs/REPRODUCE.md](docs/REPRODUCE.md) to reproduce the paper's held-out `n = 1,000` OAS4 benchmark, developability profiling, context-dropout ablations, and exact gapped Levenshtein split-overlap audit.
- Citation metadata is provided in [CITATION.cff](CITATION.cff); the codebase is released under the [MIT License](LICENSE).

## ⚙️ Environment Setup

Run from the repository root. For a fresh installation:

```bash
bash env.sh                         # creates cdrprj and iglm; refuses existing names
bash requirements/verify_env.sh     # dependency, GPU and plotting checks
conda run --no-capture-output -n cdrprj bash unit_tests/run.sh
conda activate cdrprj
```

Use an existing verified environment directly when returning to the project.
[ENVIRONMENT.md](docs/ENVIRONMENT.md) records hardware/version requirements, CPU-only
verification, restoration limits and the data/model caches that are transferred outside Git.

## 🧹 Data Preprocessing Quick Start

| Corpus | Current records | Scope |
|---|---:|---|
| OAS4 | 152,727 paired sequences | Four donors; 122,181 train / 15,273 validation / 15,273 test |
| Earlier OAS pilot | 21,106 paired sequences | Historical one-donor corpus |
| SAbDab2 | 3,984 antibody-antigen pairs | Upstream 3,234 train / 750 test; validation must be requested |

Data lives in `data/raw/` and `data/processed/`. Preprocessors write split/filter settings
and processed-file hashes to metadata sidecars. Existing processed data can be reused.
See [source-specific commands](docs/WORKFLOW.md#preprocessing-quick-reference) and
[the full preprocessing guide](docs/WORKFLOW.md#step-1-preprocessing-data).

## 🚀 Workflow & Execution

Discover and inspect batches before selecting a run:

```bash
./experiments/run.sh list
./experiments/run.sh plan compare --gpus 0
./experiments/run.sh status results/runs/BATCH
```

`list` and `plan` do not launch training. `BATCH` is the saved batch directory to inspect.
The [experiment guide](configs/templates/README.md) documents `run`, `resume`, recipes
and the distinction between restarting an unfinished trial and continuing an optimizer checkpoint.
The [workflow manual](docs/WORKFLOW.md) covers the individual commands and output artifacts.

| Root command | Method entrypoint | Main responsibility |
|---|---|---|
| `train.py` | `train_cli.main()` | Configure a training run and its optional post-training evaluation |
| `evaluate.py` | `eval_cli.main(args, config, run_config)` | Connect checkpoint evaluation setup and scoring to the shared lifecycle |
| `generate.py` | `gen_cli.main(args, config)` | Generate candidates for supplied framework cases |

All three methods use this command flow:

```text
train.py    → train_cli.main() → common.training.run_training_pipeline()
                             → training.prepare_training() / finish_training()
generate.py → gen_cli.main()   → common.generation.run_generation_pipeline()
                             → generation.generate_case()
evaluate.py → eval_cli.main()  → common.evaluation.run_evaluation_pipeline()
                             → evaluation.run_generative_eval()
```

Shared argument classes/parsing and backbone descriptors/registry mechanics live in
`methods/common/`. Each method supplies its own backbone registrations, model loaders
and workflow callbacks; see the [method workflow map](cdrseqgen/methods/common/README.md).

MLM generation and evaluation share `sampling.sample_masked_span()`. An explicit
decoder request takes priority over a compatible saved setting; the fallback is
**independent**. Recorded iterative decoding is used automatically only with mixed
masking. Length policies and residue decoding are separate choices.

Method `train_cli`, `eval_cli` and `gen_cli` entrypoints configure console logging.
Training additionally attaches `train.log`, which includes
post-training evaluation logs; standalone evaluation does not attach
a file handler. Shared scoring helpers log reports and output messages, while
decoder-selection `print()` messages bypass logging handlers.

## 🏗️ Repository Structure

```text
docs/                       User/developer guides (REPRODUCE, ENVIRONMENT, WORKFLOW, ARCHITECTURE, MODELS, ARGUMENTS)
configs/                    Canonical per-backbone configs ({mlm,ar,s2s}/) and multi-trial templates (templates/)
experiments/                Launchers (run.sh, benchmark.sh), training planner/executor, and IgLM tools
cdrseqgen/datasets/         Source preprocessing and method-specific dataset views
cdrseqgen/methods/          Registry, common workflows, and mlm/ar/s2s implementations
cdrseqgen/eval/             Shared sequence metrics, developability profiling, scoring loops, and reports
cdrseqgen/visualization/    Tables, plots, and experiment dashboards
benchmark/                  External/local adapters, frozen manifests/recipes, scoring, and leakage audits
requirements/               Pinned env profiles (cdrprj.txt, iglm.txt) and verifier (verify_env.sh)
data/                       Raw inputs and processed corpora (gitignored)
results/                    Saved plans, checkpoints, candidates, scores, and audits (gitignored)
unit_tests/                 Offline CPU regression suite (975 tests; ./unit_tests/run.sh)
```

The [full architecture reference](docs/ARCHITECTURE.md) describes individual modules,
context placement, backbone conventions and extension points. The
[method workflow map](cdrseqgen/methods/common/README.md) identifies stage ownership.

## 📊 Findings

The matched length-free CDR-H3 benchmark compares 21 seven-seed compact scratch models (`0.80–0.93M`), pretrained/adapted checkpoints (`IgLM-S`, `ESM-2 35M`), same-architecture random-init controls, frozen external baselines (`IgLM`, `IgCraft`), and training-only references under heavy-chain flanks and a frozen heavy-only IgBert judge (**20 attempts/framework**, no native length or partner chain):

| System / reference | Val edit sim. (`n = 150`) | Held-out test edit sim. (`n = 1,000`, 999 H3 clusters) | Major-liability-free (`n = 1,000`) |
|---|---:|---:|---:|
| MLM / S2S / AR (scratch, 7 seeds) | 0.3918 / 0.3882 / 0.3868 | **0.3938 / 0.3935 / 0.3927** | 78.7% / 91.3% / 91.2% |
| IgLM-S fine-tuned (`lr 3e-5`, 3 seeds) | 0.3894 *(s42: 0.3917)* | **0.3939** *(PPL 2.791; s42: 0.3946)* | 91.1% |
| IgLM-S random-init control (`lr 1e-4`, 3 seeds) | 0.3894 | **0.3939** *(PPL 2.824)* | 91.6% |
| MLM / S2S ESM-2 35M (no partner, 2 seeds) | — | **0.3934 / 0.3925** *(PPL 7.593 / 3.340)* | 77.4% / 91.1% |
| IgLM (zero-shot) / IgCraft (`T = 0.1`; `T = 1.0`) | 0.3880 / 0.3769 | **0.3918 / 0.3854** *(`T=1.0`: 0.3556)* | 90.4% / 74.4% |
| Primary flank retrieval (`FR3/FR4`) | 0.3589 | **0.3652** *(74–80% of gain)* | 89.3% |
| Unconditional training-H3 sampling | 0.2817 | **0.2848** *(PPL 5.049)* | *(Native H3: 90.0%)* |

On the confirmatory `n = 1,000` held-out test set (560,000 valid draws across 28 primary arms plus multi-seed pretrained/random-init/sampler and context-dropout controls), all learned systems beat primary retrieval, and MLM, S2S, AR, and IgLM all significantly outperform IgCraft under 16-contrast family-adjusted crossed CIs, while scratch pairwise and scratch-vs-IgLM family intervals span zero. Developability profiling (`benchmark/analysis/developability.py`) reveals that independent parallel MLM emits **7.70–7.99% unpaired cysteines** (both scratch and ESM-2 35M, vs. **0.11–0.34%** for sequential AR/S2S/IgLM and 1.90% native), while training-time `context_dropout = 0.5` rescues missing-partner degradation across all four families (scratch MLM/AR/S2S and 4-seed S2S ESM-2 35M; 799,999/800,000 valid draws) at `≤ 0.0012` partner-present cost. See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the end-to-end paper reproduction guide.

## ⚠️ Current Issues

### Scope & limitations

- Representative H3 clustering leaves residual cross-split similarity. Exhaustive same-length
  auditing (`benchmark/analysis/leakage.py`) retains 14,818/15,273 test records, and exact
  gapped Levenshtein auditing (`benchmark/analysis/gapped_leakage.py`) finds 927/1,000
  gapped-clean frameworks at `≥ 0.85` (rankings and margins are invariant on the clean subset).
  External pretraining exposure of third-party checkpoints (IgLM, IgCraft, ESM-2, IgBert)
  remains unverified ([`benchmark/README.md`](benchmark/README.md#pretraining-overlap-and-claim-boundaries)).
- Confidence intervals account for their declared framework/seed populations; repeated
  candidate-generation variability is bounded separately by same-seed repeats.
- Sequence similarity, developability heuristics, and language-model judge scores do not
  establish 3D structure or antigen-binding affinity.

### How to read the numbers

| Quantity | Population/meaning |
|---|---|
| Edit similarity and length errors | Retained generated candidates, including different lengths |
| AAR, core/anchor recovery and positional BLOSUM | Candidates matching the native length; inspect coverage |
| Judge pseudo-perplexity | Successfully judged candidates; compare with the same judge/input contract |
| Generative report mean ± SD | Equal-weight contributing frameworks and population SD; not a confidence interval |

Teacher-forced validation recovery and generated-candidate recovery are separate stages.
`novelty_mean = 1 - AAR` measures difference from the native loop.

<a id="development-history-and-manual-review"></a>

## Development history

The dated development history is retained below.

<details>
<summary>Expand the protected development history</summary>

<!-- MANUAL PROTECTION ZONE BEGINS -->
### Changelog
<!-- AI ACCESS ZONE BEGINS -->
- **2026-12-10** -- Completed repository cleanup: dissolved `scripts/` into `experiments/`, `unit_tests/`, and `requirements/`; split `experiments/run.sh` (training) and `experiments/benchmark.sh` (benchmarking); consolidated `benchmark/adapters/_base.py`, shared `cdrseqgen/visualization/plot_interval.py` and `plot_comparison.py` plotting helpers with example PNGs, deduplicated benchmark metrics, merged benchmark docs into three READMEs, and verified 975/975 offline CPU unit tests.
- **2026-11-27** -- Completed confirmatory `n = 1,000` held-out OAS4 test benchmark (560k valid draws + 4 add-ons), renamed/optimized `cdrseqgen/visualization/` with example PNGs, wired pretrained MLM into `benchmark/`, added batched/cached IgBert judging, KV-cached AR decoding, `--checkpoint-every 25` flushing, `cdrseqgen/eval/developability.py`, `LICENSE`, `pyproject.toml`, and prepared Tier 1 held-out recipes (981/981 tests pass).
- **2026-11-18** -- Docstring pass across about 35 modules (redundant Notes bullets removed, `Called:` lists for `artifacts.py` and `registry.py`); one run-config loader instead of two (`read_run_config`; the benchmark adapter keeps its own strict `load_run_config`); unit tests merged from 81 files into 23 topic files with all 964 tests preserved (see [unit_tests/README.md](unit_tests/README.md)).
- **2026-11-18** -- Ran and audited the selected-IgLM full-stage benchmark (6,000 valid, judge-scored candidates; edit similarity 0.3917 IgLM-S, 0.3889 IgLM) and generation from the three saved IgBert diagnostic checkpoints (0.3941 / 0.3910 / 0.3892); refreshed stale status notes.
- **2026-11-06** -- Audited both completed larger-IgLM trials (6,000 valid, judge-scored candidates); prepared the selected-checkpoint benchmark smoke. Recorded poster acceptance.
<!-- AI ACCESS ZONE ENDS -->
- **2026-11-05** -- Aligned the MLM/AR/S2S training modules and `train.py` dispatcher; moved training-result export to `visualization/`
- **2026-11-05** -- Audited the IgLM replay, zero-shot, fine-tuning and control runs
- **2026-11-02** -- Added IgLM into `methods/ar/models/` registry
- **2026-11-02** -- Consolidated shared Transformer components and backbone validation
- **2026-10-30** -- `methods/`: realigned `arguments`, `backbones` codes across each method
- **2026-10-27** -- Project-wide Claude fix
- **2026-10-26** -- Merged MLM fixed/variable length generation mechanics into `methods/mlm/length.py`
- **2026-10-23** -- **Abstract submission to iAIM 2026**
- **2026-10-22** -- [EXPERIMENTS] 2 MLM ESM-2 no-partner trials 
- **2026-10-12** -- [BENCHMARK] Completed IgCraft, retrieval, 7 seed, repeat and capacity studies; added seed-aware analysis and independently verified saved evidence
- **2026-10-08** -- [BENCHMARK] Audited matched OAS4 validation and the empirical follow-up; added paired comparisons and manuscript tables/figures
- **2026-10-07** -- [EXPERIMENTS] 6 AR/S2S no-partner controls, 4 ESM-2 dropout confirmations, 2 MLM no-partner controls, 4 MLM dropout trials
- **2026-10-07** -- `methods/mlm/`: Redesigned root and method entrypoint scripts -- `entrypoint.py` -> `train_cli.py`; `cli.py` -> `eval_cli.py`, `gen_cli.py`
- **2026-10-07** -- Experiment scripts rework
- **2026-09-22** -- Reclassified config dirs
- **2026-09-22** -- Revised environment settings (server migration)
- **2026-09-18** -- `datasets/`: revised dataset class scripts
- **2026-09-17** -- `datasets/preprocess/`: Redesigned the data preprocessing pipeline
- **2026-09-17** -- Data storage restructure: dataset code to `cdrseqgen/datasets/`; raw/processed files to root `data/` (old: `datasets/data/`)
- **2026-09-15** -- [EXPERIMENTS] table and timeline created 
- **2026-09-15** -- Span layout + context dropout edits
- **2026-09-10** -- Added PLMs for S2S: ESM-2, IgBert, ProtBert
- **2026-09-10** -- `cdrseqgen/experiments.py` [new]: unified suite/sweep planner + executor for `run.sh`/`sweep.sh` (to be moved to `scripts/`?)
- **2026-09-07** -- **SEQ2SEQ UPDATE** (`methods/s2s/`)
- **2026-09-04** -- Enabled different span layouts: `SpanLayout` in [`datasets/dataset_ar.py`]
- **2026-09-04** -- Added BLOSUM62 in `eval/metrics.py`
- **2026-09-04** -- AR context fix: `max_len` 256 -> 384 (to make space for partner chain since answer reserve is long (96 toks))
- **2026-09-04** -- First OAS4 results (18 runs, mlm+ar)
- **2026-09-03** -- `run.sh`: renamed suites, takes several GPUs. To run all mlm + ar experiments: `run.sh <gpu, sep=,> <suite+>` (eg. `scripts/run.sh 0,1,2 mlm_heavy ar_heavy`)
- **2026-09-03** -- Expanded OAS corpus (8 csvs, 4 donors, total 152727 unique paired entries)
- **2026-09-03** -- Hyperparameter sweep for autoregressive (optimal: 1e-4 LR, 0.06 warm-up, 0.01 weight decay)
- **2026-09-02** -- AR prompt fix for training vs generation (native length was leaked into flank truncation)
- **2026-09-01** -- **AUTOREGRESSIVE UPDATE** (`methods/ar/`) (can be run directly with `run.sh <gpu> ar`(0903: deprecated))
- **2026-08-31** -- Data layer split (`frameworks.py`) for mlm to make way for autoregressive dataset class
- **2026-08-31** -- Former `test/` dir split into `showcase/` (jsons for inference) and `unit_tests/` (for examining train scripts)
- **2026-08-31** -- Auto figure plotting after hyperparameter & loss sweeps, in sweep dir instead of separate `figures/` folder
- **2026-08-31** -- Data visualization rework, run/sweep type -> table/graph plotters
- **2026-08-25** -- Enabled different loss types besides cross entropy, currently added: weighted cross entropy (core vs anchor)
- **2026-08-21** -- Added confidence scores per candidate and confidence vs AAR correlation metrics
- **2026-08-21** -- `scripts/sweep.sh` [new]: merged `sweep_h3.sh`, `sweep_scratch.sh` into unified hyperparameter sweep script
- **2026-08-21** -- `results/` storage reorganized
- **2026-08-21** -- IgLM benchmark fix: fixed-length for IgLM now filters samples that match the native length than forced EOS (is this approach ok??)
- **2026-08-18** -- project wide claude fix
- **2026-08-17** -- Produced IgLM benchmark results
- **2026-08-17** -- Numerous `test/` scripts
- **2026-08-17** -- Enabled variable-length generation
- **2026-08-14** -- Flowchart updated in `misc/`
- **2026-08-14** -- `artifacts.py`[new]: stores current and legacy filenames as global constants
- **2026-08-14** -- `batch_tables.py`: reworked - auto detect core AAR availability, merged separate table functions into unified function
- **2026-08-12** -- IgLM benchmark - benchmark manifest (`species` field added); local (cdrseqgen) and IgLM adapters; smoke test run
- **2026-08-11** -- `scripts/sweep_h3.sh` [new]: hyperparameter sweep script. Result: `1e-3` LR / 0.06 warm-up / 0.01 weight decay
- **2026-08-11** -- Changed dataset split to train:val:test = 8:1:1 (old: train:test = 9:1)
- **2026-08-11** -- Update roadplan for baseline comparison: IgLM, IgCraft
- **2026-07-29** -- `dataset.py`: added `context_dropout` variable to train a fraction of examples without paired chain/antigen context
- **2026-07-29** -- Split `train.py` into `cdrseqgen/train/{arguments,logging,pipeline,record_results}.py`
- **2026-07-29** -- `train.py`: fixed `train.log`, records per epoch (used to only have "Starting Training.../Starting Evaluation...") (pending verification)
- **2026-07-27** -- Fixed print/logging issues in `models.py`, `generation.py`
- **2026-07-27** -- `datasets/preprocess/common.py`[new]: common scaffolding for csv -> json data preprocessing scripts
- **2026-07-27** -- moved and renamed preprocessing scripts to `datasets/preprocess/`, removed separate dataset README file
- **2026-07-24** -- Generate `run_config.json` for each training run
- **2026-07-24** -- `sampling.py`: handled greedy algo for both independent and iterative decoders

---

<!-- MANUAL PROTECTION ZONE ENDS -->

</details>
