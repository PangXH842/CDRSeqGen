<!-- Note to AI: Edits allowed OUTSIDE of MANUAL PROTECTION ZONES and INSIDE of AI ACCESS ZONES, and DO NOT COMMIT ON MY BEHALF -->
# CDRSeqGen: Modular Antibody Infilling Framework

CDRSeqGen connects antibody data processing, model training, checkpoint loading,
CDR generation and benchmarking through a shared framework. It currently implements
masked language modeling (MLM), autoregressive generation (AR) and encoder-decoder
generation (S2S), with method-specific objectives and decoders.

**Updated:** 18 November 2026. **Status:** the iAIM abstract was submitted on 23 October
and accepted for an in-person poster (submission 9941).
Current work is manual code review, manuscript integration and poster preparation;
final held-out evaluation remains pending.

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

AR now includes a native [IgLM backbone](docs/MODELS.md#pretrained-ar-backbone-iglm).
Its [full replay, zero-shot evaluations and four IgLM-S fine-tuning trials](results/reviews/20261103-iglm-adaptation.md)
and its [random-initialization and size-matched controls](results/reviews/20261105-iglm-controls.md)
are complete and audited, as are both [larger-IgLM fine-tuning trials](results/reviews/20261106-iglm-large.md).
All adaptation training recipes are complete. The selected-checkpoint benchmark has since run (smoke
6 November; full stage 17 November, [audited 18 November](results/reviews/20261118-iglm-full-igbert-eval.md)):
edit similarity 0.3917 for IgLM-S lr 3e-5 and 0.3889 for IgLM lr 1e-5, seed 42 only. These single-seed
results stay separate from the frozen benchmark rows.

## Documentation

Supporting guides live in [docs/](docs/README.md).

| Read | Purpose |
|---|---|
| [Environment setup](docs/ENVIRONMENT.md) | Dependencies, server restoration, data/cache transfer and verification |
| [Workflow manual](docs/WORKFLOW.md) | Preprocessing, training, generation, evaluation and historical run recipes |
| [Argument reference](docs/ARGUMENTS.md) | Shared and method-specific fields, defaults, validation and config/CLI overrides |
| [Experiment guide](experiments/specs/README.md) | Named batches, planning, execution, status and resume |
| [Architecture reference](docs/ARCHITECTURE.md) | Full repository map, data layout and extension points |
| [Model specifications](docs/MODELS.md) | Custom Transformer comparison, native IgLM backbone, builder defaults and saved benchmark architecture/counts |
| [Model integration](docs/MODEL_INTEGRATION.md) | Future-model hooks, registry wiring, native protocols and backbone/method/benchmark extension choices |
| [Method workflow map](cdrseqgen/methods/common/README.md) | Call graph, stage ownership and the manual review sequence |
| [Results index](docs/RESULTS.md) | Completed evidence and links to source artifacts |
| [Detailed findings](docs/FINDINGS.md) | Measurements, protocols, historical findings and limitations |
| [Project status](docs/PROJECT_STATUS.md) | Research handoff, manuscript tasks and final-evaluation decisions |
| [Roadmap](docs/ROADMAP.md) | Research milestones, experiment options and feature plans |
| [Benchmark guide](benchmark/README.md) | Adapter contracts, matched evaluation and scoring |
| [Test guide](unit_tests/README.md) | Offline CPU checks and their coverage |
| [Changelog](docs/CHANGELOG.md) | Detailed AI-assisted implementation and audit history |

<a id="current-handoff--2026-10-23"></a>

## Current handoff

1. **Tier 1 held-out `n = 1,000` follow-up GPU experiments are complete** (`MLM ESM-2` 2 seeds, 3-seed `IgLM-S` vs. same-arch random-init controls, `IgCraft T = 1.0`, developability audit, and 40-evaluation held-out `context_dropout` confirmation across 20 checkpoints) and folded into the 10-page two-column manuscript (`../paper/manuscript/main.pdf`, 14-page `supplement.pdf`, Tables S1–S27).
2. **Present iAIM 2026 Poster `DR04`** (Fri 4 Dec 2026, 12:54–13:04; 5-page spoken script & Q&A cue sheet at `../paper/iaim2026/poster/iAIM2026_DR04_Pitch_and_QA_Cheatsheet.docx`).
3. **Continue manual code review** per local checklist (`local/docs/RECLAMATION.md`; new optimization blocks in already-reviewed `sampling.py` files are tagged `[REVISED 2026-11-27]`).

All experiments remain user-run. See [project status](docs/PROJECT_STATUS.md) and [docs/CHANGELOG.md](docs/CHANGELOG.md) for detailed logs.

## ⚙️ Environment Setup

Run from the repository root. For a fresh installation:

```bash
bash env.sh                         # creates cdrprj and iglm; refuses existing names
bash scripts/verify_env.sh           # dependency, GPU and plotting checks
conda run --no-capture-output -n cdrprj bash scripts/unit_tests.sh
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
./scripts/run.sh list
./scripts/run.sh plan compare --gpus 0
./scripts/run.sh status results/runs/BATCH
```

`list` and `plan` do not launch training. `BATCH` is the saved batch directory to inspect.
The [experiment guide](experiments/specs/README.md) documents `run`, `resume`, recipes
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
docs/                       Project guides, research notes and implementation history
configs/                    Single-run settings and named experiment recipes
cdrseqgen/datasets/         Source preprocessing and method-specific dataset views
cdrseqgen/methods/          Registry, common workflows, and mlm/ar/s2s implementations
cdrseqgen/eval/             Shared sequence metrics, scoring loops and reports
cdrseqgen/visualization/    Tables, plots and experiment dashboards
scripts/                   Experiment and maintenance command interfaces
benchmark/                 External/local adapters, frozen protocols and shared scoring
data/                      Raw inputs and processed corpora
results/                   Saved plans, checkpoints, candidates, scores and audits
unit_tests/                Offline CPU regression checks
```

The [full architecture reference](docs/ARCHITECTURE.md) describes individual modules,
context placement, backbone conventions and extension points. The
[method workflow map](cdrseqgen/methods/common/README.md) identifies stage ownership.

## 📊 Findings

The matched length-free CDR-H3 benchmark compares 21 seven-seed compact scratch models (`0.80–0.93M`), adapted checkpoints, frozen external baselines (`IgLM`, `IgCraft`), and training-only references under heavy-chain flanks and a frozen heavy-only IgBert judge (**20 attempts/framework**, no native length or partner chain):

| System / reference | Val edit sim. (`n = 150`) | Held-out test edit sim. (`n = 1,000`, 999 H3 clusters) | Major-liability-free (`n = 1,000`) |
|---|---:|---:|---:|
| MLM / S2S / AR (scratch, 7 seeds) | 0.3918 / 0.3882 / 0.3868 | **0.3938 / 0.3935 / 0.3927** | 78.7% / 91.3% / 91.2% |
| IgLM-S fine-tuned (`lr 3e-5`, 1 seed) | 0.3917 | **0.3946** *(PPL 2.802)* | 90.7% |
| S2S ESM-2 35M (no partner, 2 seeds) | — | **0.3925** *(PPL 3.340)* | 91.1% |
| IgLM (zero-shot) / IgCraft (`T = 0.1`) | 0.3880 / 0.3769 | **0.3918 / 0.3854** | 90.4% / 74.4% |
| Primary flank retrieval (`FR3/FR4`) | 0.3589 | **0.3652** *(74–80% of gain)* | 89.3% |
| Unconditional training-H3 sampling | 0.2817 | **0.2848** *(PPL 5.049)* | *(Native H3: 90.0%)* |

On the confirmatory `n = 1,000` held-out test set (560,000 valid draws across 28 primary arms + 40,000 S2S ESM-2 draws), all learned systems beat primary retrieval, and MLM, S2S, AR, and IgLM all significantly outperform IgCraft under 16-contrast family-adjusted crossed CIs, while scratch pairwise and scratch-vs-IgLM family intervals span zero. Developability profiling (`benchmark/analysis/developability.py`) reveals that independent MLM emits 7.70% unpaired cysteines (vs. 0.18–0.34% for sequential AR/S2S/IgLM and 1.90% native), while `context_dropout = 0.5` rescues bidirectional partner-context lock-in across architectures. See [docs/RESULTS.md](docs/RESULTS.md) and [docs/FINDINGS.md](docs/FINDINGS.md).

## ⚠️ Current Issues

### Open problems

- Current headline comparisons use validation data; final held-out evaluation remains pending.
- Representative H3 clustering leaves residual cross-split similarity. The local audit
  flags 3/150 benchmark frameworks; 14,818/15,273 test records meet its exclusion rule.
  Different-length/gapped similarity and external pretraining exposure remain unresolved.
- Confidence intervals account for their declared framework/seed populations; repeated
  candidate-generation variability is unmeasured. Historical studies retain their own limits.
- Sequence similarity and judge scores do not establish structure or binding quality.
- Detailed manual code review continues. Shared scoring edge cases remain documented in
  [the research notes](docs/FINDINGS.md#open-problems).

### How to read the numbers

| Quantity | Population/meaning |
|---|---|
| Edit similarity and length errors | Retained generated candidates, including different lengths |
| AAR, core/anchor recovery and positional BLOSUM | Candidates matching the native length; inspect coverage |
| Judge pseudo-perplexity | Successfully judged candidates; compare with the same judge/input contract |
| Generative report mean ± SD | Equal-weight contributing frameworks and population SD; not a confidence interval |

Teacher-forced validation recovery and generated-candidate recovery are separate stages.
`novelty_mean = 1 - AAR` measures difference from the native loop. Historical findings,
metric populations and protocol caveats are preserved in [FINDINGS.md](docs/FINDINGS.md).

<details>
<summary>Earlier README section links</summary>

These sections now live in the linked guides; their previous README anchors are retained.

- <a id="contents"></a>[Contents](#documentation)

- <a id="oas-paired-repertoires"></a>[OAS paired repertoires](docs/WORKFLOW.md#oas-paired-repertoires)

- <a id="sabdab2-antibody-antigen-pairs"></a>[SAbDab2 antibody-antigen pairs](docs/WORKFLOW.md#sabdab2-antibody-antigen-pairs)

- <a id="s2s-pretrained-encoders-results-and-next-runs"></a>[S2S pretrained encoders: results and next runs](docs/WORKFLOW.md#s2s-pretrained-encoders-results-and-next-runs)

- <a id="1-model-choice-doesnt-matter-is-only-true-in-two-of-three-regimes"></a>[1. "Model choice doesn't matter" is only true in two of three regimes](docs/FINDINGS.md#1-model-choice-doesnt-matter-is-only-true-in-two-of-three-regimes)

- <a id="2-cdr-h3-is-the-only-hard-loop--but-the-other-five-are-easier-than-they-look"></a>[2. CDR-H3 is the only hard loop — but the other five are easier than they look](docs/FINDINGS.md#2-cdr-h3-is-the-only-hard-loop--but-the-other-five-are-easier-than-they-look)

- <a id="3-the-standard-metric-misleads-anchor-inflation"></a>[3. The standard metric misleads (anchor inflation)](docs/FINDINGS.md#3-the-standard-metric-misleads-anchor-inflation)

- <a id="4-sequence-context--partner-chain-and-antigen--gives-no-measurable-benefit"></a>[4. Sequence context — partner chain and antigen — gives no measurable benefit](docs/FINDINGS.md#4-sequence-context--partner-chain-and-antigen--gives-no-measurable-benefit)

- <a id="5-the-homology-leak-was-real-but-immaterial-for-h3"></a>[5. The homology leak was real but immaterial *for H3*](docs/FINDINGS.md#5-the-homology-leak-was-real-but-immaterial-for-h3)

- <a id="6-the-clustered-split-controls-h3-and-nothing-else--so-the-099s-are-retrieval"></a>[6. The clustered split controls H3 and nothing else — so the ~0.99s are retrieval](docs/FINDINGS.md#6-the-clustered-split-controls-h3-and-nothing-else--so-the-099s-are-retrieval)

- <a id="7-recovery-and-design-quality-disagree--high-aar-can-mean-a-perfect-copier"></a>[7. Recovery and design quality disagree — high AAR can mean a perfect copier](docs/FINDINGS.md#7-recovery-and-design-quality-disagree--high-aar-can-mean-a-perfect-copier)

- <a id="8-a-model-is-locked-to-the-context-regime-it-was-trained-in--and-context_dropout-unlocks-it"></a>[8. A model is locked to the context regime it was trained in — and `context_dropout` unlocks it](docs/FINDINGS.md#8-a-model-is-locked-to-the-context-regime-it-was-trained-in--and-context_dropout-unlocks-it)

- <a id="9-one-un-audited-hyperparameter-inflated-four-findings-at-once"></a>[9. One un-audited hyperparameter inflated four findings at once](docs/FINDINGS.md#9-one-un-audited-hyperparameter-inflated-four-findings-at-once)

- <a id="10-removing-native-h3-length-exposes-a-separate-unsolved-problem"></a>[10. Removing native H3 length exposes a separate unsolved problem](docs/FINDINGS.md#10-removing-native-h3-length-exposes-a-separate-unsolved-problem)

- <a id="11-matched-length-free-comparison-iglm-leads-on-plausibility-and-length-and-the-recovery-gap-does-not-resolve"></a>[11. Matched length-free comparison: IgLM leads on plausibility and length, and the recovery gap does not resolve](docs/FINDINGS.md#11-matched-length-free-comparison-iglm-leads-on-plausibility-and-length-and-the-recovery-gap-does-not-resolve)

- <a id="12-the-models-own-confidence-is-nearly-useless-for-selection--an-independent-judges-is-not"></a>[12. The model's own confidence is nearly useless for selection — an independent judge's is not](docs/FINDINGS.md#12-the-models-own-confidence-is-nearly-useless-for-selection--an-independent-judges-is-not)

- <a id="13-re-weighting-the-loss-across-loop-positions-changes-nothing--the-anchors-are-not-wasted-capacity"></a>[13. Re-weighting the loss across loop positions changes nothing — the anchors are not wasted capacity](docs/FINDINGS.md#13-re-weighting-the-loss-across-loop-positions-changes-nothing--the-anchors-are-not-wasted-capacity)

- <a id="14-context-dropout-improves-missing-partner-robustness-across-mlm-ar-and-s2s"></a>[14. Context dropout improves missing-partner robustness across MLM, AR and S2S](docs/FINDINGS.md#14-context-dropout-improves-missing-partner-robustness-across-mlm-ar-and-s2s)

- <a id="15-esm-2-learning-rate-tuning-improves-teacher-forced-recovery-more-clearly-than-generation"></a>[15. ESM-2 learning-rate tuning improves teacher-forced recovery more clearly than generation](docs/FINDINGS.md#15-esm-2-learning-rate-tuning-improves-teacher-forced-recovery-more-clearly-than-generation)

- <a id="16-matched-oas4-length-free-validation-benchmark"></a>[16. Matched OAS4 length-free validation benchmark](docs/FINDINGS.md#16-matched-oas4-length-free-validation-benchmark)

- <a id="17-expanded-validation-evidence-seeds-retrieval-and-capacity"></a>[17. Expanded validation evidence: seeds, retrieval and capacity](docs/FINDINGS.md#17-expanded-validation-evidence-seeds-retrieval-and-capacity)

- <a id="-architectural-feature-details"></a>[🧠 Architectural Feature Details](docs/ARCHITECTURE.md#-architectural-feature-details)

- <a id="1-task-agnostic-masking-the-lego-principle"></a>[1. Task-Agnostic Masking (The "LEGO" Principle)](docs/ARCHITECTURE.md#1-task-agnostic-masking-the-lego-principle)

- <a id="2-pluggable-backbones-the-extensibility-core"></a>[2. Pluggable Backbones (the extensibility core)](docs/ARCHITECTURE.md#2-pluggable-backbones-the-extensibility-core)

- <a id="3-partner-chain-context-injection"></a>[3. Partner Chain Context Injection](docs/ARCHITECTURE.md#3-partner-chain-context-injection)

- <a id="4-antigen-context-injection-sabdab2"></a>[4. Antigen Context Injection (SAbDab2)](docs/ARCHITECTURE.md#4-antigen-context-injection-sabdab2)

- <a id="5-automated-tracking--evaluation"></a>[5. Automated Tracking & Evaluation](docs/ARCHITECTURE.md#5-automated-tracking--evaluation)

- <a id="6-extensibility-principles"></a>[6. Extensibility Principles](docs/ARCHITECTURE.md#6-extensibility-principles)

- <a id="-roadmap"></a>[⏭️ Roadmap](docs/ROADMAP.md#-roadmap)
- <a id="medium-term-milestone--framework-paper-and-final-evaluation"></a>[Medium-term milestone — framework paper and final evaluation](docs/ROADMAP.md#medium-term-milestone--framework-paper-and-final-evaluation)
- <a id="experiment-coverage-across-methods"></a>[Experiment coverage across methods](docs/ROADMAP.md#experiment-coverage-across-methods)
- <a id="active-milestone--code-review-and-paper-draft"></a>[Active milestone — code review and paper draft](docs/ROADMAP.md#active-milestone--code-review-and-paper-draft)
- <a id="operation-reclamation"></a>Operation Reclamation: personal review notes are kept locally.

</details>

<a id="development-history-and-manual-review"></a>

## Development history

The dated development history is retained below. Planning lives in
[ROADMAP.md](docs/ROADMAP.md), and the detailed AI-assisted changelog in
[CHANGELOG.md](docs/CHANGELOG.md).

<details>
<summary>Expand the protected development history</summary>

<!-- MANUAL PROTECTION ZONE BEGINS -->
### Changelog
<!-- AI ACCESS ZONE BEGINS -->
- **2026-11-27** -- Completed confirmatory `n = 1,000` held-out OAS4 test benchmark (560k valid draws + 4 add-ons), renamed/optimized `cdrseqgen/visualization/` with example PNGs, wired pretrained MLM into `benchmark/`, added batched/cached IgBert judging, KV-cached AR decoding, `--checkpoint-every 25` flushing, `cdrseqgen/eval/developability.py`, `LICENSE`, `pyproject.toml`, and prepared Tier 1 held-out recipes (981/981 tests pass). Details in [docs/CHANGELOG.md](docs/CHANGELOG.md).
- **2026-11-18** -- Docstring pass across about 35 modules (redundant Notes bullets removed, `Called:` lists for `artifacts.py` and `registry.py`); one run-config loader instead of two (`read_run_config`; the benchmark adapter keeps its own strict `load_run_config`); unit tests merged from 81 files into 23 topic files with all 964 tests preserved (see [unit_tests/README.md](unit_tests/README.md)). Details in [docs/CHANGELOG.md](docs/CHANGELOG.md).
- **2026-11-18** -- Ran and audited the selected-IgLM full-stage benchmark (6,000 valid, judge-scored candidates; edit similarity 0.3917 IgLM-S, 0.3889 IgLM) and generation from the three saved IgBert diagnostic checkpoints (0.3941 / 0.3910 / 0.3892); refreshed stale status notes. Details in [docs/CHANGELOG.md](docs/CHANGELOG.md).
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
