# Choosing a configuration

Configurations are organized by infilling method (`configs/<method>/<backbone>.json`), plus reusable multi-trial templates in [`templates/`](templates/README.md):

```text
configs/
├── mlm/
│   ├── scratch.json              # H3 heavy-only scratch MLM (paper protocol: max_len=384, length head, IgBert judge)
│   ├── esm2.json                 # ESM-2 35M MLM (paper protocol: bs=4x8, lr=3e-5, length head)
│   ├── igbert.json               # Exscientia/IgBert MLM
│   ├── protbert.json             # Rostlab/prot_bert MLM
│   ├── scratch_weighted.json     # Weighted core/anchor cross-entropy example
│   └── sabdab_antigen.json       # SAbDab2 antibody+antigen example (max_len=512)
├── ar/
│   ├── scratch.json              # H3 heavy-only scratch AR (4L, d=128, max_len=384)
│   └── iglm.json                 # IgLM-S fine-tuning base (model_type="iglm-s", lr=3e-5)
├── s2s/
│   ├── scratch.json              # H3 heavy-only scratch S2S (2+2L, d=128, max_len=384)
│   ├── esm2.json                 # ESM-2 35M encoder + 2L scratch decoder
│   ├── igbert.json               # IgBert encoder + 2L scratch decoder
│   └── protbert.json             # ProtBert encoder + 2L scratch decoder
└── templates/                    # Parameterized multi-trial experiment archetypes
```

All base configs default to heavy-only CDR-H3 on `data/processed/processed_oas_multi.json` (except `mlm/sabdab_antigen.json`). Vary target loop, partner context, or hyperparameters directly on the CLI (or via `--set` in `experiments/run.sh`):

```bash
# Single training runs (from repository root)
python train.py configs/mlm/scratch.json
python train.py configs/ar/scratch.json --target_region h1 --include_partner_chain true
python train.py configs/s2s/esm2.json

# Multi-trial experiments, suites, and sweeps
./experiments/run.sh list
./experiments/run.sh plan compare
./experiments/run.sh plan no_partner_baseline --config configs/mlm/esm2.json --seeds 42,43
./experiments/run.sh plan sweep:lr --config configs/s2s/scratch.json
```

Config and data paths inside JSON files resolve relative to the repository root. See the [experiment templates guide](templates/README.md) and [paper reproduction guide](../docs/REPRODUCE.md) for full multi-trial commands and protocols.
