# Environment Setup

Keep the core training/scoring environment (`cdrprj`) separate from the external IgLM baseline environment (`iglm`):

| Environment | Python | PyTorch | Transformers |
| --- | --- | --- | --- |
| `cdrprj` | 3.11 | 2.11.0+cu128 | 5.17.0 |
| `iglm` | 3.11 | 2.9.1 (CUDA 12.8) | 4.57.6 |

`requirements/*.txt` pins the verified package stack (including `matplotlib` and `tensorboard`, omitting unused `torchvision`/`torchaudio`/`torchcodec`).

## Create fresh environments

Install Conda and put it on `PATH`, then run from the repository root:

```bash
bash env.sh             # creates all environments discovered from requirements/*.txt
bash env.sh list        # list available requirement profiles
# Or individually: bash env.sh cdrprj / bash env.sh iglm
bash requirements/verify_env.sh
conda run --no-capture-output -n cdrprj bash unit_tests/run.sh
```

`env.sh` refuses to overwrite existing environment names and stops on any installation or dependency error. Conda supplies Python 3.11 and `pip`; `pip` installs the pinned stack (requires Linux + an NVIDIA driver compatible with CUDA 12.8 wheels; see the [PyTorch CUDA 12.8 release notes](https://pytorch.org/blog/pytorch-2-7/)).

`requirements/verify_env.sh` runs `pip check`, exercises tensor forward/backward on visible GPUs in both environments, imports training and baseline dependencies, renders a headless plot, and checks CPU Trainer TensorBoard event logging. For a CPU-only check without CUDA, run:

```bash
bash requirements/verify_env.sh all --cpu
```

For launchers, `experiments/run.sh` activates `$HOME/miniconda3` (`cdrprj`) when present; otherwise set `PYTHON=/absolute/path/to/env/bin/python`.

## Offline HuggingFace cache and verification

When running on an offline host, set `HF_HOME` (or populate `~/.cache/huggingface/hub`) with the pretrained backbones used in the paper:

| Model | Verified cached revision |
| --- | --- |
| `Exscientia/IgBert` | `81a4abb8a4dac5cdcbefc28e5b331a82224c485d` |
| `Rostlab/prot_bert` | `7a894481acdc12202f0a415dd567f6cfdb698908` |
| `facebook/esm2_t12_35M_UR50D` | `6fbf070e65b0b7291e7bbcd451118c216cff79d8` |

Verify offline model loading on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 bash requirements/verify_env.sh all
```

Example standalone evaluation check on a saved checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
  python evaluate.py \
  --config configs/s2s/scratch.json \
  --model_dir results/runs/<BATCH>/<RUN_DIR> \
  --num_examples 3 --num_samples 2 --temperature 1 --top_k 0 --top_p 0.9 \
  --seed 42 --judge Exscientia/IgBert \
  --partner_context without --judge_partner_context with
```
