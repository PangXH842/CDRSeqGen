# Benchmark Recipes

Each JSON file in this directory defines a reproducible, SHA-256-pinned benchmark or audit cohort
executed through `./experiments/benchmark.sh` (`python -m benchmark`). All recipes run against
frozen manifests in [../manifests/](../manifests/) and leave existing scored batches read-only.

## Held-out confirmatory test recipes (`n = 1,000`)

Executed against `oas4_h3_test_length_free_n1000_v1.json` (1,000 leakage-filtered OAS4 test
frameworks, 999 H3 clusters, 20 attempts/framework):

| Recipe | Scope | Command |
|---|---|---|
| `oas4_h3_test_final_n1000.json` | Primary 28-arm test benchmark: 21 scratch MLM/AR/S2S (7 seeds), adapted IgLM-S/IgLM, frozen IgLM, IgCraft (`T = 0.1`), and 3 flank-retrieval references (560,000 valid draws) | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_test_final_n1000.json --stage full` |
| `oas4_h3_test_s2s_esm2_n1000.json` | Pretrained S2S ESM-2 35M add-on (2 seeds) | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_test_s2s_esm2_n1000.json --stage full` |
| `oas4_h3_test_mlm_esm2_n1000.json` | Pretrained MLM ESM-2 35M add-on (2 seeds) | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_test_mlm_esm2_n1000.json --stage full` |
| `oas4_h3_test_iglm_s_multiseed_n1000.json` | 3-seed fine-tuned vs. 3-seed random-init IgLM-S + size-matched scratch AR controls | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_test_iglm_s_multiseed_n1000.json --stage full` |
| `oas4_h3_test_igcraft_t1_n1000.json` | IgCraft `T = 1.0` temperature sensitivity add-on | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_test_igcraft_t1_n1000.json --stage full` |

## Validation & audit recipes (`n = 150`)

Used during model development, protocol validation, and post-hoc audits against
`oas4_h3_validation_length_free_v1.json`:

| Recipe | Scope | Command |
|---|---|---|
| `oas4_h3_length_free.json` | Core 7-arm validation benchmark (6 scratch MLM/AR/S2S seeds 42/43 + frozen IgLM) | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_length_free.json --stage full` |
| `oas4_h3_followup.json` | Unconditional training-H3 empirical baseline + verified H3 clusters + paired CIs + capacity table | `./experiments/benchmark.sh followup plan` |
| `oas4_h3_igcraft.json` | IgCraft (`T = 0.1`, 20 steps, 32 particles) external extension | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_igcraft.json --stage full` |
| `oas4_h3_igcraft_t1.json` | IgCraft (`T = 1.0`) validation temperature sensitivity | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_igcraft_t1.json --stage full` |
| `oas4_h3_retrieval.json` | Flank-keyed training retrieval (`fr3tail12+fr4head6`, `fr4`, `fr3tail20+fr4`) | `./experiments/benchmark.sh plan --recipe benchmark/recipes/oas4_h3_retrieval.json --stage full` |
| `oas4_h3_variability.json` | Seven-seed spread, same-seed repeats, capacity scan, and temperature sensitivity (CPU-only) | `./experiments/benchmark.sh variability plan` |
| `oas4_h3_leakage.json` | Exhaustive local same-length H3 split-overlap and holdout-eligibility audit (CPU-only) | `./experiments/benchmark.sh leakage plan` |

---

## Running external IgCraft

[IgCraft](https://github.com/mgreenig/IgCraft) (commit `4a053de`, weights revision `18eba7ff`, MIT)
runs in a separate Conda environment so its dependencies (`pytorch-lightning`, `anarci`, `igcraft`)
stay isolated from `cdrprj`:

- **Information budget:** receives IMGT heavy flanks (`FWR1`–`FWR4` excluding `CDR3`) from the
  precomputed `*_regions.json` sidecar; `H-cdr3` and the entire light chain are masked with pads
  hidden (`fix_length=false`, `reveal_pads=false`) so neither native residues nor native length
  reach the model.
- **Sampling controls:** runs with IgCraft's documented defaults (`20` steps, `32` particles,
  `T = 0.1`; or `T = 1.0` in the sensitivity recipes), recording `sampling_controls_applied: false`
  for the token-sampler `T`/`top_p` fields.
- **Launching:** pass the `igcraft` interpreter via `--external-python`:

```bash
export IGC=/path/to/envs/igcraft/bin/python
./experiments/benchmark.sh plan  --recipe benchmark/recipes/oas4_h3_igcraft.json --stage full --external-python igcraft=$IGC
./experiments/benchmark.sh smoke --recipe benchmark/recipes/oas4_h3_igcraft.json --gpu 0 --external-python igcraft=$IGC
./experiments/benchmark.sh run   --recipe benchmark/recipes/oas4_h3_igcraft.json --gpu 0 --external-python igcraft=$IGC
```

Verify the information barrier before launching a full GPU batch:

```bash
python benchmark/blind_check.py \
    --manifest benchmark/manifests/oas4_h3_validation_length_free_smoke_v1.json --limit 4 -- \
    $IGC benchmark/adapters/igcraft.py --manifest '{manifest}' --output '{output}' \
    --checkpoint ../IgCraft/igcraft-model/checkpoints/final.ckpt \
    --config ../IgCraft/igcraft-model/.hydra/config.yaml \
    --flank-regions benchmark/manifests/oas4_h3_validation_length_free_v1_regions.json \
    --num-samples 5 --seed 42 --device cuda
```

If `torch.compile` fails or causes GPU nondeterminism, set `"compile": false` in the recipe's
`options` (passing `--no-compile`). See [../adapters/README.md](../adapters/README.md) for merging
an external add-on batch with `./experiments/benchmark.sh extend`.
