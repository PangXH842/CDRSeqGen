#!/usr/bin/env python3
"""Generate attempt-bounded IgLM outputs for a CDRSeqGen benchmark manifest."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Direct execution puts benchmark/adapters first on sys.path, where this file would shadow the
# installed `iglm` package. Replace that entry with the repository root before any lazy IgLM import.
ADAPTER_DIR = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == ADAPTER_DIR:
    sys.path.pop(0)
    sys.path.insert(0, str(ADAPTER_DIR.parents[1]))

from benchmark._common import (
    ADAPTER_SCHEMA_VERSION as SCHEMA_VERSION,
    AMINO_ACIDS,
    atomic_write_json,
    execution_source_identity,
    repository_commit,
    sha256_file,
    stable_example_seed,
    validate_manifest_record as validate_shared_manifest_record,
)
from benchmark.adapters._base import (
    InvalidGeneration,
    init_or_resume_payload,
    load_manifest,
    payload_envelope,
    run_adapter_loop,
    run_cli,
    summarize_records,
)


# --- Step 3: Input Preflight & Upstream IgLM Sampler Setup ---------------------------------------


def validate_manifest_record(record: dict[str, Any]) -> None:
    """Shared contract plus the conditioning tokens only IgLM consumes."""
    validate_shared_manifest_record(
        record, extra_required=("chain_token", "species_token")
    )


def extract_infilled_loop(generated: str, pt1: str, pt2: str) -> str:
    """Extract the inserted span while proving that IgLM preserved both flanks."""
    generated = generated.upper().strip()
    if not generated.startswith(pt1):
        raise InvalidGeneration("prefix_mismatch", "generated sequence does not preserve pt1")
    if pt2 and not generated.endswith(pt2):
        raise InvalidGeneration("suffix_mismatch", "generated sequence does not preserve pt2")

    end = len(generated) - len(pt2) if pt2 else len(generated)
    if end < len(pt1):
        raise InvalidGeneration("overlapping_flanks", "generated sequence is shorter than its flanks")
    loop = generated[len(pt1):end]
    if not loop:
        raise InvalidGeneration('empty_generation', 'infilled loop is empty')
    invalid = sorted(set(loop) - AMINO_ACIDS)
    if invalid:
        raise InvalidGeneration(
            "invalid_amino_acid", f"infilled loop contains unsupported residues: {invalid}"
        )
    return loop


class IgLMSampler:
    """One-draw wrapper around IgLM internals; unlike IgLM.infill, it never deduplicates or loops."""

    def __init__(self, model_name: str, device: str, max_length: int, length_policy: str,
                 max_new_tokens: int | None = None):
        import numpy as np
        import torch
        from iglm import IgLM
        from iglm.model.tokens import BAD_WORD_IDS
        from iglm.model.utils import iglm_to_infilled, mask_span, validate_generated_seq

        self.np = np
        self.torch = torch
        self.bad_word_ids = BAD_WORD_IDS
        self.iglm_to_infilled = iglm_to_infilled
        self.mask_span = mask_span
        self.validate_generated_seq = validate_generated_seq
        self.max_length = max_length
        self.length_policy = length_policy
        self.max_new_tokens = max_new_tokens

        self.iglm = IgLM(model_name=model_name)
        if device != "auto":
            self.iglm.device = torch.device(device)
            self.iglm.model.to(self.iglm.device)
        self.iglm.model.eval()

    @property
    def device(self) -> str:
        return str(self.iglm.device)

    def set_seed(self, seed: int) -> None:
        from iglm.utils.seed import set_seeds

        set_seeds(seed)
        if self.iglm.device.type == "cuda":
            self.torch.cuda.manual_seed_all(seed)

    def _starting_tokens(self, record: dict[str, Any]):
        start, end = record["infill_range"]
        masked = self.mask_span(list(record["parent_sequence"]), start, end)
        tokens = [record["chain_token"], record["species_token"], *masked]
        token_ids = self.iglm.tokenizer.convert_tokens_to_ids(tokens)
        if self.iglm.tokenizer.unk_token_id in token_ids:
            raise ValueError(f"{record['example_id']} contains a token unknown to IgLM")
        starting = self.torch.tensor([token_ids], dtype=self.torch.long, device=self.iglm.device)
        if starting.shape[-1] >= self.max_length:
            raise ValueError(
                f"{record['example_id']} prompt length {starting.shape[-1]} must be below "
                f"--max-length {self.max_length}"
            )
        return starting

    def prepare(self, record: dict[str, Any]) -> None:
        """Validate and cache one example's prompt before its attempt loop."""
        self.starting_tokens = self._starting_tokens(record)
        self.target_total_length = None
        self.decode_max_length = self.max_length
        if self.max_new_tokens is not None:
            self.decode_max_length = self.starting_tokens.shape[-1] + self.max_new_tokens
            if self.decode_max_length > self.max_length:
                raise ValueError(f"{record['example_id']} prompt plus decode cap exceeds --max-length")
        if self.length_policy == "constrain":
            self.target_total_length = self.starting_tokens.shape[-1] + record["native_length"] + 1
            if self.target_total_length > self.max_length:
                raise ValueError(
                    f"{record['example_id']} needs generation length {self.target_total_length}, "
                    f"above --max-length {self.max_length}"
                )

    def draw(self, *, temperature: float, top_p: float) -> str:
        """Return exactly one decoded full-sequence draw or raise InvalidGeneration."""
        with self.torch.inference_mode():
            generation_lengths = (
                {
                    "min_length": self.target_total_length,
                    "max_length": self.target_total_length,
                }
                if self.length_policy == "constrain"
                else {"max_length": self.decode_max_length}
            )
            ids = self.iglm.model.generate(
                self.starting_tokens,
                pad_token_id=self.iglm.tokenizer.pad_token_id,
                eos_token_id=self.iglm.tokenizer.cls_token_id,
                # Natural/filter draws must actually emit EOS; the cap cannot fabricate it.
                forced_eos_token_id=(self.iglm.tokenizer.cls_token_id
                                     if self.length_policy == 'constrain' else None),
                bad_words_ids=self.bad_word_ids,
                do_sample=True,
                top_p=top_p,
                temperature=temperature,
                **generation_lengths,
            )[0].detach().cpu().numpy()

        if not self.validate_generated_seq(ids, self.iglm.tokenizer):
            raise InvalidGeneration("invalid_token_layout", "IgLM special tokens are malformed")
        decoded_ids = self.iglm_to_infilled(ids, self.iglm.tokenizer)
        decoded = self.iglm.tokenizer.decode(decoded_ids)
        return "".join(decoded).replace(" ", "").upper()


# --- Step 4: Payload Provenance ------------------------------------------------------------------


def build_payload(args, manifest: dict[str, Any], manifest_hash: str, sampler) -> dict[str, Any]:
    """Assemble the adapter output envelope with upstream IgLM checkpoint provenance and controls."""
    try:
        import iglm
        import torch
        import transformers
        from iglm.model.IgLM import CHECKPOINT_DICT, VOCAB_FILE

        package_path = Path(iglm.__file__).resolve().parent
        checkpoint_dir = Path(CHECKPOINT_DICT[args.model_name])
        checkpoint = checkpoint_dir / "pytorch_model.bin"
        config_file = checkpoint_dir / "config.json"
        vocab_file = Path(VOCAB_FILE)
        provenance = {
            "package_version": importlib.metadata.version("iglm"),
            "package_path": str(package_path),
            "repository_commit": repository_commit(args.iglm_repo),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "checkpoint_file": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "config_file": str(config_file),
            "config_sha256": sha256_file(config_file),
            "vocab_file": str(vocab_file),
            "vocab_sha256": sha256_file(vocab_file),
            "device": sampler.device,
            "execution_source": execution_source_identity(),
        }
    except Exception as exc:
        raise RuntimeError(f"could not collect IgLM provenance: {exc}") from exc

    track = (manifest.get("task") or {}).get("track", "fixed_native_length")
    return payload_envelope(
        "iglm",
        manifest,
        args.manifest,
        manifest_hash,
        model={"name": args.model_name, **provenance},
        sampling={
            "track": track,
            "length_policy": args.length_policy,
            "num_samples": args.num_samples,
            "max_attempts": args.max_attempts,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "forced_eos_at_cap": args.length_policy == 'constrain',
            "base_seed": args.seed,
            "record_limit": args.limit,
            "duplicates_preserved": True,
            "raw_generations_preserved": True,
        },
    )


# --- Step 5: Per-Example Generation --------------------------------------------------------------


def run_example(
    record: dict[str, Any],
    sampler,
    *,
    num_samples: int,
    max_attempts: int,
    temperature: float,
    top_p: float,
    base_seed: int,
    max_errors: int,
) -> dict[str, Any]:
    """Sample one framework, preserving all raw valid loops and exact attempt accounting."""
    validate_manifest_record(record)
    seed = stable_example_seed(base_seed, record["example_id"])
    sampler.set_seed(seed)
    sampler.prepare(record)

    started = time.perf_counter()
    samples: list[str] = []
    raw_generations: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    attempts = 0
    consecutive_errors = 0

    while attempts < max_attempts and len(samples) < num_samples:
        attempts += 1
        try:
            full_sequence = sampler.draw(temperature=temperature, top_p=top_p)
            loop = extract_infilled_loop(full_sequence, record["pt1"], record["pt2"])
            length_match = len(loop) == record["native_length"]
            raw_generations.append({
                "attempt": attempts,
                "full_sequence": full_sequence,
                "loop": loop,
                "length": len(loop),
                "valid_generation": True,
                "length_match": length_match,
            })
            retain_natural = getattr(sampler, "length_policy", None) == "natural"
            if length_match or retain_natural:
                # Keep raw draws, including duplicates. Diversity belongs in the scorer.
                samples.append(loop)
            consecutive_errors = 0
        except InvalidGeneration as exc:
            failures.append({"attempt": attempts, "code": exc.code, "detail": exc.detail})
            consecutive_errors += 1
        except Exception as exc:  # preserve unexpected model/runtime failures in the artifact
            failures.append({
                "attempt": attempts,
                "code": "generation_exception",
                "detail": f"{type(exc).__name__}: {exc}",
            })
            consecutive_errors += 1

        if consecutive_errors >= max_errors:
            failures.append({
                "attempt": attempts,
                "code": "max_consecutive_errors",
                "detail": f"stopped after {max_errors} consecutive failed attempts",
            })
            break

    valid_attempts = len(raw_generations)
    length_matches = sum(item["length_match"] for item in raw_generations)
    return {
        "example_id": record["example_id"],
        "native": record["native"],
        "native_length": record["native_length"],
        "length_policy": (
            {
                "mode": "inferred", "source": "iglm_eos",
                "minimum": None, "maximum": None,
            }
            if getattr(sampler, "length_policy", None) == "natural"
            else {
                "mode": "fixed",
                "source": "native_length_constraint"
                          if getattr(sampler, "length_policy", None) == "constrain"
                          else "native_length_filter",
                "minimum": record["native_length"], "maximum": record["native_length"],
                "selected_length": record["native_length"],
            }
        ),
        "samples": samples,
        "attempts": attempts,
        "valid_attempts": valid_attempts,
        "invalid_attempts": attempts - valid_attempts,
        "length_matches": length_matches,
        "length_mismatches": valid_attempts - length_matches,
        "fixed_length_acceptance_rate": (length_matches / attempts) if attempts else 0.0,
        "complete": len(samples) == num_samples,
        "raw_generations": raw_generations,
        "failures": failures,
        "seed": seed,
        "runtime_seconds": time.perf_counter() - started,
    }


# --- Steps 1–6: CLI & Adapter Lifecycle ----------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", choices=("IgLM", "IgLM-S"), default="IgLM")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-length", type=int, default=150)
    parser.add_argument('--max-new-tokens', type=int, default=None,
                        help='Natural/filter decode cap including EOS, after the prompt')
    parser.add_argument(
        "--length-policy",
        choices=("constrain", "filter", "natural"),
        default="constrain",
        help="Constrain/filter for fixed track, or retain natural EOS lengths for length-free track",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-errors", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N manifest records")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    default_repo = Path(__file__).resolve().parents[3] / "IgLM"
    parser.add_argument("--iglm-repo", type=Path, default=default_repo)
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Flush partial output JSON every N newly generated records (default: 25).")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    # 1. Parse and validate CLI arguments.
    args = parse_args()
    if args.num_samples <= 0 or args.max_attempts <= 0 or args.max_errors <= 0:
        raise ValueError("sample, attempt, and error limits must be positive")
    if args.max_attempts < args.num_samples:
        raise ValueError("--max-attempts must be at least --num-samples")
    if args.temperature <= 0:
        raise ValueError("IgLM sampling requires --temperature > 0")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be in (0, 1]")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise ValueError('--max-new-tokens must be positive')
    if args.max_new_tokens is not None and args.length_policy == 'constrain':
        raise ValueError('--max-new-tokens is for natural/filter decoding')

    # 2. Load and hash the frozen manifest.
    manifest, manifest_hash, records, track = load_manifest(
        args.manifest, limit=args.limit, default_track="fixed_native_length"
    )
    if track == "length_free" and args.length_policy != "natural":
        raise ValueError("length_free manifests require --length-policy natural")
    if track == "fixed_native_length" and args.length_policy == "natural":
        raise ValueError("fixed_native_length manifests require constrain or filter")
    if track not in {"fixed_native_length", "length_free"}:
        raise ValueError(f"unsupported manifest track {track!r}")

    # 3. Initialize the upstream IgLM sampler.
    sampler = IgLMSampler(args.model_name, args.device, args.max_length, args.length_policy,
                          args.max_new_tokens)

    # 4. Build provenance payload and verify resume compatibility.
    expected = build_payload(args, manifest, manifest_hash, sampler)
    payload = init_or_resume_payload(args.output, expected, resume=args.resume)

    # 5. Run per-example IgLM sampling with batched atomic checkpointing.
    run_adapter_loop(
        records,
        payload,
        args.output,
        lambda rec: run_example(
            rec, sampler, num_samples=args.num_samples, max_attempts=args.max_attempts,
            temperature=args.temperature, top_p=args.top_p, base_seed=args.seed, max_errors=args.max_errors,
        ),
        checkpoint_every=args.checkpoint_every,
        format_progress=lambda pos, total, rec, res: (
            f"  retained={len(res['samples'])}/{args.num_samples} "
            f"attempts={res['attempts']} acceptance={res['fixed_length_acceptance_rate']:.1%} "
            f"failures={len(res['failures'])} runtime={res['runtime_seconds']:.2f}s"
        ),
    )

    # 6. Summarize totals and write the final artifact.
    payload["finished_at"] = datetime.now(timezone.utc).isoformat()
    payload["summary"] = summarize_records(len(records), payload["records"])
    atomic_write_json(args.output, payload)
    print(f"Saved {len(payload['records'])} records to {args.output}")


if __name__ == "__main__":
    run_cli(main)
