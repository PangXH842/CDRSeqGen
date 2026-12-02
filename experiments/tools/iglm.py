#!/usr/bin/env python3
"""IgLM experiment utilities: parity replay and seeded random-initialised control builder.

Subcommands
-----------
- ``replay``: Replay a stored external-IgLM generation batch draw for draw with the in-process
  ``iglm`` backbone to verify prompt, seed, and sampling parity.
- ``make-randinit``: Build a seeded, untrained GPT-2 control directory with the released IgLM
  architecture and native 33-token vocabulary so fine-tuning runs through the exact same code path.

Examples
--------
  python experiments/tools/iglm.py replay --batch results/benchmark/oas4_h3_length_free_20261007 --device cuda
  python experiments/tools/iglm.py replay --generations OUT.json --manifest M.json --device cpu
  python experiments/tools/iglm.py make-randinit [--source DIR] [--output DIR] [--seed N] [--force]

Lives outside ``cdrseqgen/``, so running it does not change any training batch's source identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RELEASES = Path.home() / "miniconda3/envs/iglm/lib/python3.11/site-packages/iglm/trained_models"
DEFAULT_SOURCE = RELEASES / "IgLM-S"
DEFAULT_OUTPUT = ROOT / "results/controls/iglm_s_random_init"


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def sha256(path: Path | str) -> str:
    """Return the hex SHA-256 digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_everything(seed: int) -> None:
    """Match the adapter's ``iglm.utils.seed.set_seeds`` (python, numpy, torch, transformers)."""
    import numpy as np
    import torch
    import transformers
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    transformers.set_seed(seed)


# ---------------------------------------------------------------------------
# Subcommand 1: make-randinit
# ---------------------------------------------------------------------------

def create_randinit(source: Path | str, output: Path | str, seed: int, force: bool = False) -> dict:
    """Write a seeded random-initialised IgLM control to ``output`` and return its provenance record."""
    import torch
    import transformers
    from transformers import GPT2Config, GPT2LMHeadModel
    from cdrseqgen.datasets.dataset_ar import span_layout_metadata
    from cdrseqgen.methods.ar.models import iglm

    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must not overlap")
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"{output} exists and is not a directory")
    if output.exists() and any(output.iterdir()) and not force:
        raise FileExistsError(f"{output} exists and is not empty; pass --force to replace it")
    # Validate every source input before replacing an existing control, including with --force.
    config = GPT2Config.from_pretrained(source, local_files_only=True)
    iglm._check_config(config.to_dict())            # the release's GPT-2 shape and native vocabulary size
    config.bos_token_id, config.eos_token_id, config.pad_token_id = None, iglm.CLS_ID, iglm.PAD_ID
    config.forced_eos_token_id = None
    source_hash = sha256(source / "config.json")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = GPT2LMHeadModel(config)
    model.config.cdrseqgen_backbone = "iglm"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "new"
        staging.mkdir()
        model.config.save_pretrained(staging)
        (staging / "vocab.txt").write_text("\n".join(iglm.NATIVE_VOCAB) + "\n")
        tokenizer = iglm.load_tokenizer(staging)
        layout = span_layout_metadata(tokenizer)
        model.config.span_layout = layout
        model.config.causal_sampling = dict(tokenizer.causal_sampling_metadata)
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        (staging / "span_layout.json").write_text(json.dumps(layout, indent=2) + "\n")
        record = dict(
            purpose="random-initialised control with the released IgLM architecture",
            source_config=str(source / "config.json"),
            source_config_sha256=source_hash,
            seed=seed,
            parameters=sum(p.numel() for p in model.parameters()),
            weights_sha256=sha256(staging / "model.safetensors"),
            torch=torch.__version__,
            transformers=transformers.__version__,
        )
        (staging / "RANDOM_INIT.json").write_text(json.dumps(record, indent=2) + "\n")
        backup = Path(temporary) / "previous"
        if output.exists():
            output.rename(backup)
        try:
            staging.rename(output)
        except BaseException:
            if backup.exists():
                backup.rename(output)
            raise
    return record


# Backwards-compatible alias for callers importing `create`.
create = create_randinit


# ---------------------------------------------------------------------------
# Subcommand 2: replay
# ---------------------------------------------------------------------------

def stored_attempts(record: dict) -> dict[int, tuple[str, str]]:
    """Return ``{attempt: ('ok', loop) | ('fail', code)}`` from one stored adapter record."""
    outcome = {}
    for draw in record.get("raw_generations", []):
        outcome[draw["attempt"]] = (
            ("ok", draw["loop"]) if draw.get("valid_generation", True) else ("fail", "invalid")
        )
    for failure in record.get("failures", []):
        if "attempt" in failure:
            outcome.setdefault(failure["attempt"], ("fail", failure.get("code", "failed")))
    return outcome


def ours_attempts(draws: list[dict]) -> dict[int, tuple[str, str]]:
    """Convert ``sample_loops`` draws to the same shape; an empty loop counts as a failure."""
    return {
        number: (
            ("ok", draw["loop"])
            if draw["complete"] and draw["loop"] and draw.get("valid", True)
            else ("fail", draw.get("failure") or "invalid")
        )
        for number, draw in enumerate(draws, start=1)
    }


def compare(stored: dict, ours: dict, attempts: int) -> tuple[int | None, int]:
    """Return ``(first_differing_attempt, matching_count)``; missing attempts never count as agreement."""
    same, first = 0, None
    for number in range(1, attempts + 1):
        a, b = stored.get(number), ours.get(number)
        if a is not None and b is not None and (a == b or (a[0] == "fail" and b[0] == "fail")):
            same += 1
        elif first is None:
            first = number
    return first, same


def replay(generations: dict, manifest: dict, model_dir: Path | str, device, max_len: int,
           limit: int | None = None) -> dict:
    """Replay a stored natural-length external IgLM batch draw for draw on ``device``."""
    import torch
    import transformers
    from benchmark._common import stable_example_seed
    from cdrseqgen.datasets.dataset_ar import build_causal_prompt
    from cdrseqgen.methods.ar.backbones import resolve
    from cdrseqgen.methods.ar.sampling import sample_loops

    sampling = generations["sampling"]
    if sampling.get("length_policy") != "natural":
        raise ValueError("Only natural-length (length-free) batches can be replayed")
    attempts = sampling["num_samples"]
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("Replay needs a positive num_samples attempt budget")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("Replay limit must be a positive integer")
    if not generations.get("records"):
        raise ValueError("Replay needs at least one stored framework record")
    by_id = {record["example_id"]: record for record in manifest["records"]}
    region = manifest["task"]["target_region"]

    stored_hash = generations["model"].get("checkpoint_sha256")
    weights = Path(model_dir) / "model.safetensors"
    if not weights.is_file():
        weights = Path(model_dir) / "pytorch_model.bin"
    weights_match = bool(stored_hash) and weights.is_file() and sha256(weights) == stored_hash

    source = f"iglm:{model_dir}"
    backbone = resolve(source)
    tokenizer = backbone.build_tokenizer(source, checkpoint_path=str(model_dir))
    model = backbone.load_pretrained_model(str(model_dir)).to(device).eval()

    rows, started = [], time.perf_counter()
    for stored in generations["records"][:limit]:
        record = by_id[stored["example_id"]]
        seed = stable_example_seed(sampling["base_seed"], record["example_id"])
        if "seed" in stored and stored["seed"] != seed:
            raise ValueError(f"{record['example_id']}: stored seed {stored['seed']} is not the derived seed {seed}")
        framework = dict(
            pt1=record["pt1"], pt2=record["pt2"], target_length=0, max_len=max_len,
            partner_chain=None, antigen=None, target_region=region,
            chain_token=record["chain_token"], species_token=record["species_token"],
        )
        prompt, meta = build_causal_prompt(tokenizer, framework)
        if meta["pt1_len"] + meta["pt2_len"] != len(record["pt1"]) + len(record["pt2"]):
            raise ValueError(f"{record['example_id']}: flanks were truncated at max_len={max_len}; raise it")
        seed_everything(seed)
        draws = sample_loops(
            model, tokenizer, prompt, device=device, num_samples=attempts,
            temperature=sampling["temperature"], top_k=0, top_p=sampling["top_p"],
            max_new_tokens=sampling["max_new_tokens"], generator=None,
        )
        first, same = compare(stored_attempts(stored), ours_attempts(draws), attempts)
        rows.append(dict(example_id=record["example_id"], attempts_identical=same, first_difference=first))
    identical = [row for row in rows if row["first_difference"] is None]
    return dict(
        examples=len(rows),
        examples_identical=len(identical),
        attempts=len(rows) * attempts,
        attempts_identical=sum(row["attempts_identical"] for row in rows),
        different=[row for row in rows if row["first_difference"] is not None],
        weights_match=weights_match,
        stored_weights_sha256=stored_hash,
        seconds=round(time.perf_counter() - started, 1),
        environment=dict(
            device=str(device),
            torch=torch.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
        ),
        stored_environment={
            key: generations["model"].get(key)
            for key in ("device", "torch_version", "transformers_version", "package_version")
        },
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # replay subcommand
    rep = subparsers.add_parser(
        "replay",
        help="replay a stored external-IgLM batch draw for draw with the in-process backbone",
    )
    rep.add_argument("--batch", type=Path, help="benchmark batch directory (plan.json, generations/)")
    rep.add_argument("--label", default="iglm", help="generations/<label>.json inside --batch")
    rep.add_argument("--generations", type=Path, help="adapter output to replay (instead of --batch)")
    rep.add_argument("--manifest", type=Path, help="its manifest (default: the batch plan's)")
    rep.add_argument("--model-dir", type=Path, help="released IgLM directory (default: the stored model name)")
    rep.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    rep.add_argument("--max-len", type=int, default=256, help="prompt budget; must not truncate any flank")
    rep.add_argument("--limit", type=int, default=None, help="replay only the first N examples")
    rep.add_argument("--min-example-match", type=float, default=0.985,
                     help="fraction of examples that must reproduce every attempt (default 0.985)")
    rep.add_argument("--output", type=Path, help="write the report here")

    # make-randinit subcommand
    mk = subparsers.add_parser(
        "make-randinit",
        help="create a seeded random-initialised IgLM control checkpoint",
    )
    mk.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                    help="released IgLM-S directory (architecture)")
    mk.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--force", action="store_true")

    return parser


def _run_replay(args, parser) -> int:
    if not 0 < args.min_example_match <= 1:
        parser.error("--min-example-match must be in (0, 1]")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.batch:
        plan = json.loads((args.batch / "plan.json").read_text())
        args.generations = args.generations or args.batch / "generations" / f"{args.label}.json"
        args.manifest = args.manifest or ROOT / plan["manifest"]
    if not (args.generations and args.manifest):
        parser.error("give --batch, or both --generations and --manifest")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda but no CUDA device is visible; use CUDA_VISIBLE_DEVICES or --device cpu")
    generations = json.loads(args.generations.read_text())
    manifest = json.loads(args.manifest.read_text())
    model_dir = args.model_dir or RELEASES / generations["model"]["name"]
    report = replay(generations, manifest, model_dir, torch.device(args.device), args.max_len, args.limit)
    ratio = report["examples_identical"] / max(report["examples"], 1)
    report["verdict"] = "pass" if ratio >= args.min_example_match and report["weights_match"] else "FAIL"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['examples_identical']}/{report['examples']} examples and "
          f"{report['attempts_identical']}/{report['attempts']} attempts reproduced exactly on "
          f"{report['environment']['gpu'] or 'CPU'}; weights {'match' if report['weights_match'] else 'DIFFER from'} "
          f"the stored hash; {report['seconds']} s -> {report['verdict']}")
    for row in report["different"][:10]:
        print(f"  differs: {row['example_id']} from attempt {row['first_difference']} "
              f"({row['attempts_identical']} of its attempts identical)")
    return 0 if report["verdict"] == "pass" else 1


def _run_make_randinit(args) -> int:
    record = create_randinit(args.source, args.output, args.seed, args.force)
    print(f"Wrote {args.output} ({record['parameters']:,} parameters, seed {record['seed']}, "
          f"weights {record['weights_sha256'][:12]})")
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "replay":
        return _run_replay(args, parser)
    if args.command == "make-randinit":
        return _run_make_randinit(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
