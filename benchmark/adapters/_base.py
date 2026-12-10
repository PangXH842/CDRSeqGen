"""Shared adapter lifecycle helpers implementing the 6-step benchmark adapter workflow.

Every adapter (`cdrseqgen.py`, `iglm.py`, `igcraft.py`, `retrieval.py`) runs the same pipeline:
  1. Parse & validate CLI arguments
  2. Load & hash the frozen manifest (`load_manifest`)
  3. Preflight adapter-specific inputs & build sampler/index
  4. Build provenance payload & verify resume compatibility (`payload_envelope`, `init_or_resume_payload`)
  5. Run per-example generation with batched atomic checkpointing (`run_adapter_loop`)
  6. Summarize totals & write the final artifact (`summarize_records`, `run_cli`)

Uses only stdlib and `benchmark._common` so every adapter can import it regardless of its Conda
environment (`cdrprj`, `iglm`, `igcraft`).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from benchmark._common import (
    ADAPTER_SCHEMA_VERSION,
    assert_resume_compatible,
    atomic_write_json,
    sha256_file,
)


# --- Shared Error Type ---------------------------------------------------------------------------


class InvalidGeneration(ValueError):
    """A sampled sequence or slot could not be interpreted as a valid infilled loop."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


# --- Step 2: Manifest Loading & Track / Limit Validation -----------------------------------------


def load_manifest(
    path: Path,
    *,
    limit: int | None = None,
    default_track: str | None = None,
) -> tuple[dict[str, Any], str, list[dict[str, Any]], str | None]:
    """Hash and load a frozen manifest, applying an optional `--limit` slice."""
    manifest_hash = sha256_file(path)
    manifest = json.loads(Path(path).read_text())
    task = manifest.get("task") or {}
    track = task.get("track", default_track) if default_track is not None else task.get("track")
    records = manifest.get("records") or []
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        records = records[:limit]
    if not records:
        raise ValueError("manifest contains no selected records")
    return manifest, manifest_hash, records, track


# --- Step 4: Payload Envelope & Resume Compatibility ---------------------------------------------


def payload_envelope(
    adapter: str,
    manifest: dict[str, Any],
    manifest_path: Path,
    manifest_hash: str,
    *,
    model: dict[str, Any],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the top-level `cdrseqgen.adapter_output.v1` JSON envelope."""
    return {
        "schema_version": ADAPTER_SCHEMA_VERSION,
        "adapter": adapter,
        "benchmark_id": manifest["benchmark_id"],
        "manifest": {
            "path": str(Path(manifest_path).resolve()),
            "sha256": manifest_hash,
            "schema_version": manifest.get("schema_version"),
        },
        "model": model,
        "sampling": sampling,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "records": [],
    }


def init_or_resume_payload(
    output_path: Path,
    expected: dict[str, Any],
    *,
    resume: bool,
) -> dict[str, Any]:
    """Return a fresh payload or load and verify an existing partial output for `--resume`."""
    if not output_path.exists():
        return expected
    if not resume:
        raise FileExistsError(f"output already exists; pass --resume to continue: {output_path}")
    payload = json.loads(output_path.read_text())
    assert_resume_compatible(payload, expected)
    return payload


# --- Step 5: Checkpointed Per-Example Execution Loop ---------------------------------------------


def run_adapter_loop(
    records: list[dict[str, Any]],
    payload: dict[str, Any],
    output_path: Path,
    process_record: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    checkpoint_every: int = 25,
    announce_sample: bool = True,
    format_progress: Callable[[int, int, dict[str, Any], dict[str, Any]], str] | None = None,
) -> None:
    """Run `process_record` across unfinished manifest records with batched atomic checkpointing."""
    if checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    completed = {record["example_id"] for record in payload["records"]}
    total = len(records)
    unsaved = 0
    try:
        for position, record in enumerate(records, start=1):
            if record["example_id"] in completed:
                print(f"[{position}/{total}] skip {record['example_id']} (already complete)")
                continue
            if announce_sample:
                print(f"[{position}/{total}] sample {record['example_id']}", flush=True)
            result = process_record(record)
            payload["records"].append(result)
            unsaved += 1
            if unsaved >= checkpoint_every:
                atomic_write_json(output_path, payload)
                unsaved = 0
            if format_progress is not None:
                print(format_progress(position, total, record, result), flush=True)
    except KeyboardInterrupt:
        if unsaved > 0:
            atomic_write_json(output_path, payload)
        raise


# --- Step 6: Run Summary & CLI Entrypoint --------------------------------------------------------


def summarize_records(
    records_requested: int,
    records: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    """Compute standard run-level summary totals across completed adapter records."""
    summary = {
        "records_requested": records_requested,
        "records_completed": len(records),
        "records_with_full_sample_count": sum(r["complete"] for r in records),
        "total_attempts": sum(r["attempts"] for r in records),
        "total_valid_attempts": sum(r["valid_attempts"] for r in records),
        "total_invalid_attempts": sum(r["invalid_attempts"] for r in records),
        "total_length_matches": sum(r["length_matches"] for r in records),
        "total_length_mismatches": sum(r["length_mismatches"] for r in records),
        "total_runtime_seconds": sum(r["runtime_seconds"] for r in records),
    }
    summary.update(extra)
    return summary


def run_cli(main_fn: Callable[[], None]) -> None:
    """Run an adapter CLI entrypoint with standard KeyboardInterrupt handling."""
    try:
        main_fn()
    except KeyboardInterrupt:
        print("Interrupted; completed records remain saved and can be resumed.", file=sys.stderr)
        raise SystemExit(130)
