#!/usr/bin/env python3
"""Exact length-agnostic (gapped Levenshtein) H3 split-overlap audit.

Extends the same-length Hamming audit in ``benchmark/analysis/leakage.py`` (without modifying
its frozen source hash) to quantify different-length / indel homology between a frozen
benchmark manifest (e.g. ``oas4_h3_test_length_free_n1000_v1.json``) and reference corpus
splits (``train``, ``validation``).

Exact two-stage pruning guarantees 100% agreement with brute-force Levenshtein similarity
``1 - edit_distance(a, b) / max(len(a), len(b))`` while running in a few seconds on CPU:
  1. Length-ratio bound: ``min(|a|, |b|) / max(|a|, |b|) >= threshold`` is necessary.
  2. Multiset L1 lower bound: ``edit_distance(a, b) >= max(sum_c max(0, na[c]-nb[c]),
     sum_c max(0, nb[c]-na[c]))``, evaluated in vectorized NumPy over 20-AA count matrices.
  3. Exact banded/full Levenshtein DP on surviving candidate pairs only.

Examples
--------
  python benchmark/analysis/gapped_leakage.py \\
      --manifest benchmark/manifests/oas4_h3_test_length_free_n1000_v1.json \\
      --data data/processed/processed_oas_multi.json \\
      --thresholds 0.85,0.80 \\
      --output-json results/benchmark/oas4_h3_test_n1000_gapped_leakage.json \\
      --output-md results/benchmark/oas4_h3_test_n1000_gapped_leakage.md
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark._common import AMINO_ACIDS, atomic_write_json, sha256_file

AA_ALPHABET = sorted(AMINO_ACIDS)
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}


def levenshtein_distance(a: str, b: str, max_dist: int | None = None) -> int:
    """Return exact Levenshtein edit distance; if ``max_dist`` is set, returns > max_dist early."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_dist is not None and abs(la - lb) > max_dist:
        return max_dist + 1
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[lb]


def edit_similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity: ``1 - dist(a, b) / max(len(a), len(b))``."""
    denom = max(len(a), len(b))
    if denom == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / denom


def max_allowed_distance(len_a: int, len_b: int, threshold: float) -> int:
    """Exact largest integer edit distance ``d`` satisfying ``1 - d / max(len_a, len_b) >= threshold``."""
    denom = max(len_a, len_b)
    # Use a tiny epsilon guard for binary float representation (e.g. 1 - 0.85 = 0.15000000000000002).
    return int(math.floor(denom * (1.0 - threshold) + 1e-12))


def aa_counts_matrix(sequences: list[str]) -> np.ndarray:
    """Encode sequences into a ``(N, 20)`` uint16 amino-acid frequency matrix."""
    mat = np.zeros((len(sequences), len(AA_ALPHABET)), dtype=np.int16)
    for row_idx, seq in enumerate(sequences):
        for ch in seq:
            idx = AA_TO_IDX.get(ch)
            if idx is not None:
                mat[row_idx, idx] += 1
    return mat


def build_length_buckets(references: list[dict]) -> dict[int, dict]:
    """Deduplicate reference H3s per length while preserving total record multiplicities."""
    grouped: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ref in references:
        h3 = ref["h3"]
        grouped[len(h3)][h3].append(ref["source_index"])
    buckets: dict[int, dict] = {}
    for length, seq_map in grouped.items():
        unique_seqs = sorted(seq_map.keys())
        counts = aa_counts_matrix(unique_seqs)
        multiplicities = np.array([len(seq_map[s]) for s in unique_seqs], dtype=np.int64)
        first_indices = [min(seq_map[s]) for s in unique_seqs]
        buckets[length] = dict(
            seqs=unique_seqs,
            counts=counts,
            multiplicities=multiplicities,
            first_indices=first_indices,
        )
    return buckets


def audit_queries_against_buckets(
    queries: list[dict],
    buckets: dict[int, dict],
    thresholds: list[float],
) -> dict:
    """Audit each query H3 against length-bucketed references for all requested thresholds.

    Returns exact per-threshold summaries (same-length vs different-length/indel overlap)
    plus the exact nearest gapped similarity for every query that clears the lowest threshold.
    """
    sorted_thresholds = sorted(thresholds, reverse=True)
    min_thr = sorted_thresholds[-1]
    all_lengths = sorted(buckets.keys())

    # Precompute query AA frequency vectors.
    query_counts = aa_counts_matrix([q["h3"] for q in queries])

    per_query = []
    for qi, q in enumerate(queries):
        q_seq = q["h3"]
        lq = len(q_seq)
        q_vec = query_counts[qi]  # shape (20,)

        best_sim = 0.0
        best_same_len_sim = 0.0
        best_diff_len_sim = 0.0
        best_ref_seq = None
        best_ref_idx = None

        # Per-threshold neighbor counters (unique H3 strings and total corpus records).
        hit_same_len = {t: 0 for t in sorted_thresholds}
        hit_diff_len = {t: 0 for t in sorted_thresholds}
        hit_any = {t: 0 for t in sorted_thresholds}

        for lr in all_lengths:
            denom = max(lq, lr)
            max_d_min = max_allowed_distance(lq, lr, min_thr)
            if abs(lq - lr) > max_d_min:
                continue
            bucket = buckets[lr]
            ref_counts = bucket["counts"]  # (M, 20)
            # Exact multiset L1 lower bound: max(sum(max(0, q-r)), sum(max(0, r-q))).
            diff = ref_counts - q_vec[None, :]
            lb_pos = np.maximum(diff, 0).sum(axis=1)
            lb_neg = np.maximum(-diff, 0).sum(axis=1)
            lb = np.maximum(lb_pos, lb_neg)
            survivors = np.flatnonzero(lb <= max_d_min)
            if survivors.size == 0:
                continue
            seqs = bucket["seqs"]
            mults = bucket["multiplicities"]
            first_indices = bucket["first_indices"]
            for idx in survivors.tolist():
                r_seq = seqs[idx]
                d = levenshtein_distance(q_seq, r_seq, max_dist=max_d_min)
                if d > max_d_min:
                    continue
                sim = 1.0 - d / denom
                if sim > best_sim:
                    best_sim = sim
                    best_ref_seq = r_seq
                    best_ref_idx = first_indices[idx]
                if lq == lr:
                    if sim > best_same_len_sim:
                        best_same_len_sim = sim
                else:
                    if sim > best_diff_len_sim:
                        best_diff_len_sim = sim
                m = int(mults[idx])
                for t in sorted_thresholds:
                    if d <= max_allowed_distance(lq, lr, t):
                        hit_any[t] += m
                        if lq == lr:
                            hit_same_len[t] += m
                        else:
                            hit_diff_len[t] += m

        per_query.append(dict(
            example_id=q["example_id"],
            source_index=q.get("source_index"),
            h3=q_seq,
            h3_length=lq,
            max_gapped_sim_ge_min_thr=round(best_sim, 6) if best_sim >= min_thr else None,
            max_same_len_sim_ge_min_thr=round(best_same_len_sim, 6) if best_same_len_sim >= min_thr else None,
            max_diff_len_sim_ge_min_thr=round(best_diff_len_sim, 6) if best_diff_len_sim >= min_thr else None,
            closest_ref_h3=best_ref_seq,
            closest_ref_source_index=best_ref_idx,
            hits_any={f"{t:.2f}": hit_any[t] for t in sorted_thresholds},
            hits_same_len={f"{t:.2f}": hit_same_len[t] for t in sorted_thresholds},
            hits_diff_len={f"{t:.2f}": hit_diff_len[t] for t in sorted_thresholds},
        ))

    n_total = len(queries)
    summaries = {}
    for t in sorted_thresholds:
        key = f"{t:.2f}"
        any_overlap = sum(1 for r in per_query if r["hits_any"][key] > 0)
        same_overlap = sum(1 for r in per_query if r["hits_same_len"][key] > 0)
        diff_overlap = sum(1 for r in per_query if r["hits_diff_len"][key] > 0)
        indel_only = sum(1 for r in per_query if r["hits_diff_len"][key] > 0 and r["hits_same_len"][key] == 0)
        clean = n_total - any_overlap
        summaries[key] = dict(
            threshold=t,
            queries=n_total,
            clean_count=clean,
            clean_pct=round(100.0 * clean / max(n_total, 1), 3),
            any_overlap_count=any_overlap,
            any_overlap_pct=round(100.0 * any_overlap / max(n_total, 1), 3),
            same_length_overlap_count=same_overlap,
            diff_length_overlap_count=diff_overlap,
            indel_only_overlap_count=indel_only,
        )
    return dict(thresholds=sorted_thresholds, summaries=summaries, per_query=per_query)


def compute_sensitivity(comparison_data: dict, flagged_queries: list[dict], thresholds: list[float]) -> list[dict]:
    """Recompute per-arm mean edit similarity after dropping gapped-overlap frameworks at each threshold."""
    thr_keys = [f"{t:.2f}" for t in sorted(thresholds, reverse=True)]
    flagged_by_thr = {
        key: {r["example_id"] for r in flagged_queries if r["hits_any"][key] > 0}
        for key in thr_keys
    }
    rows = []
    for run in comparison_data.get("runs", []):
        recs = run.get("records", [])
        if not recs or "edit_similarity_mean" not in recs[0].get("metrics", {}):
            continue
        all_vals = [x["metrics"]["edit_similarity_mean"] for x in recs]
        row = dict(
            label=run["label"],
            all_n=len(all_vals),
            all_edit_mean=round(float(np.mean(all_vals)), 6),
            clean_by_threshold={},
        )
        for key in thr_keys:
            drop_ids = flagged_by_thr[key]
            clean_vals = [x["metrics"]["edit_similarity_mean"] for x in recs if x["example_id"] not in drop_ids]
            row["clean_by_threshold"][key] = dict(
                n=len(clean_vals),
                edit_mean=round(float(np.mean(clean_vals)), 6) if clean_vals else None,
            )
        rows.append(row)
    return rows


def render_markdown(report: dict) -> str:
    lines = [
        "# Gapped (Length-Agnostic Levenshtein) H3 Split-Overlap Audit",
        "",
        f"- **Manifest:** `{report['manifest']}` (`n = {report['num_queries']}` frameworks, SHA-256 `{report['manifest_sha256'][:12]}`)",
        f"- **Corpus:** `{report['data']}` (SHA-256 `{report['data_sha256'][:12]}`)",
        f"- **Runtime:** `{report['runtime_seconds']:.2f} s` (exact Levenshtein with length + AA-multiset pruning)",
        "",
        "| Reference split | Threshold | Clean (no gapped hit) | Any overlap | Same-length overlap | Diff-length (indel) overlap | Indel-only (missed by same-len) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, split_data in report["comparisons"].items():
        for thr_key, s in split_data["summaries"].items():
            lines.append(
                f"| `{split_name}` | `{thr_key}` | "
                f"**{s['clean_count']}/{s['queries']} ({s['clean_pct']:.2f}%)** | "
                f"{s['any_overlap_count']} ({s['any_overlap_pct']:.2f}%) | "
                f"{s['same_length_overlap_count']} | "
                f"{s['diff_length_overlap_count']} | "
                f"{s['indel_only_overlap_count']} |"
            )
    if report.get("sensitivity"):
        thr_keys = [f"{t:.2f}" for t in report["thresholds"]]
        hdr = "| Arm | All (n) | " + " | ".join(f"Clean >={k}" for k in thr_keys) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in thr_keys) + "|"
        lines.extend(["", f"## Edit-Similarity Sensitivity (`{report['sensitivity_split']}`)", "", hdr, sep])
        for row in report["sensitivity"]:
            cols = [
                f"{row['clean_by_threshold'][k]['edit_mean']:.4f} (n={row['clean_by_threshold'][k]['n']})"
                if row["clean_by_threshold"][k]["edit_mean"] is not None else "—"
                for k in thr_keys
            ]
            lines.append(f"| `{row['label']}` | {row['all_edit_mean']:.4f} (n={row['all_n']}) | " + " | ".join(cols) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "benchmark/manifests/oas4_h3_test_length_free_n1000_v1.json",
        help="Frozen benchmark manifest JSON to audit",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/processed/processed_oas_multi.json",
        help="Processed corpus JSON with train/validation/test splits",
    )
    parser.add_argument(
        "--reference-splits",
        default="train,validation",
        help="Comma-separated reference splits to compare against (default: train,validation)",
    )
    parser.add_argument(
        "--thresholds",
        default="0.85,0.80",
        help="Comma-separated normalized Levenshtein similarity thresholds (default: 0.85,0.80)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Audit only the first N queries (smoke test)")
    parser.add_argument("--comparison-json", type=Path, default=None,
                        help="Optional benchmark scores/comparison.json to compute clean-subset edit-similarity sensitivity")
    parser.add_argument("--output-json", type=Path, help="Write full JSON report here")
    parser.add_argument("--output-md", type=Path, help="Write summary Markdown table here")
    args = parser.parse_args(argv)

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    if not thresholds or any(not (0.0 < t <= 1.0) for t in thresholds):
        parser.error("--thresholds values must be in (0, 1]")
    ref_splits = [x.strip() for x in args.reference_splits.split(",") if x.strip()]

    t0 = time.perf_counter()
    manifest = json.loads(args.manifest.read_text())
    records = manifest["records"][: args.limit] if args.limit else manifest["records"]
    queries = [
        dict(example_id=r["example_id"], source_index=r.get("source_index"), h3=r["native"])
        for r in records
    ]

    corpus = json.loads(args.data.read_text())
    refs_by_split: dict[str, list[dict]] = defaultdict(list)
    for idx, rec in enumerate(corpus):
        sp = rec.get("split")
        if sp in ref_splits:
            refs_by_split[sp].append(dict(source_index=idx, h3=rec["heavy"]["cdr3"]))

    comparisons = {}
    for sp in ref_splits:
        buckets = build_length_buckets(refs_by_split[sp])
        res = audit_queries_against_buckets(queries, buckets, thresholds)
        comparisons[sp] = dict(
            num_reference_records=len(refs_by_split[sp]),
            num_unique_reference_h3=sum(len(b["seqs"]) for b in buckets.values()),
            summaries=res["summaries"],
            flagged_queries=[
                row for row in res["per_query"]
                if row["max_gapped_sim_ge_min_thr"] is not None
            ],
        )

    # Combined train+validation reference check if both were requested.
    if len(ref_splits) > 1:
        combined_refs = [r for sp in ref_splits for r in refs_by_split[sp]]
        buckets = build_length_buckets(combined_refs)
        res = audit_queries_against_buckets(queries, buckets, thresholds)
        comparisons["+".join(ref_splits)] = dict(
            num_reference_records=len(combined_refs),
            num_unique_reference_h3=sum(len(b["seqs"]) for b in buckets.values()),
            summaries=res["summaries"],
            flagged_queries=[
                row for row in res["per_query"]
                if row["max_gapped_sim_ge_min_thr"] is not None
            ],
        )

    sensitivity_split = "+".join(ref_splits) if len(ref_splits) > 1 else ref_splits[0]
    sensitivity = None
    if args.comparison_json:
        comp_data = json.loads(args.comparison_json.read_text())
        sensitivity = compute_sensitivity(
            comp_data,
            comparisons[sensitivity_split]["flagged_queries"],
            thresholds,
        )

    report = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        manifest=str(args.manifest),
        manifest_sha256=sha256_file(args.manifest),
        data=str(args.data),
        data_sha256=sha256_file(args.data),
        num_queries=len(queries),
        thresholds=sorted(thresholds, reverse=True),
        runtime_seconds=round(time.perf_counter() - t0, 3),
        comparisons=comparisons,
        sensitivity_split=sensitivity_split if sensitivity is not None else None,
        sensitivity=sensitivity,
    )

    md = render_markdown(report)
    if args.output_json:
        atomic_write_json(args.output_json, report)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
