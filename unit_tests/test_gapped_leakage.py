"""Unit tests for benchmark/analysis/gapped_leakage.py (exact Levenshtein pruning vs brute force)."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from benchmark.analysis.gapped_leakage import (
    AA_ALPHABET,
    audit_queries_against_buckets,
    build_length_buckets,
    edit_similarity,
    levenshtein_distance,
    main,
    max_allowed_distance,
)


class GappedLeakageTests(unittest.TestCase):
    def test_exact_pruned_audit_matches_brute_force_with_indels(self):
        rng = random.Random(42)
        refs = []
        # Create diverse reference H3s including near-duplicates with 1-2 indels/substitutions.
        seeds = [
            "ARDYYGSSGYYFDY",
            "AKGGLVAGTPFDY",
            "CARDRGYSYGYWFDP",
            "ARVGGGGGGMDV",
        ]
        idx = 0
        for s in seeds:
            refs.append(dict(source_index=idx, h3=s))
            idx += 1
            # 1-residue insertion
            refs.append(dict(source_index=idx, h3=s[:5] + "A" + s[5:]))
            idx += 1
            # 1-residue deletion
            refs.append(dict(source_index=idx, h3=s[:4] + s[5:]))
            idx += 1
        for _ in range(120):
            length = rng.randint(8, 22)
            seq = "".join(rng.choice(AA_ALPHABET) for _ in range(length))
            refs.append(dict(source_index=idx, h3=seq))
            idx += 1

        # Queries include exact, 1-indel, 1-sub, and unrelated sequences.
        queries = [
            dict(example_id="q_exact", source_index=1000, h3="ARDYYGSSGYYFDY"),
            dict(example_id="q_indel_only", source_index=1001, h3="AKGGLVGTPFDY"),  # 1 deletion from AKGGLVAGTPFDY
            dict(example_id="q_sub", source_index=1002, h3="ARVGGGGGGMDA"),         # 1 sub from ARVGGGGGGMDV
            dict(example_id="q_far", source_index=1003, h3="WWWWWWWWWWWWWWW"),
        ]
        # Remove the exact 12-mer deletion from refs so q_indel_only truly only hits different-length refs.
        refs = [r for r in refs if r["h3"] != "AKGGLVGTPFDY"]

        thresholds = [0.85, 0.80]
        buckets = build_length_buckets(refs)
        res = audit_queries_against_buckets(queries, buckets, thresholds)

        # Brute-force oracle comparison for every query and threshold.
        for q, row in zip(queries, res["per_query"]):
            for t in thresholds:
                key = f"{t:.2f}"
                bf_any = 0
                bf_same = 0
                bf_diff = 0
                for r in refs:
                    d = levenshtein_distance(q["h3"], r["h3"])
                    if d <= max_allowed_distance(len(q["h3"]), len(r["h3"]), t):
                        bf_any += 1
                        if len(q["h3"]) == len(r["h3"]):
                            bf_same += 1
                        else:
                            bf_diff += 1
                self.assertEqual(row["hits_any"][key], bf_any, (q["example_id"], key))
                self.assertEqual(row["hits_same_len"][key], bf_same, (q["example_id"], key))
                self.assertEqual(row["hits_diff_len"][key], bf_diff, (q["example_id"], key))

        # q_indel_only must register as indel-only overlap at 0.85 (dist=1 / max_len=13 -> 0.923 >= 0.85).
        q_indel_row = next(r for r in res["per_query"] if r["example_id"] == "q_indel_only")
        self.assertEqual(q_indel_row["hits_same_len"]["0.85"], 0)
        self.assertGreater(q_indel_row["hits_diff_len"]["0.85"], 0)
        self.assertGreaterEqual(edit_similarity("AKGGLVGTPFDY", "AKGGLVAGTPFDY"), 0.85)

    def test_cli_end_to_end_writes_json_and_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = dict(records=[
                dict(example_id="t0", source_index=2, native="ARDYYGSSGYYFDY"),
                dict(example_id="t1", source_index=3, native="WWWWWWWWWWWW"),
            ])
            corpus = [
                dict(split="train", heavy=dict(cdr3="ARDYYGSSGYFDY")),   # 1-del indel neighbor (13 vs 14 -> 0.929)
                dict(split="validation", heavy=dict(cdr3="CCCCCCCCCCCC")),
                dict(split="test", heavy=dict(cdr3="ARDYYGSSGYYFDY")),
                dict(split="test", heavy=dict(cdr3="WWWWWWWWWWWW")),
            ]
            man_p = root / "manifest.json"
            cor_p = root / "corpus.json"
            comp_p = root / "comparison.json"
            out_j = root / "out.json"
            out_m = root / "out.md"
            man_p.write_text(json.dumps(manifest))
            cor_p.write_text(json.dumps(corpus))
            comp_p.write_text(json.dumps(dict(runs=[
                dict(label="retrieval", records=[
                    dict(example_id="t0", metrics=dict(edit_similarity_mean=0.50)),
                    dict(example_id="t1", metrics=dict(edit_similarity_mean=0.30)),
                ]),
            ])))

            rc = main([
                "--manifest", str(man_p),
                "--data", str(cor_p),
                "--comparison-json", str(comp_p),
                "--thresholds", "0.85,0.80",
                "--output-json", str(out_j),
                "--output-md", str(out_m),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_j.read_text())
            train_85 = rep["comparisons"]["train"]["summaries"]["0.85"]
            self.assertEqual(train_85["clean_count"], 1)
            self.assertEqual(train_85["indel_only_overlap_count"], 1)
            self.assertEqual(train_85["same_length_overlap_count"], 0)
            sens = rep["sensitivity"][0]
            self.assertEqual(sens["all_edit_mean"], 0.4)
            self.assertEqual(sens["clean_by_threshold"]["0.85"], dict(n=1, edit_mean=0.3))
            md_text = out_m.read_text()
            self.assertIn("Indel-only", md_text)
            self.assertIn("Edit-Similarity Sensitivity", md_text)


if __name__ == "__main__":
    unittest.main()
