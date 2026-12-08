"""Declarative catalog of built-in training suites and sweep presets."""
from __future__ import annotations

from pathlib import Path


def _suite_entries(bases, loops, contexts):
    """Build hashable (base_config, overrides_tuple, suffix) entries for a built-in suite."""
    entries = []
    for base in bases:
        stem = f"{Path(base).parent.name}_{Path(base).stem}"
        for loop in loops:
            for ctx_label, ctx_overrides in contexts:
                overrides = {"target_region": loop, **ctx_overrides}
                suffix = f"{stem}_{loop}{ctx_label}"
                entries.append((base, tuple(sorted(overrides.items())), suffix))
    return entries


_PARTNER_HEAVY = (("", {"include_partner_chain": False}), ("_lc", {"include_partner_chain": True}))
_PARTNER_LIGHT = (("", {"include_partner_chain": False}), ("_hc", {"include_partner_chain": True}))
_ANTIGEN_ARMS = (
    ("_ag_lconly", {"include_antigen": False}),
    ("_ag", {"include_antigen": True}),
)
_ANTIGEN_ESM2_ARMS = (
    ("_esm2_ag_lconly", {"model_type": "facebook/esm2_t12_35M_UR50D", "include_antigen": False}),
    ("_esm2_ag", {"model_type": "facebook/esm2_t12_35M_UR50D", "include_antigen": True}),
)


SUITES = {
    "mlm_heavy": _suite_entries(("configs/mlm/scratch.json", "configs/mlm/esm2.json"), ("h1", "h2", "h3"), _PARTNER_HEAVY),
    "mlm_light": _suite_entries(("configs/mlm/scratch.json", "configs/mlm/esm2.json"), ("l1", "l2", "l3"), _PARTNER_LIGHT),
    "mlm_antigen": (
        _suite_entries(("configs/mlm/sabdab_antigen.json",), ("h1", "h2", "h3"), _ANTIGEN_ARMS)
        + _suite_entries(("configs/mlm/sabdab_antigen.json",), ("h1", "h2", "h3"), _ANTIGEN_ESM2_ARMS)
    ),
    "mlm_igbert": _suite_entries(("configs/mlm/igbert.json",), ("h1", "h2", "h3"), _PARTNER_HEAVY),
    "mlm_protbert": _suite_entries(("configs/mlm/protbert.json",), ("h1", "h2", "h3"), _PARTNER_HEAVY),
    "ar_heavy": _suite_entries(("configs/ar/scratch.json",), ("h1", "h2", "h3"), _PARTNER_HEAVY),
    "s2s_heavy": _suite_entries(("configs/s2s/scratch.json",), ("h3",), _PARTNER_HEAVY),
    "s2s_esm2": _suite_entries(("configs/s2s/esm2.json",), ("h3",), _PARTNER_HEAVY),
    "s2s_igbert": _suite_entries(("configs/s2s/igbert.json",), ("h3",), _PARTNER_HEAVY),
    "s2s_protbert": _suite_entries(("configs/s2s/protbert.json",), ("h3",), _PARTNER_HEAVY),
    "compare": [
        entry
        for ctx in _PARTNER_HEAVY
        for base in ("configs/mlm/scratch.json", "configs/ar/scratch.json", "configs/s2s/scratch.json")
        for entry in _suite_entries((base,), ("h3",), (ctx,))
    ],
}
SUITES["s2s_plm"] = SUITES["s2s_esm2"] + SUITES["s2s_igbert"] + SUITES["s2s_protbert"]
SUITES["mlm_plm"] = SUITES["mlm_igbert"] + SUITES["mlm_protbert"]
SUITES["all"] = SUITES["mlm_heavy"] + SUITES["mlm_antigen"] + SUITES["mlm_light"]


# Adding a preset changes a grid, not another execution loop.
GRID_DIMENSIONS = (
    "lr", "warmup", "weight_decay", "epochs", "hidden", "layers",
    "loss", "core_w", "anchor_w", "seed",
)

PRESETS = {
    "h3": dict(lr=["1e-4", "3e-4", "1e-3", "3e-3"], warmup=["0.0", "0.06"],
               weight_decay=["0.0", "0.01"], seed=["42", "43"], epochs=["30"]),
    "lr": dict(lr=["1e-4", "3e-4", "1e-3"], warmup=["0.06"], weight_decay=["0.01"],
               seed=["42", "43"], epochs=["20"]),
    "pilot": dict(lr=["1e-4", "3e-4", "1e-3"], warmup=["0.0"], weight_decay=["0.0"],
                  seed=["42"], epochs=["10", "20"]),
    "arch": dict(lr=["3e-4"], warmup=["0.06"], weight_decay=["0.01"], seed=["42"],
                 epochs=["30"], hidden=["128", "192", "256"], layers=["4", "6"]),
    "loss": dict(lr=["1e-3"], warmup=["0.06"], weight_decay=["0.01"], seed=["42", "43", "44"],
                 epochs=["30"], loss=["cross_entropy", "weighted_cross_entropy"],
                 core_w=["1.0", "3.0"], anchor_w=["1.0", "0.0"], gen_eval=True,
                 rank_metric="judge_ppl", select_metric="accuracy",
                 gen_examples=100, gen_samples=10),
    "quick": dict(lr=["1e-4", "1e-3"], warmup=["0.0"], weight_decay=["0.0"],
                  seed=["42"], epochs=["2"]),
}
