#!/usr/bin/env python3
"""Render a matched 2x2 benchmark comparison dashboard from shared scorer output.

Reads a ``benchmark/scorer.py`` JSON artifact (``cdrseqgen.benchmark_scores.v1``) offline and plots
a four-panel dashboard matched to the benchmark track using the shared chart primitives in
``cdrseqgen.visualization`` (``plot_style``, ``plot_bar``, ``plot_line``, ``plot_scatter``).
Keeping the score JSON as the plotting contract leaves metric definitions and validation in
``benchmark/scorer.py``.

Usage:
    python benchmark/analysis/plot_comparison.py --scores scores.json --output comparison.png
    python benchmark/analysis/plot_comparison.py --scores scores.json --output fig.pdf \\
        --arms mlm_s42,ar_s42,s2s_s42,iglm,igcraft,retrieval --panels quality,tradeoff --title "Held-out H3"

Layouts (selected automatically from the shared benchmark track):
  * Fixed-native-length track (``fixed_native_length``):
      - Panel A: Whole / Core / Anchor recovery decomposition grouped bars.
      - Panel B: Core recovery stratified by H3 length bucket (short / medium / long).
      - Panel C: Macro-averaged recovery across normalized H3 position (N → C terminus).
      - Panel D: Recovery–diversity operating point (pairwise Hamming diversity vs. core recovery).
  * Length-free track (``length_free``):
      - Panel A: Length-free generation quality (length match, edit similarity, valid rate).
      - Panel B: Mean absolute length error (overall and by H3 length bucket).
      - Panel C: Conditional Whole / Core / Anchor recovery among exact-length candidates only.
      - Panel D: Diversity–edit-similarity operating point.

Notes:
  * Inherits matplotlib's ``Agg`` backend, palette, and Type-42 PDF fonts from ``plot_style``;
    stamps a red banner on validation or smoke artifacts so development runs cannot be mistaken
    for final benchmark claims.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cdrseqgen.visualization import plot_style
from cdrseqgen.visualization.plot_bar import BarSeries, draw_grouped_bars
from cdrseqgen.visualization.plot_line import LineSeries, draw_lines
from cdrseqgen.visualization.plot_scatter import ScatterSeries, draw_scatter
import matplotlib.pyplot as plt


# --- Schema Constants & Visual Defaults ----------------------------------------------------------

SCORE_SCHEMA_VERSION = "cdrseqgen.benchmark_scores.v1"
RECOVERY_METRICS = (
    ("whole_span_aar_mean", "Whole"),
    ("core_aar_mean", "Core"),
    ("anchor_aar_mean", "Anchor"),
)
LENGTH_BUCKETS = ("short", "medium", "long")
COLORS = plot_style.PALETTE
SUPPORTED_TRACKS = {"fixed_native_length", "length_free"}
LENGTH_FREE_PANEL_ALIASES = {
    "a": "quality", "quality": "quality",
    "b": "length_error", "length_error": "length_error",
    "c": "recovery", "recovery": "recovery",
    "d": "tradeoff", "tradeoff": "tradeoff",
}
FIXED_LENGTH_PANEL_ALIASES = {
    "a": "recovery", "recovery": "recovery",
    "b": "length", "length": "length",
    "c": "position", "position": "position",
    "d": "tradeoff", "tradeoff": "tradeoff",
}


# --- Score Loading, Validation & Aggregation Helpers ---------------------------------------------

def load_scores(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        payload = json.load(handle)
    validate_scores(payload)
    return payload


def _macro_mean(summary: dict[str, Any], metric: str) -> float:
    value = summary.get(metric)
    if not isinstance(value, dict) or not isinstance(value.get("macro_mean"), (int, float)):
        raise ValueError(f"score artifact lacks {metric}.macro_mean")
    result = float(value["macro_mean"])
    if not math.isfinite(result):
        raise ValueError(f"score artifact has non-finite {metric}.macro_mean")
    return result


def _optional_macro_mean(summary: dict[str, Any], metric: str) -> float | None:
    value = summary.get(metric)
    if not isinstance(value, dict):
        return None
    result = value.get("macro_mean")
    if not isinstance(result, (int, float)) or not math.isfinite(result):
        return None
    return float(result)


def benchmark_track(payload: dict[str, Any]) -> str:
    """Return the one sampling track shared by every scored run."""
    tracks = {
        (run.get("sampling") or {}).get("track", "fixed_native_length")
        for run in payload.get("runs") or []
    }
    if len(tracks) != 1:
        raise ValueError(f"scored runs do not share one benchmark track: {sorted(tracks)}")
    track = tracks.pop()
    if track not in SUPPORTED_TRACKS:
        raise ValueError(f"unsupported benchmark track {track!r}")
    return track


def validate_scores(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError(
            f"expected score schema {SCORE_SCHEMA_VERSION!r}, got "
            f"{payload.get('schema_version')!r}"
        )
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("comparison plotting requires at least two scored runs")
    track = benchmark_track(payload)
    for run in runs:
        if not isinstance(run.get("aggregate"), dict):
            raise ValueError(f"run {run.get('label', '<unknown>')!r} lacks aggregate metrics")
        required = (
            [metric for metric, _ in RECOVERY_METRICS]
            if track == "fixed_native_length"
            else ["length_match_rate", "length_absolute_error_mean", "edit_similarity_mean"]
        )
        for metric in required:
            _macro_mean(run["aggregate"], metric)
        _macro_mean(run["aggregate"], "diversity_hamming")
        if not isinstance(run.get("records"), list):
            raise ValueError(f"run {run.get('label', '<unknown>')!r} lacks scored records")


def display_label(run: dict[str, Any]) -> str:
    raw = str(run.get("label") or run.get("adapter") or "model")
    tokens = {
        "cdrseqgen": "CDRSeqGen",
        "mlm": "MLM",
        "ar": "AR",
        "s2s": "S2S",
        "iglm": "IgLM",
        "igcraft": "IgCraft",
        "esm2": "ESM-2",
        "igbert": "IgBert",
        "protbert": "ProtBert",
    }
    if raw.lower() in tokens:
        return tokens[raw.lower()]
    return " ".join(tokens.get(part.lower(), part.title()) for part in raw.split("_"))


def normalized_position_curve(
    run: dict[str, Any], bins: int = 11
) -> tuple[list[float], list[float | None], list[int]]:
    """Macro-average recovery in normalized-position bins, preserving examples as the unit.

    A long loop can contribute multiple residues to one bin. Those residues are averaged inside the
    example first, so longer loops do not silently receive more weight than shorter loops.
    """
    if bins < 2:
        raise ValueError("position bins must be at least 2")
    across_examples: list[list[float]] = [[] for _ in range(bins)]
    for record in run.get("records", []):
        within_example: list[list[float]] = [[] for _ in range(bins)]
        for point in record.get("metrics", {}).get("position_recovery", []):
            relative = point.get("relative_position")
            recovery = point.get("recovery")
            if not isinstance(relative, (int, float)) or not isinstance(recovery, (int, float)):
                continue
            if not math.isfinite(relative) or not math.isfinite(recovery):
                continue
            index = min(bins - 1, max(0, int(float(relative) * (bins - 1) + 0.5)))
            within_example[index].append(float(recovery))
        for index, values in enumerate(within_example):
            if values:
                across_examples[index].append(statistics.mean(values))
    x_values = [index / (bins - 1) for index in range(bins)]
    y_values = [statistics.mean(values) if values else None for values in across_examples]
    counts = [len(values) for values in across_examples]
    return x_values, y_values, counts


# --- Shared Panel Primitives (delegating to cdrseqgen.visualization) -----------------------------

def _draw_bars_panel(
    ax: plt.Axes,
    runs: list[dict[str, Any]],
    categories: list[str],
    values: list[list[float | None]],
    *,
    title: str,
    ylabel: str,
    percent: bool = True,
    empty_message: str = "No values to plot",
) -> None:
    series = [BarSeries(display_label(run), row) for run, row in zip(runs, values)]
    if not draw_grouped_bars(ax, categories, series, value_labels=len(runs) <= 4):
        plot_style.empty_panel(ax, empty_message)
        return
    if percent:
        ax.set_ylim(0, 1.08)
    plot_style.style_axes(
        ax,
        title=title,
        ylabel=ylabel,
        percent_axis="y" if percent else None,
        grid="y",
    )


def _tradeoff_panel(
    ax: plt.Axes,
    runs: list[dict[str, Any]],
    y_metric: str,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    series = [
        ScatterSeries(
            label=display_label(run),
            x=[_macro_mean(run["aggregate"], "diversity_hamming")],
            y=[_macro_mean(run["aggregate"], y_metric)],
        )
        for run in runs
    ]
    draw_scatter(ax, series, size=110, annotate=len(runs) <= 3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plot_style.style_axes(
        ax, title=title, xlabel=xlabel, ylabel=ylabel, percent_axis="both"
    )


# --- Fixed-Length Track Panels (Panels A–D) ------------------------------------------------------

def _recovery_panel(ax: plt.Axes, runs: list[dict[str, Any]]) -> None:
    values = [
        [_macro_mean(run["aggregate"], metric) for metric, _ in RECOVERY_METRICS]
        for run in runs
    ]
    _draw_bars_panel(
        ax,
        runs,
        [label for _, label in RECOVERY_METRICS],
        values,
        title="A. Recovery decomposition",
        ylabel="Amino-acid recovery",
    )


def _length_panel(ax: plt.Axes, runs: list[dict[str, Any]]) -> None:
    available = [
        bucket
        for bucket in LENGTH_BUCKETS
        if all(bucket in run.get("by_length_bucket", {}) for run in runs)
    ]
    if not available:
        plot_style.empty_panel(ax, "No length-bucket metrics")
        return
    values = [
        [_macro_mean(run["by_length_bucket"][bucket], "core_aar_mean") for bucket in available]
        for run in runs
    ]
    category_labels = [
        f"{bucket.title()}\n(n={runs[0]['by_length_bucket'][bucket]['core_aar_mean'].get('examples', '?')})"
        for bucket in available
    ]
    _draw_bars_panel(
        ax,
        runs,
        category_labels,
        values,
        title="B. Core recovery by H3 length",
        ylabel="Core amino-acid recovery",
    )


def _position_panel(ax: plt.Axes, runs: list[dict[str, Any]], bins: int) -> None:
    series = []
    for run in runs:
        x_values, y_values, _ = normalized_position_curve(run, bins=bins)
        points = [(x, y) for x, y in zip(x_values, y_values) if y is not None]
        xs, ys = zip(*points) if points else ((), ())
        series.append(LineSeries(list(xs), list(ys), display_label(run)))
    if not draw_lines(ax, series):
        plot_style.empty_panel(ax, "No position-resolved metrics")
        return
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    plot_style.style_axes(
        ax,
        title="C. Recovery across normalized H3 position",
        xlabel="Relative position (N-terminus → C-terminus)",
        ylabel="Amino-acid recovery",
        percent_axis="y",
    )


# --- Length-Free Track Panels (Panels A–D) -------------------------------------------------------

def _length_free_summary_panel(ax: plt.Axes, runs: list[dict[str, Any]]) -> None:
    metrics = (
        ("length_match_rate", "Length match"),
        ("edit_similarity_mean", "Edit similarity"),
        ("valid_generation_rate", "Valid"),
    )
    values = [[_macro_mean(run["aggregate"], metric) for metric, _ in metrics] for run in runs]
    _draw_bars_panel(
        ax,
        runs,
        [label for _, label in metrics],
        values,
        title="A. Length-free generation quality",
        ylabel="Rate / similarity",
    )


def _length_error_panel(ax: plt.Axes, runs: list[dict[str, Any]]) -> None:
    categories: list[tuple[str, str | None]] = [("Overall", None)]
    for bucket in LENGTH_BUCKETS:
        summaries = [run.get("by_length_bucket", {}).get(bucket, {}) for run in runs]
        if all(_optional_macro_mean(summary, "length_absolute_error_mean") is not None
               for summary in summaries):
            categories.append((bucket.title(), bucket))

    values = [
        [
            _macro_mean(
                run["aggregate"] if bucket is None else run["by_length_bucket"][bucket],
                "length_absolute_error_mean",
            )
            for _label, bucket in categories
        ]
        for run in runs
    ]
    _draw_bars_panel(
        ax,
        runs,
        [label for label, _ in categories],
        values,
        title="B. Absolute length error",
        ylabel="Mean error (residues; lower is better)",
        percent=False,
    )


def _conditional_recovery_panel(ax: plt.Axes, runs: list[dict[str, Any]]) -> None:
    values = [
        [_optional_macro_mean(run["aggregate"], metric) for metric, _ in RECOVERY_METRICS]
        for run in runs
    ]
    _draw_bars_panel(
        ax,
        runs,
        [label for _, label in RECOVERY_METRICS],
        values,
        title="C. Recovery among exact-length candidates only",
        ylabel="Conditional amino-acid recovery",
        empty_message="No exact-length candidates",
    )


# --- Dashboard Composer, Saving & CLI ------------------------------------------------------------

def select_runs(payload: dict[str, Any], arms: list[str] | None) -> dict[str, Any]:
    """Filter and order `payload['runs']` to the requested arm labels (preserving original payload)."""
    if not arms:
        return payload
    by_label = {str(run.get("label")): run for run in payload.get("runs") or []}
    selected = []
    seen = set()
    for raw in arms:
        for label in (part.strip() for part in str(raw).split(",")):
            if not label:
                continue
            if label not in by_label:
                available = ", ".join(by_label)
                raise ValueError(f"unknown arm {label!r}; available: {available}")
            if label in seen:
                raise ValueError(f"duplicate arm in --arms: {label!r}")
            seen.add(label)
            selected.append(by_label[label])
    if len(selected) < 2:
        raise ValueError("comparison plotting requires at least two selected arms")
    return {**payload, "runs": selected}


def resolve_panels(track: str, panels: list[str] | None) -> list[str]:
    """Resolve panel names or letters (A-D) for `track` into canonical panel keys."""
    aliases = LENGTH_FREE_PANEL_ALIASES if track == "length_free" else FIXED_LENGTH_PANEL_ALIASES
    default = (
        ["quality", "length_error", "recovery", "tradeoff"]
        if track == "length_free"
        else ["recovery", "length", "position", "tradeoff"]
    )
    if not panels:
        return default
    chosen, seen = [], set()
    for raw in panels:
        for token in (part.strip().lower() for part in str(raw).split(",")):
            if not token:
                continue
            key = aliases.get(token)
            if key is None:
                valid = ", ".join(default)
                raise ValueError(f"unknown panel {token!r} for track {track!r}; choose A-D or {valid}")
            if key in seen:
                raise ValueError(f"duplicate panel selection: {key!r}")
            seen.add(key)
            chosen.append(key)
    if not chosen:
        raise ValueError("select at least one panel")
    return chosen


def is_development_artifact(payload: dict[str, Any]) -> bool:
    benchmark_id = str(payload.get("manifest", {}).get("benchmark_id", "")).lower()
    return "validation" in benchmark_id or "smoke" in benchmark_id


def build_figure(
    payload: dict[str, Any],
    *,
    title: str | None = None,
    position_bins: int = 11,
    arms: list[str] | None = None,
    panels: list[str] | None = None,
) -> plt.Figure:
    payload = select_runs(payload, arms)
    validate_scores(payload)
    runs = payload["runs"]
    track = benchmark_track(payload)
    chosen_panels = resolve_panels(track, panels)

    if track == "length_free":
        renderers = {
            "quality": lambda ax: _length_free_summary_panel(ax, runs),
            "length_error": lambda ax: _length_error_panel(ax, runs),
            "recovery": lambda ax: _conditional_recovery_panel(ax, runs),
            "tradeoff": lambda ax: _tradeoff_panel(
                ax,
                runs,
                "edit_similarity_mean",
                title="D. Diversity–edit-similarity operating point",
                xlabel="Pairwise sequence diversity (higher →)",
                ylabel="Edit similarity to native (higher →)",
            ),
        }
    else:
        renderers = {
            "recovery": lambda ax: _recovery_panel(ax, runs),
            "length": lambda ax: _length_panel(ax, runs),
            "position": lambda ax: _position_panel(ax, runs, position_bins),
            "tradeoff": lambda ax: _tradeoff_panel(
                ax,
                runs,
                "core_aar_mean",
                title="D. Recovery–diversity operating point",
                xlabel="Pairwise Hamming diversity (higher →)",
                ylabel="Core recovery (higher →)",
            ),
        }

    n_panels = len(chosen_panels)
    if n_panels == 1:
        nrows, ncols, figsize = 1, 1, (7.5, 5.4)
    elif n_panels == 2:
        nrows, ncols, figsize = 1, 2, (13.0, 5.4)
    else:
        nrows, ncols, figsize = 2, 2, (13.0, 9.0)

    figure, grid = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    flat_axes = [ax for row in grid for ax in row]
    for ax, key in zip(flat_axes, chosen_panels):
        renderers[key](ax)
    for unused in flat_axes[n_panels:]:
        unused.set_visible(False)

    benchmark_id = payload.get("manifest", {}).get("benchmark_id", "unknown benchmark")
    examples = runs[0]["aggregate"].get("micro_accounting", {}).get("examples")
    if examples is None:
        examples = runs[0]["aggregate"]["whole_span_aar_mean"].get("examples", "?")
    sample_counts = {run.get("sampling", {}).get("num_samples") for run in runs}
    samples = sample_counts.pop() if len(sample_counts) == 1 else "mixed"
    single_row = nrows == 1
    figure.suptitle(
        title or (
            "CDR-H3 length-free benchmark comparison"
            if track == "length_free"
            else "CDR-H3 fixed-length benchmark comparison"
        ),
        fontsize=15 if single_row else 16,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.92 if single_row else 0.945,
        f"{benchmark_id} · {examples} frameworks · {samples} samples/framework",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    handles, labels = [], []
    for ax in flat_axes[:n_panels]:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        figure.legend(
            handles,
            labels,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.88 if single_row else 0.922),
            ncols=min(len(handles), 6),
            fontsize=9.5,
        )
    if is_development_artifact(payload):
        figure.text(
            0.5,
            0.015,
            "DEVELOPMENT / VALIDATION SMOKE — NOT A FINAL BENCHMARK CLAIM",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#A32121",
        )
    top_rect = 0.82 if single_row else 0.89
    figure.tight_layout(rect=(0.02, 0.045, 0.98, top_rect))
    return figure


def save_comparison_figure(
    payload: dict[str, Any],
    output: str | Path,
    *,
    title: str | None = None,
    position_bins: int = 11,
    arms: list[str] | None = None,
    panels: list[str] | None = None,
) -> Path:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = build_figure(
        payload, title=title, position_bins=position_bins, arms=arms, panels=panels
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a matched benchmark dashboard from benchmark/scorer.py output."
    )
    parser.add_argument("--scores", required=True, help="Shared benchmark score JSON")
    parser.add_argument("--output", required=True, help="Output figure path (for example .png or .pdf)")
    parser.add_argument(
        "--arms",
        action="append",
        default=None,
        help="Comma-separated or repeatable arm labels to include (in order), e.g. mlm_s42,ar_s42,iglm",
    )
    parser.add_argument(
        "--panels",
        action="append",
        default=None,
        help="Panels to render: A-D or names (length_free: quality,length_error,recovery,tradeoff; "
             "fixed_native_length: recovery,length,position,tradeoff)",
    )
    parser.add_argument("--title", default=None, help="Optional figure title")
    parser.add_argument(
        "--position-bins",
        type=int,
        default=11,
        help="Number of normalized-position bins (default: 11)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = load_scores(args.scores)
    output = save_comparison_figure(
        payload,
        args.output,
        title=args.title,
        position_bins=args.position_bins,
        arms=args.arms,
        panels=args.panels,
    )
    print(f"Saved benchmark comparison figure: {output}")


if __name__ == "__main__":
    main()
