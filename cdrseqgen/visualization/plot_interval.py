"""Horizontal interval (forest) charts for effect sizes, contrasts, and uncertainty bounds.

Types & functions:
  * IntervalRow    -- one labelled point estimate with an inner CI and optional outer (family) CI.
  * draw_intervals -- render horizontal intervals onto an existing axes (composable entry point).
  * plot_intervals -- create a standalone figure, render intervals, and save via ``plot_style``.

Notes:
  * Supports both single confidence intervals (``ci``) and nested marginal + multiplicity-adjusted
    intervals (``ci`` + ``outer_ci``), rendered in top-to-bottom row order against an optional
    vertical reference line (default ``0.0``).
  * Rows with non-finite point estimates are skipped rather than plotted as zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from cdrseqgen.visualization import plot_style
import matplotlib.pyplot as plt


# --- Data Series ---------------------------------------------------------------------------------

def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _validate_bounds(name: str, label: str, bounds) -> None:
    if bounds is None:
        return
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"IntervalRow '{label}': {name} must be a (low, high) pair")
    low, high = bounds
    if _finite(low) and _finite(high) and low > high:
        raise ValueError(f"IntervalRow '{label}': {name} low ({low}) exceeds high ({high})")


@dataclass
class IntervalRow:
    """One horizontal interval row. `ci` is the inner interval; `outer_ci` is an optional wider band."""

    label: str
    point: float
    ci: tuple[float, float] | None = None
    outer_ci: tuple[float, float] | None = None
    color: str | None = None

    def __post_init__(self):
        _validate_bounds("ci", self.label, self.ci)
        _validate_bounds("outer_ci", self.label, self.outer_ci)


# --- Composable Axes Renderer (used by multi-panel figures) --------------------------------------

def draw_intervals(
    ax,
    rows,
    *,
    reference: float | None = 0.0,
    inner_color: str = "#276890",
    outer_color: str = "#abc1d1",
    point_color: str = "#173e55",
    point_size: float = 20,
) -> bool:
    """Draw horizontal intervals in top-to-bottom order. Returns True if anything was drawn."""
    drawable = [row for row in rows if _finite(row.point)]
    if not drawable:
        return False

    for index, row in enumerate(drawable):
        if row.outer_ci is not None and _finite(row.outer_ci[0]) and _finite(row.outer_ci[1]):
            ax.plot(
                [float(row.outer_ci[0]), float(row.outer_ci[1])],
                [index, index],
                color=outer_color,
                lw=5,
                solid_capstyle="butt",
            )
        if row.ci is not None and _finite(row.ci[0]) and _finite(row.ci[1]):
            ax.plot(
                [float(row.ci[0]), float(row.ci[1])],
                [index, index],
                color=row.color or inner_color,
                lw=2,
                solid_capstyle="butt",
            )
        ax.scatter(
            float(row.point),
            index,
            color=row.color or point_color,
            s=point_size,
            zorder=3,
        )

    ax.set_yticks(range(len(drawable)))
    ax.set_yticklabels([row.label for row in drawable])
    ax.invert_yaxis()
    if reference is not None and _finite(reference):
        ax.axvline(float(reference), color="gray", ls="--", lw=1)
    return True


# --- Standalone Figure Wrapper (save_dir/filename.png) -------------------------------------------

def plot_intervals(
    rows,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    percent_axis: str | None = None,
    reference: float | None = 0.0,
    save_dir: str = ".",
    filename: str = "intervals",
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
):
    """Standalone horizontal interval chart saved to `save_dir/filename.png`."""
    rows = list(rows)
    size = figsize or (9.0, max(3.0, len(rows) * 0.32 + 1.0))
    figure, ax = plt.subplots(figsize=size)
    if not draw_intervals(ax, rows, reference=reference):
        plot_style.empty_panel(ax, "No intervals to plot")
        plot_style.save_figure(figure, save_dir, filename, dpi=dpi)
        return None
    plot_style.style_axes(
        ax, title=title, xlabel=xlabel, percent_axis=percent_axis, grid="x"
    )
    figure.tight_layout()
    return plot_style.save_figure(figure, save_dir, filename, dpi=dpi)
