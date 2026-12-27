"""Shared plotting helpers, so every figure in the arena reads as one system.

Static matplotlib PNGs for the notebooks, the app, and the arena. Colours come from a
validated, colourblind-safe categorical palette used in fixed order; series carry direct
labels and legends (never colour alone); grid and axes are recessive; negatives use an
ASCII hyphen. One light mode is enough for a static image.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src._typing import FloatArray
from src.detectors.base import DetectionResult
from src.detectors.bocpd import BOCPDResult
from src.evaluation.roc_of_monitoring import TradeoffCurve

# Validated palette (light surface #ffffff).
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DATA = "#8a8a8a"
BREAK = "#191919"
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#008a17"
VIOLET = "#6a4ce2"
RED = "#ec4647"

# One colour per detector, assigned once and reused everywhere.
DETECTOR_COLOR = {
    "MA": ORANGE,
    "raw threshold": RED,
    "CUSUM": BLUE,
    "BOCPD": VIOLET,
    "PELT": GREEN,
}


def _color_for(name: str) -> str:
    for key, color in DETECTOR_COLOR.items():
        if name.startswith(key):
            return color
    return BLUE


def apply_style() -> None:
    """Install the house matplotlib style (idempotent)."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 11,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "lines.linewidth": 1.6,
        }
    )


apply_style()


def save_fig(fig: Figure, path: str | Path, close: bool = True) -> Path:
    """Save a figure as a PNG and (by default) close it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if close:
        plt.close(fig)
    return out


def _mark_breaks(ax: plt.Axes, changepoints: list[int], label: str = "true break") -> None:
    for i, cp in enumerate(changepoints):
        ax.axvline(
            cp,
            color=BREAK,
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
            label=label if i == 0 else None,
            zorder=1,
        )


def _mark_anomalies(ax: plt.Axes, anomalies: list[int]) -> None:
    for i, a in enumerate(anomalies):
        ax.axvline(
            a,
            color=RED,
            linestyle=":",
            linewidth=1.3,
            alpha=0.8,
            label="anomaly (spike)" if i == 0 else None,
            zorder=1,
        )


def plot_series(
    y: FloatArray,
    changepoints: list[int] | None = None,
    anomalies: list[int] | None = None,
    title: str = "",
    ylabel: str = "metric",
) -> Figure:
    """The raw series with the planted truth marked."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(y, color=DATA, linewidth=0.9, label="metric")
    if changepoints:
        _mark_breaks(ax, changepoints)
    if anomalies:
        _mark_anomalies(ax, anomalies)
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel(ylabel)
    ax.margins(x=0.01)
    if changepoints or anomalies:
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_detector(
    y: FloatArray,
    result: DetectionResult,
    changepoints: list[int] | None = None,
    threshold: float | None = None,
    stat_label: str = "statistic",
    title: str = "",
    mark: str = "first",
) -> Figure:
    """Two panels: the series with alarms on top, the running statistic below.

    ``mark='first'`` shows only the first alarm at or after each break (the detection);
    ``mark='all'`` shows every alarm (use it to expose a trigger-happy baseline).
    """
    color = _color_for(result.name)
    changepoints = changepoints or []
    has_stat = result.stat is not None
    if has_stat:
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(9, 4.6), height_ratios=[2, 1], sharex=True
        )
    else:
        fig, ax_top = plt.subplots(figsize=(9, 3.4))

    ax_top.plot(y, color=DATA, linewidth=0.9, label="metric")
    _mark_breaks(ax_top, changepoints)

    if mark == "all":
        alarm_points = result.alarms
    else:
        alarm_points = []
        for cp in changepoints or [0]:
            after = [a for a in result.alarms if a >= cp]
            if after:
                alarm_points.append(min(after))
    for i, a in enumerate(alarm_points):
        ax_top.axvline(
            a,
            color=color,
            linewidth=1.2,
            alpha=0.55,
            label=f"{result.name} alarm" if i == 0 else None,
            zorder=2,
        )
    ax_top.set_title(title)
    ax_top.set_ylabel("metric")
    ax_top.margins(x=0.01)
    ax_top.legend(loc="upper left", ncol=3)

    if has_stat and result.stat is not None:
        ax_bot.plot(result.stat, color=color, linewidth=1.4, label=stat_label)
        if threshold is not None:
            ax_bot.axhline(threshold, color=INK2, linestyle="--", linewidth=1.1, label="threshold")
        _mark_breaks(ax_bot, changepoints, label="")
        ax_bot.set_ylabel(stat_label)
        ax_bot.set_xlabel("time")
        ax_bot.legend(loc="upper left", ncol=2)
    else:
        ax_top.set_xlabel("time")

    fig.tight_layout()
    return fig


def plot_tradeoff(
    curves: list[TradeoffCurve],
    title: str = "Delay vs false-alarm tradeoff",
) -> Figure:
    """Mean detection delay against false-alarm rate; one line per detector.

    Lower and more to the left is better. A curve that sits below another dominates it:
    less delay at the same false-alarm rate.
    """
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    for curve in curves:
        color = _color_for(curve.name)
        order = np.argsort(curve.false_alarm_rate)
        fa = curve.false_alarm_rate[order]
        delay = curve.mean_delay[order]
        ax.plot(fa, delay, color=color, marker="o", markersize=5, label=curve.name)
        ax.annotate(
            curve.name,
            xy=(fa[-1], delay[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=color,
            fontsize=10,
            va="center",
            fontweight="bold",
        )
    ax.set_xlabel("false-alarm rate (alarms per point, no-change series)")
    ax.set_ylabel("mean detection delay (periods)")
    ax.set_title(title)
    ax.margins(x=0.08)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_runlength(
    result: BOCPDResult,
    changepoints: list[int] | None = None,
    title: str = "BOCPD run-length posterior",
    max_run: int | None = None,
) -> Figure:
    """The classic BOCPD picture: P(run length) over time, with the MAP path."""
    rl = result.run_length
    n = rl.shape[0] - 1
    top = max_run or int(np.max(result.map_run_length) * 1.1 + 5)
    grid = rl[1 : n + 1, : top + 1].T
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.grid(False)
    ax.imshow(
        np.sqrt(grid),
        origin="lower",
        aspect="auto",
        cmap="Blues",
        extent=(0, n, 0, top),
        interpolation="nearest",
    )
    ax.plot(
        np.arange(n),
        result.map_run_length,
        color=ORANGE,
        linewidth=1.3,
        label="MAP run length",
    )
    for i, cp in enumerate(changepoints or []):
        ax.axvline(
            cp,
            color=RED,
            linestyle="--",
            linewidth=1.2,
            label="true break" if i == 0 else None,
        )
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel("run length since last change")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_scores(
    names: list[str],
    delays: list[float],
    fa_rates: list[float],
    title: str = "Arena: delay and false alarms by detector",
) -> Figure:
    """Two small-multiple bar panels (never a dual axis): delay, then false-alarm rate."""
    colors = [_color_for(name) for name in names]
    fig, (ax_d, ax_f) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, values, label in (
        (ax_d, delays, "mean detection delay (periods)"),
        (ax_f, fa_rates, "false-alarm rate (per point)"),
    ):
        ax.bar(names, values, color=colors, width=0.62)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for i, v in enumerate(values):
            ax.annotate(
                f"{v:.3g}",
                xy=(i, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=INK,
            )
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig
