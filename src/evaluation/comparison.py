"""The arena: one measured comparison of every detector against the planted breaks.

Scores the moving average, the raw threshold, CUSUM, BOCPD, and PELT on the two numbers
that matter, detection delay (against a planted mean shift) and false-alarm rate (on a
no-change control), and traces the delay-versus-false-alarm tradeoff for the two knobs
that have one. The headline it protects: at a matched false-alarm rate CUSUM detects far
sooner than the moving average, so the moving average loses on the tradeoff, not on a
single example.

Run it with ``make arena`` (``python -m src.evaluation.comparison``). It prints a table
and writes outputs/data/arena_summary.json plus two figures under outputs/figures/.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src._typing import FloatArray
from src.config import Config, load_config
from src.data import generate
from src.detectors.base import DetectionResult
from src.detectors.bocpd import bocpd_detect
from src.detectors.cusum import cusum_detect
from src.detectors.moving_average import ma_detect, raw_threshold_detect
from src.detectors.pelt import pelt
from src.evaluation.delay_falsealarm import (
    average_run_length,
    false_alarm_rate,
    score_offline,
    score_online,
)
from src.evaluation.roc_of_monitoring import TradeoffCurve, delay_at_fa, tradeoff_curve
from src.visualisation import plot_scores, plot_tradeoff, save_fig

OnlineFn = Callable[[FloatArray], DetectionResult]

CUSUM_H_SWEEP = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0)
MA_K_SWEEP = (0.5, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
TARGET_FA = 0.002

FIG_DIR = Path("outputs/figures")
DATA_DIR = Path("outputs/data")


@dataclass
class DetectorScore:
    name: str
    mean_delay: float
    false_alarm_rate: float
    arl0: float
    detected_fraction: float


@dataclass
class ArenaResult:
    scores: list[DetectorScore]
    cusum_curve: TradeoffCurve
    ma_curve: TradeoffCurve
    changepoint: int
    n: int
    target_fa: float
    cusum_delay_at_target: float
    ma_delay_at_target: float


def _change_series(cfg: Config, seeds: range) -> list[FloatArray]:
    cp = cfg.mean_shift.location
    return [
        generate.mean_shift(cfg.n, cp, cfg.mean_shift.delta, cfg.noise_sd, seed=s).y for s in seeds
    ]


def _null_series(cfg: Config, seeds: range) -> list[FloatArray]:
    return [generate.no_change(cfg.n, cfg.noise_sd, seed=s).y for s in seeds]


def _score_online(
    name: str,
    detect: OnlineFn,
    change: list[FloatArray],
    null: list[FloatArray],
    changepoint: int,
    max_delay: float,
) -> DetectorScore:
    online = [score_online(detect(y).alarms, changepoint) for y in change]
    delays = [min(s.delay, max_delay) for s in online]
    detected = [1.0 if s.detected else 0.0 for s in online]
    fa = [false_alarm_rate(detect(y).alarms, len(y)) for y in null]
    arl = [average_run_length(detect(y).alarms, len(y)) for y in null]
    finite_arl = [a for a in arl if np.isfinite(a)]
    return DetectorScore(
        name=name,
        mean_delay=float(np.mean(delays)),
        false_alarm_rate=float(np.mean(fa)),
        arl0=float(np.mean(finite_arl)) if finite_arl else float("inf"),
        detected_fraction=float(np.mean(detected)),
    )


def _score_pelt(
    cfg: Config,
    change: list[FloatArray],
    null: list[FloatArray],
    changepoint: int,
    max_delay: float,
) -> DetectorScore:
    penalty = cfg.detectors.pelt_penalty
    tol = cfg.arena.tolerance
    delays: list[float] = []
    detected: list[float] = []
    for y in change:
        result = score_offline(pelt(y, penalty), [changepoint], tol)
        delays.append(min(result.mean_delay, max_delay))
        detected.append(1.0 if result.detected_fraction > 0 else 0.0)
    fa = [score_offline(pelt(y, penalty), [], tol).spurious / len(y) for y in null]
    fa_mean = float(np.mean(fa))
    return DetectorScore(
        name="PELT",
        mean_delay=float(np.mean(delays)),
        false_alarm_rate=fa_mean,
        arl0=float("inf") if fa_mean == 0 else 1.0 / fa_mean,
        detected_fraction=float(np.mean(detected)),
    )


def _online_detectors(cfg: Config) -> list[tuple[str, OnlineFn]]:
    d = cfg.detectors
    baseline = cfg.baseline_n

    def run_ma(y: FloatArray) -> DetectionResult:
        return ma_detect(y, d.ma_window, d.ma_k, baseline)

    def run_raw(y: FloatArray) -> DetectionResult:
        return raw_threshold_detect(y, d.raw_k, baseline)

    def run_cusum(y: FloatArray) -> DetectionResult:
        return cusum_detect(y, d.cusum_k, d.cusum_h, baseline)

    def run_bocpd(y: FloatArray) -> DetectionResult:
        return bocpd_detect(y, d.bocpd_lambda, d.bocpd_threshold)

    return [
        ("MA", run_ma),
        ("raw threshold", run_raw),
        ("CUSUM", run_cusum),
        ("BOCPD", run_bocpd),
    ]


def run_arena(cfg: Config | None = None) -> ArenaResult:
    """Score every detector and trace the two tradeoff curves."""
    cfg = cfg or load_config()
    seeds = range(cfg.arena.n_seeds)
    null_seeds = range(10_000, 10_000 + cfg.arena.n_seeds)
    change = _change_series(cfg, seeds)
    null = _null_series(cfg, null_seeds)
    cp = cfg.mean_shift.location
    max_delay = float(cfg.n - cp)

    scores = [
        _score_online(name, detect, change, null, cp, max_delay)
        for name, detect in _online_detectors(cfg)
    ]
    scores.append(_score_pelt(cfg, change, null, cp, max_delay))

    d = cfg.detectors
    baseline = cfg.baseline_n
    cusum_curve = tradeoff_curve(
        "CUSUM",
        lambda y, h: cusum_detect(y, d.cusum_k, h, baseline),
        CUSUM_H_SWEEP,
        change,
        null,
        cp,
        max_delay,
    )
    ma_curve = tradeoff_curve(
        "MA",
        lambda y, k: ma_detect(y, d.ma_window, k, baseline),
        MA_K_SWEEP,
        change,
        null,
        cp,
        max_delay,
    )

    return ArenaResult(
        scores=scores,
        cusum_curve=cusum_curve,
        ma_curve=ma_curve,
        changepoint=cp,
        n=cfg.n,
        target_fa=TARGET_FA,
        cusum_delay_at_target=delay_at_fa(cusum_curve, TARGET_FA),
        ma_delay_at_target=delay_at_fa(ma_curve, TARGET_FA),
    )


def _finite(x: float) -> float | None:
    """JSON has no Infinity: map non-finite values to null."""
    return x if np.isfinite(x) else None


def _curve_dict(curve: TradeoffCurve) -> dict[str, list[float]]:
    return {
        "thresholds": curve.thresholds.tolist(),
        "false_alarm_rate": curve.false_alarm_rate.tolist(),
        "mean_delay": curve.mean_delay.tolist(),
    }


def save_summary(result: ArenaResult) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "changepoint": result.changepoint,
        "n": result.n,
        "target_fa": result.target_fa,
        "cusum_delay_at_target": result.cusum_delay_at_target,
        "ma_delay_at_target": result.ma_delay_at_target,
        "scores": [
            {**asdict(s), "arl0": _finite(s.arl0), "mean_delay": _finite(s.mean_delay)}
            for s in result.scores
        ],
        "cusum_curve": _curve_dict(result.cusum_curve),
        "ma_curve": _curve_dict(result.ma_curve),
    }
    path = DATA_DIR / "arena_summary.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def main() -> None:
    result = run_arena()
    print(
        f"\nArena: mean shift of delta at t={result.changepoint}, n={result.n}, "
        f"averaged over seeds.\n"
    )
    header = f"{'detector':<16}{'delay':>10}{'FA rate':>12}{'ARL0':>10}{'detected':>11}"
    print(header)
    print("-" * len(header))
    for s in result.scores:
        print(
            f"{s.name:<16}{s.mean_delay:>10.2f}{s.false_alarm_rate:>12.4f}"
            f"{s.arl0:>10.0f}{s.detected_fraction:>11.0%}"
        )
    print(
        f"\nAt a matched false-alarm rate of {result.target_fa}: "
        f"CUSUM delay {result.cusum_delay_at_target:.2f} vs "
        f"moving-average delay {result.ma_delay_at_target:.2f} periods. "
        "The moving average loses on the tradeoff, not on one example."
    )

    summary = save_summary(result)
    fig_tradeoff = save_fig(
        plot_tradeoff([result.cusum_curve, result.ma_curve]),
        FIG_DIR / "05_arena_tradeoff.png",
    )
    fig_scores = save_fig(
        plot_scores(
            [s.name for s in result.scores],
            [s.mean_delay for s in result.scores],
            [s.false_alarm_rate for s in result.scores],
        ),
        FIG_DIR / "05_arena_scores.png",
    )
    print(f"\nWrote {summary}\n      {fig_tradeoff}\n      {fig_scores}")


if __name__ == "__main__":
    main()
