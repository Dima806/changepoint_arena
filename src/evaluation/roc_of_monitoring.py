"""The delay-versus-false-alarm tradeoff (the ARL view of monitoring).

A single detection example proves nothing: a detector that fires instantly also fires on
noise, and one that never false-alarms reacts slowly. The honest characterisation is the
whole curve traced by sweeping the detector's one knob (CUSUM's bound ``h``, the moving
average's threshold ``k``): each setting gives an average false-alarm rate (on no-change
series) and an average detection delay (on series with a planted break). A better detector
has a curve closer to the origin, lower delay at the same false-alarm rate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from src._typing import FloatArray
from src.detectors.base import DetectionResult
from src.evaluation.delay_falsealarm import detection_delay, false_alarm_rate

DetectFn = Callable[[FloatArray, float], DetectionResult]


@dataclass
class TradeoffCurve:
    """Delay and false-alarm rate at each setting of a detector's one knob."""

    name: str
    thresholds: FloatArray
    false_alarm_rate: FloatArray
    mean_delay: FloatArray


def tradeoff_curve(
    name: str,
    detect: DetectFn,
    thresholds: Sequence[float],
    change_series: Sequence[FloatArray],
    null_series: Sequence[FloatArray],
    changepoint: int,
    max_delay: float,
) -> TradeoffCurve:
    """Trace (false-alarm rate, mean delay) as ``detect``'s threshold varies.

    Delay is averaged over ``change_series`` (missed detections are capped at
    ``max_delay`` so the mean stays finite); false-alarm rate is averaged over the
    no-change ``null_series``.
    """
    fa_rates: list[float] = []
    delays: list[float] = []
    for threshold in thresholds:
        fa = [false_alarm_rate(detect(y, threshold).alarms, len(y)) for y in null_series]
        dly = [
            min(detection_delay(detect(y, threshold).alarms, changepoint), max_delay)
            for y in change_series
        ]
        fa_rates.append(float(np.mean(fa)))
        delays.append(float(np.mean(dly)))
    return TradeoffCurve(
        name=name,
        thresholds=np.asarray(thresholds, dtype=float),
        false_alarm_rate=np.asarray(fa_rates, dtype=float),
        mean_delay=np.asarray(delays, dtype=float),
    )


def delay_at_fa(curve: TradeoffCurve, target_fa: float) -> float:
    """Interpolate the mean delay a curve achieves at a given false-alarm rate.

    Points are sorted by false-alarm rate (which rises as the threshold loosens); the
    delay falls as the false-alarm rate rises, so this reads the delay a detector pays to
    hold ``target_fa``.
    """
    order = np.argsort(curve.false_alarm_rate)
    fa_sorted = curve.false_alarm_rate[order]
    delay_sorted = curve.mean_delay[order]
    return float(np.interp(target_fa, fa_sorted, delay_sorted))
