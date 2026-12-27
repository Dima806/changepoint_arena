"""The moving-average baseline: the monitoring most teams actually use.

Two variants, both built to fail in a measurable way:

- the SMOOTHED line with a threshold: smoothing trades responsiveness for stability by
  construction, so a step change surfaces only after the window fills, and the lag grows
  with the window. It almost never false-alarms; it is just LATE.
- the RAW-metric threshold: it reacts instantly but fires on ordinary noise, so it either
  cries wolf or sits so wide it misses the shift.

Neither can get both low delay and low false alarms. That is the whole point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src._typing import FloatArray
from src.detectors.base import DetectionResult


def moving_average(y: FloatArray, window: int) -> FloatArray:
    """Trailing (causal) moving average, with partial windows at the start."""
    return pd.Series(y).rolling(window, min_periods=1).mean().to_numpy()


def _baseline(y: FloatArray, baseline_n: int) -> tuple[float, float]:
    ref = y[:baseline_n]
    mu0 = float(ref.mean())
    sigma0 = float(ref.std())
    return mu0, (sigma0 if sigma0 > 0 else 1.0)


def ma_detect(y: FloatArray, window: int, k: float, baseline_n: int = 80) -> DetectionResult:
    """Alarm when the smoothed line departs from its reference by more than k*sigma0.

    After an alarm the reference is re-anchored to the current smoothed level, so the
    detector can still catch a later change. On a step of size ``delta`` the smoothed
    line reaches ``k * sigma0`` only after about ``k * sigma0 * window / delta`` points:
    the lag is linear in the window.
    """
    smoothed = moving_average(y, window)
    mu0, sigma0 = _baseline(y, baseline_n)
    threshold = k * sigma0
    reference = mu0
    alarms: list[int] = []
    for t in range(len(y)):
        if abs(smoothed[t] - reference) > threshold:
            alarms.append(t)
            reference = float(smoothed[t])
    return DetectionResult(alarms, smoothed, name=f"MA(w={window})")


def raw_threshold_detect(y: FloatArray, k: float, baseline_n: int = 80) -> DetectionResult:
    """Alarm whenever the raw value leaves a k*sigma0 band around the baseline mean.

    Instant but trigger-happy: on a no-change series it fires about 2*(1-Phi(k)) of the
    time, which is exactly the "cries wolf" failure.
    """
    mu0, sigma0 = _baseline(y, baseline_n)
    dev = np.abs(y - mu0)
    alarms = [int(t) for t in np.flatnonzero(dev > k * sigma0)]
    return DetectionResult(alarms, dev, name="raw threshold")
