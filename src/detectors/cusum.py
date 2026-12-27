"""CUSUM: the classic sequential detector, from scratch.

One idea: accumulate the running evidence that the mean has departed from where it
should be. Each step adds the standardized deviation (minus a slack ``k`` that absorbs
ordinary noise) to a running sum that is floored at zero. Evidence for a real shift adds
up; noise cancels. When the sum crosses the decision interval ``h`` we alarm and reset.

Two sums run at once (``s_hi`` for upward shifts, ``s_lo`` for downward), so either
direction is caught. The single bound ``h`` is the delay/false-alarm dial: raise it and
alarms get rarer but later, lower it and they get earlier but noisier.
"""

from __future__ import annotations

import numpy as np

from src._typing import FloatArray
from src.detectors.base import DetectionResult


def cusum_detect(
    y: FloatArray,
    k: float = 0.5,
    h: float = 5.0,
    baseline_n: int = 80,
    mu0: float | None = None,
    sigma0: float | None = None,
) -> DetectionResult:
    """Two-sided tabular CUSUM on the standardized series.

    ``k`` and ``h`` are in standard-deviation units. ``mu0``/``sigma0`` default to the
    mean and sd of the first ``baseline_n`` points (the pre-change reference).
    """
    ref = y[:baseline_n]
    mu = float(ref.mean()) if mu0 is None else mu0
    sd = float(ref.std()) if sigma0 is None else sigma0
    if sd <= 0:
        sd = 1.0
    z = (y - mu) / sd

    s_hi = 0.0
    s_lo = 0.0
    stat = np.zeros(len(y))
    alarms: list[int] = []
    for t in range(len(y)):
        s_hi = max(0.0, s_hi + z[t] - k)
        s_lo = max(0.0, s_lo - z[t] - k)
        stat[t] = max(s_hi, s_lo)
        if s_hi > h or s_lo > h:
            alarms.append(t)
            s_hi = 0.0
            s_lo = 0.0
    return DetectionResult(alarms, stat, name="CUSUM")
