"""Bayesian online changepoint detection (Adams & MacKay 2007), from scratch.

Online detection as belief updating, not a threshold trick. At each step we keep a
distribution over the run length, how long ago the last change was, and update it:

- GROWTH:      every active run length can extend by one, weighted by how well the new
               point fits that run's predictive and by (1 - hazard).
- CHANGEPOINT: or a change just happened and the run length resets to 0, weighted by
               the hazard.

The observation model is Normal with unknown mean and variance (a Normal-Gamma prior),
so the predictive is a Student-t and the method handles both mean and variance shifts.
At a break the posterior mass collapses onto SHORT run lengths and the MAP run length
drops to zero, then climbs again; we read off P(run length <= short_window) as "a change
just happened". (P(run length = 0) itself is pinned at the hazard under a constant hazard,
so it is the collapse onto small run lengths, not that single cell, that signals a break.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from src._typing import FloatArray, IntArray
from src.detectors.base import DetectionResult


@dataclass
class BOCPDResult:
    """Full output, for the classic run-length heatmap as well as alarms."""

    p_change: FloatArray  # P(run length <= short_window): a change just happened
    map_run_length: IntArray  # argmax run length at each step
    run_length: FloatArray  # posterior matrix [t, r], for the heatmap


def bocpd(
    y: FloatArray,
    hazard_lambda: float = 250.0,
    short_window: int = 5,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> BOCPDResult:
    """Run the forward run-length filter. Constant hazard ``1 / hazard_lambda``.

    ``p_change[t] = P(run length <= short_window)``: near zero inside a stable regime,
    close to one just after a break, when the posterior collapses onto short runs.
    """
    n = len(y)
    hazard = 1.0 / hazard_lambda
    rl = np.zeros((n + 1, n + 1))
    rl[0, 0] = 1.0
    p_change = np.zeros(n)
    map_run_length = np.zeros(n, dtype=np.int_)

    # Sufficient statistics for each currently active run length.
    mu = np.array([mu0])
    kappa = np.array([kappa0])
    alpha = np.array([alpha0])
    beta = np.array([beta0])

    for t in range(1, n + 1):
        x = y[t - 1]
        scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        pred = stats.t.pdf(x, df=2.0 * alpha, loc=mu, scale=scale)

        prev = rl[t - 1, :t]
        rl[t, 1 : t + 1] = prev * pred * (1.0 - hazard)
        rl[t, 0] = np.sum(prev * pred * hazard)
        rl[t, : t + 1] /= np.sum(rl[t, : t + 1])

        p_change[t - 1] = float(np.sum(rl[t, : short_window + 1]))
        map_run_length[t - 1] = int(np.argmax(rl[t, : t + 1]))

        # Update conjugate parameters, then prepend the prior for the new run length 0.
        new_mu = (kappa * mu + x) / (kappa + 1.0)
        new_kappa = kappa + 1.0
        new_alpha = alpha + 0.5
        new_beta = beta + 0.5 * kappa * (x - mu) ** 2 / (kappa + 1.0)
        mu = np.concatenate(([mu0], new_mu))
        kappa = np.concatenate(([kappa0], new_kappa))
        alpha = np.concatenate(([alpha0], new_alpha))
        beta = np.concatenate(([beta0], new_beta))

    return BOCPDResult(p_change, map_run_length, rl)


def bocpd_detect(
    y: FloatArray,
    hazard_lambda: float = 250.0,
    threshold: float = 0.50,
    short_window: int = 5,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> DetectionResult:
    """Alarm on a rising edge of P(change just happened) past ``threshold``.

    The first ``2 * short_window`` points are a burn-in: every series "starts fresh", so
    the opening looks like a change and should not count as an alarm.
    """
    result = bocpd(y, hazard_lambda, short_window, mu0, kappa0, alpha0, beta0)
    p = result.p_change
    above = p > threshold
    rising = above & np.concatenate(([False], ~above[:-1]))
    burn_in = 2 * short_window
    alarms = [int(t) for t in np.flatnonzero(rising) if t >= burn_in]
    return DetectionResult(alarms, p, name="BOCPD")
