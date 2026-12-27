"""PELT: offline optimal partitioning, from scratch.

Retrospective detection: given the whole series, find the set of changepoints that best
explains it under a penalty per added break. We minimise

    sum over segments of cost(segment)  +  penalty * (number of changepoints)

with an L2 cost (sum of squared deviations from the segment mean, so breaks in the mean).
Optimal partitioning is the O(n^2) dynamic program; PELT adds a pruning step that removes
candidates that can never again be optimal, which keeps it near-linear in practice. The
greedy cousin, binary segmentation, is included for contrast. Validated against the
``ruptures`` library in the tests and in notebook 05.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src._typing import FloatArray


def _l2_cost(y: FloatArray) -> Callable[[int, int], float]:
    """Return a cost(a, b) closure for the L2 cost of segment ``y[a:b]``, in O(1)."""
    prefix = np.concatenate(([0.0], np.cumsum(y)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(y * y)))

    def cost(a: int, b: int) -> float:
        length = b - a
        total = prefix[b] - prefix[a]
        total_sq = prefix_sq[b] - prefix_sq[a]
        return float(total_sq - total * total / length)

    return cost


def _auto_penalty(y: FloatArray) -> float:
    """A BIC-like default: 2 * sigma^2 * log(n), with sigma from first differences."""
    sigma2 = float(np.var(np.diff(y)) / 2.0) if len(y) > 1 else 1.0
    sigma2 = max(sigma2, 1e-12)
    return 2.0 * sigma2 * float(np.log(len(y)))


def pelt(y: FloatArray, penalty: float = 0.0, min_size: int = 1) -> list[int]:
    """Optimal partitioning with PELT pruning. Returns interior changepoints.

    A changepoint is the index where a new segment begins, so it lines up with the
    planted ``location`` (where ``y[location:]`` changed). ``penalty <= 0`` picks the
    BIC-like default.
    """
    n = len(y)
    beta = penalty if penalty > 0 else _auto_penalty(y)
    cost = _l2_cost(y)

    f = np.full(n + 1, np.inf)
    f[0] = -beta
    last = np.zeros(n + 1, dtype=int)
    candidates = [0]

    for t in range(min_size, n + 1):
        best_value = np.inf
        best_s = 0
        for s in candidates:
            if t - s < min_size:
                continue
            value = f[s] + cost(s, t) + beta
            if value < best_value:
                best_value = value
                best_s = s
        f[t] = best_value
        last[t] = best_s
        # Prune: drop s that can never be optimal again (K = 0 for the L2 cost).
        candidates = [s for s in candidates if f[s] + cost(s, t) <= f[t]]
        candidates.append(t)

    breaks: list[int] = []
    t = n
    while t > 0:
        s = int(last[t])
        if s > 0:
            breaks.append(s)
        t = s
    return sorted(breaks)


def binary_segmentation(y: FloatArray, penalty: float = 0.0, min_size: int = 2) -> list[int]:
    """Greedy cousin: recursively take the single best split while it beats the penalty."""
    n = len(y)
    beta = penalty if penalty > 0 else _auto_penalty(y)
    cost = _l2_cost(y)
    breaks: list[int] = []

    def recurse(a: int, b: int) -> None:
        if b - a < 2 * min_size:
            return
        base = cost(a, b)
        best_gain = 0.0
        best_t: int | None = None
        for t in range(a + min_size, b - min_size + 1):
            gain = base - (cost(a, t) + cost(t, b))
            if gain > best_gain:
                best_gain = gain
                best_t = t
        if best_t is not None and best_gain > beta:
            breaks.append(best_t)
            recurse(a, best_t)
            recurse(best_t, b)

    recurse(0, n)
    return sorted(breaks)
