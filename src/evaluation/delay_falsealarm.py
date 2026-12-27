"""Detection delay and false-alarm rate, measured against the planted breaks.

The two numbers that actually matter:

- DETECTION DELAY: periods from the true break to the first alarm. For an online
  detector that is the first alarm at or after the break; for an offline method (PELT)
  it is how far the nearest estimated break sits from the true one.
- FALSE-ALARM RATE: alarms raised when nothing changed. Measured on a no-change control
  series, where every alarm is by definition false. Its reciprocal is the average run
  length to a false alarm (ARL0): high is good.

These primitives are deliberately small; the arena in ``comparison`` aggregates them over
many seeds, and ``roc_of_monitoring`` sweeps a threshold to trace the tradeoff.
"""

from __future__ import annotations

from dataclasses import dataclass

INF = float("inf")


@dataclass
class OnlineScore:
    """One online run against a series with a single planted break."""

    delay: float  # first alarm at/after the break, minus the break (INF if missed)
    detected: bool


@dataclass
class OfflineScore:
    """One offline run (estimated breaks vs the planted ones)."""

    mean_delay: float  # mean |estimated - true| over matched breaks (INF if none matched)
    detected_fraction: float
    spurious: int  # estimated breaks not matched to any true break


def detection_delay(alarms: list[int], changepoint: int) -> float:
    """First alarm at or after ``changepoint``, minus it. INF if there is none."""
    after = [a for a in alarms if a >= changepoint]
    return float(min(after) - changepoint) if after else INF


def false_alarm_rate(alarms: list[int], n: int) -> float:
    """Alarms per point. Intended for a no-change series (every alarm is false)."""
    return len(alarms) / n


def average_run_length(alarms: list[int], n: int) -> float:
    """Mean number of points between false alarms on a no-change series (ARL0)."""
    return n / len(alarms) if alarms else INF


def score_online(alarms: list[int], changepoint: int) -> OnlineScore:
    delay = detection_delay(alarms, changepoint)
    return OnlineScore(delay=delay, detected=delay != INF)


def score_offline(
    estimated: list[int], true_changepoints: list[int], tolerance: int
) -> OfflineScore:
    """Match each true break to the nearest estimated one within ``tolerance``."""
    matched_delays: list[float] = []
    used: set[int] = set()
    for cp in true_changepoints:
        best: int | None = None
        best_dist = tolerance + 1
        for i, est in enumerate(estimated):
            if i in used:
                continue
            dist = abs(est - cp)
            if dist <= tolerance and dist < best_dist:
                best_dist = dist
                best = i
        if best is not None:
            used.add(best)
            matched_delays.append(float(best_dist))
    detected_fraction = len(matched_delays) / len(true_changepoints) if true_changepoints else 0.0
    mean_delay = sum(matched_delays) / len(matched_delays) if matched_delays else INF
    spurious = len(estimated) - len(used)
    return OfflineScore(mean_delay, detected_fraction, spurious)
