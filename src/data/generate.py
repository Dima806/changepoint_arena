"""Series with PLANTED changepoints.

Because we place the breaks ourselves, every detector's timeliness and false alarms
can be measured against known ground truth. Three break kinds occur in practice:

- ``mean``:     a level change (a price moves, a logging bug halves a metric)
- ``variance``: a stability change (a pipeline gets noisier)
- ``trend``:    a slope change (demand turns)

plus a clean no-change control, a multi-break series for the offline/arena work, and a
spike-plus-shift series that shows an anomaly (transient) next to a changepoint
(persistent). A changepoint is NOT an anomaly: the spike returns to baseline, the shift
does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src._typing import FloatArray


@dataclass
class PlantedSeries:
    """A generated series together with the ground truth we planted."""

    y: FloatArray
    changepoints: list[int] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    anomalies: list[int] = field(default_factory=list)
    name: str = ""


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def mean_shift(
    n: int, location: int, delta: float, noise_sd: float = 1.0, seed: int = 0
) -> PlantedSeries:
    """Flat noisy series that steps to a new level at ``location`` and stays there."""
    y = _rng(seed).normal(0.0, noise_sd, n)
    y[location:] += delta
    return PlantedSeries(y, [location], ["mean"], name="mean_shift")


def variance_shift(
    n: int, location: int, factor: float, noise_sd: float = 1.0, seed: int = 0
) -> PlantedSeries:
    """Mean stays put; the noise sd is multiplied by ``factor`` from ``location`` on."""
    rng = _rng(seed)
    y = rng.normal(0.0, noise_sd, n)
    y[location:] = rng.normal(0.0, noise_sd * factor, n - location)
    return PlantedSeries(y, [location], ["variance"], name="variance_shift")


def trend_change(
    n: int, location: int, slope: float, noise_sd: float = 1.0, seed: int = 0
) -> PlantedSeries:
    """Flat before ``location``, then a linear trend of the given ``slope``."""
    y = _rng(seed).normal(0.0, noise_sd, n)
    ramp = np.arange(1, n - location + 1, dtype=float) * slope
    y[location:] += ramp
    return PlantedSeries(y, [location], ["trend"], name="trend_change")


def no_change(n: int, noise_sd: float = 1.0, seed: int = 0) -> PlantedSeries:
    """A control with no break at all: every alarm here is a false alarm."""
    return PlantedSeries(_rng(seed).normal(0.0, noise_sd, n), name="no_change")


def multi_mean_shifts(
    n: int,
    locations: list[int],
    deltas: list[float],
    noise_sd: float = 1.0,
    seed: int = 0,
) -> PlantedSeries:
    """Several level changes in one series, for offline recovery and the arena."""
    y = _rng(seed).normal(0.0, noise_sd, n)
    for location, delta in zip(locations, deltas, strict=True):
        y[location:] += delta
    return PlantedSeries(y, list(locations), ["mean"] * len(locations), name="multi")


def spike_and_shift(
    n: int,
    spike_location: int,
    spike_size: float,
    shift_location: int,
    shift_delta: float,
    noise_sd: float = 1.0,
    seed: int = 0,
) -> PlantedSeries:
    """One transient spike (an anomaly) and one persistent step (a changepoint)."""
    y = _rng(seed).normal(0.0, noise_sd, n)
    y[spike_location] += spike_size
    y[shift_location:] += shift_delta
    return PlantedSeries(
        y,
        changepoints=[shift_location],
        kinds=["mean"],
        anomalies=[spike_location],
        name="spike_and_shift",
    )
