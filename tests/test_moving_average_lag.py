"""The moving average detects a step change about a window late, and the lag grows."""

from __future__ import annotations

import numpy as np

from src.data import generate
from src.detectors.moving_average import ma_detect
from src.evaluation.delay_falsealarm import detection_delay

N, CP, DELTA, K, BASELINE = 1500, 500, 3.0, 1.5, 80
SEEDS = range(8)


def _mean_delay(window: int) -> float:
    delays = []
    for seed in SEEDS:
        y = generate.mean_shift(N, CP, DELTA, 1.0, seed=seed).y
        delays.append(detection_delay(ma_detect(y, window, K, BASELINE).alarms, CP))
    return float(np.mean(delays))


def test_lag_is_on_the_order_of_the_window():
    # Theory: delay ~ k * sigma * window / delta, here ~ 0.5 * window.
    for window in (20, 50, 100):
        delay = _mean_delay(window)
        assert 0.25 * window <= delay <= 1.1 * window


def test_lag_grows_with_the_window():
    short, medium, long = _mean_delay(20), _mean_delay(50), _mean_delay(100)
    assert short < medium < long
