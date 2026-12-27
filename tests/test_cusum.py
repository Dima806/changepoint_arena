"""CUSUM flags a planted mean shift within a small delay."""

from __future__ import annotations

import numpy as np

from src.data import generate
from src.detectors.cusum import cusum_detect
from src.evaluation.delay_falsealarm import INF, detection_delay

N, CP, DELTA, K, H, BASELINE = 1200, 500, 3.0, 0.5, 8.0, 80


def test_cusum_detects_quickly_and_always():
    delays = []
    for seed in range(10):
        y = generate.mean_shift(N, CP, DELTA, 1.0, seed=seed).y
        delay = detection_delay(cusum_detect(y, K, H, BASELINE).alarms, CP)
        assert delay != INF
        delays.append(delay)
    assert np.mean(delays) < 10.0


def test_cusum_is_far_faster_than_a_moving_average():
    from src.detectors.moving_average import ma_detect

    y = generate.mean_shift(N, CP, DELTA, 1.0, seed=0).y
    cusum_delay = detection_delay(cusum_detect(y, K, H, BASELINE).alarms, CP)
    ma_delay = detection_delay(ma_detect(y, 50, 1.5, BASELINE).alarms, CP)
    assert cusum_delay < ma_delay
