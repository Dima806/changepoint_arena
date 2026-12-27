"""The changepoint methods beat the moving average on delay AND false alarms.

This is the project's reason to exist, so it is asserted two ways: CUSUM's delay-vs-
false-alarm tradeoff dominates the moving average's (lower delay at a matched false-alarm
rate), and PELT beats the moving average outright on both axes at a sensible operating
point.
"""

from __future__ import annotations

import numpy as np

from src.data import generate
from src.detectors.cusum import cusum_detect
from src.detectors.moving_average import ma_detect
from src.detectors.pelt import pelt
from src.evaluation.delay_falsealarm import (
    detection_delay,
    false_alarm_rate,
    score_offline,
)
from src.evaluation.roc_of_monitoring import delay_at_fa, tradeoff_curve

N, CP, DELTA, BASELINE = 1200, 500, 3.0, 80
SEEDS = range(20)
MAX_DELAY = float(N - CP)


def _series():
    change = [generate.mean_shift(N, CP, DELTA, 1.0, seed=s).y for s in SEEDS]
    null = [generate.no_change(N, 1.0, seed=10_000 + s).y for s in SEEDS]
    return change, null


def test_cusum_tradeoff_dominates_moving_average():
    change, null = _series()
    cusum_curve = tradeoff_curve(
        "CUSUM",
        lambda y, h: cusum_detect(y, 0.5, h, BASELINE),
        [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0],
        change,
        null,
        CP,
        MAX_DELAY,
    )
    ma_curve = tradeoff_curve(
        "MA",
        lambda y, k: ma_detect(y, 50, k, BASELINE),
        [0.5, 0.8, 1.0, 1.25, 1.5, 2.0],
        change,
        null,
        CP,
        MAX_DELAY,
    )
    target_fa = 0.002
    cusum_delay = delay_at_fa(cusum_curve, target_fa)
    ma_delay = delay_at_fa(ma_curve, target_fa)
    # At a matched false-alarm rate, CUSUM is far quicker.
    assert cusum_delay < 0.5 * ma_delay


def test_pelt_beats_moving_average_on_both_axes():
    change, null = _series()
    penalty = float(2.0 * np.log(N))

    pelt_delay = float(
        np.mean(
            [min(score_offline(pelt(y, penalty), [CP], 40).mean_delay, MAX_DELAY) for y in change]
        )
    )
    pelt_fa = float(np.mean([score_offline(pelt(y, penalty), [], 40).spurious / N for y in null]))

    ma_delay = float(
        np.mean([detection_delay(ma_detect(y, 50, 1.5, BASELINE).alarms, CP) for y in change])
    )
    ma_fa = float(
        np.mean([false_alarm_rate(ma_detect(y, 50, 1.5, BASELINE).alarms, N) for y in null])
    )

    assert pelt_delay < ma_delay
    assert pelt_fa <= ma_fa
