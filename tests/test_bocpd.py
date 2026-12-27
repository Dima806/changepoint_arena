"""BOCPD's change probability tracks a planted break (demonstrated, lenient)."""

from __future__ import annotations

import numpy as np

from src.data import generate
from src.detectors.bocpd import bocpd, bocpd_detect
from src.evaluation.delay_falsealarm import INF, detection_delay


def test_bocpd_detects_a_strong_shift_soon():
    delays = []
    for seed in range(6):
        y = generate.mean_shift(800, 400, 4.0, 1.0, seed=seed).y
        delay = detection_delay(bocpd_detect(y, 250.0, 0.5).alarms, 400)
        assert delay != INF
        delays.append(delay)
    assert np.mean(delays) < 20.0


def test_run_length_collapses_at_the_break():
    y = generate.mean_shift(600, 300, 4.0, 1.0, seed=1).y
    result = bocpd(y, 250.0)
    # Just before the break the MAP run length is long; soon after it has collapsed.
    assert result.map_run_length[295] > 50
    assert result.map_run_length[320] < 30
