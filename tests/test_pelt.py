"""PELT recovers the planted break locations offline and matches ruptures."""

from __future__ import annotations

import numpy as np
import ruptures as rpt

from src.data import generate
from src.detectors.pelt import binary_segmentation, pelt

N = 1200
LOCATIONS = [300, 600, 900]
DELTAS = [3.0, -2.5, 4.0]
PENALTY = float(2.0 * np.log(N))


def _series():
    return generate.multi_mean_shifts(N, LOCATIONS, DELTAS, 1.0, seed=7).y


def test_pelt_recovers_planted_breaks():
    estimated = pelt(_series(), PENALTY)
    for cp in LOCATIONS:
        assert any(abs(est - cp) <= 5 for est in estimated)


def test_pelt_matches_ruptures_exactly():
    y = _series()
    mine = pelt(y, PENALTY)
    algo = rpt.Pelt(model="l2", min_size=1, jump=1).fit(y)
    reference = [b for b in algo.predict(pen=PENALTY) if b < N]
    assert mine == reference


def test_binary_segmentation_also_recovers_breaks():
    estimated = binary_segmentation(_series(), PENALTY)
    for cp in LOCATIONS:
        assert any(abs(est - cp) <= 5 for est in estimated)
