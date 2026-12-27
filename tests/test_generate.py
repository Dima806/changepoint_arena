"""Breaks land where configured, and each shift type is what it claims to be."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import generate


def test_mean_shift_location_and_jump():
    series = generate.mean_shift(600, 300, 4.0, 1.0, seed=1)
    assert series.changepoints == [300]
    assert series.kinds == ["mean"]
    jump = series.y[300:].mean() - series.y[:300].mean()
    assert jump == pytest.approx(4.0, abs=0.4)


def test_variance_shift_changes_spread_not_mean():
    series = generate.variance_shift(1000, 500, 4.0, 1.0, seed=2)
    assert series.kinds == ["variance"]
    assert series.y[:500].std() < series.y[500:].std()
    assert abs(series.y[:500].mean() - series.y[500:].mean()) < 1.0


def test_trend_change_bends_the_slope():
    series = generate.trend_change(1000, 500, 0.1, 1.0, seed=3)
    assert series.kinds == ["trend"]
    pre = np.polyfit(np.arange(500), series.y[:500], 1)[0]
    post = np.polyfit(np.arange(500), series.y[500:], 1)[0]
    assert post - pre == pytest.approx(0.1, abs=0.04)


def test_no_change_control_has_no_breaks():
    series = generate.no_change(500, 1.0, seed=4)
    assert series.changepoints == []
    assert series.kinds == []


def test_multi_places_every_break():
    series = generate.multi_mean_shifts(1000, [250, 500, 750], [3.0, -2.0, 4.0], 1.0, seed=5)
    assert series.changepoints == [250, 500, 750]
    assert series.kinds == ["mean", "mean", "mean"]


def test_spike_is_an_anomaly_not_a_changepoint():
    series = generate.spike_and_shift(700, 200, 8.0, 400, 3.0, 1.0, seed=6)
    assert series.changepoints == [400]
    assert series.anomalies == [200]
    # the spike returns to baseline the very next point; the shift persists.
    assert abs(series.y[201]) < 4.0
    assert series.y[400:].mean() - series.y[:400].mean() == pytest.approx(3.0, abs=0.4)
