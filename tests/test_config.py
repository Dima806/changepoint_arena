"""The default configuration loads and is internally consistent."""

from __future__ import annotations

from src.config import load_config


def test_default_config_loads_and_is_consistent():
    cfg = load_config()
    assert cfg.n > 0
    assert 0 < cfg.mean_shift.location < cfg.n
    assert cfg.baseline_n < cfg.mean_shift.location  # baseline is pre-change
    assert cfg.detectors.ma_window > 0
    assert cfg.arena.n_seeds > 0
