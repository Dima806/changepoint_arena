"""Typed configuration, loaded from config/settings.yaml via pydantic-settings.

Code reads a validated ``Config`` object, never magic numbers scattered inline.
Default source is the repo's config/settings.yaml; pass a path to load another, and
``CPA_``-prefixed environment variables override the defaults.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


class MeanShift(BaseModel):
    location: int
    delta: float


class VarianceShift(BaseModel):
    location: int
    factor: float


class TrendChange(BaseModel):
    location: int
    slope: float


class Multi(BaseModel):
    locations: list[int]
    deltas: list[float]


class Spike(BaseModel):
    spike_location: int
    spike_size: float
    shift_location: int
    shift_delta: float


class Detectors(BaseModel):
    ma_window: int
    ma_k: float
    raw_k: float
    cusum_k: float
    cusum_h: float
    bocpd_lambda: float
    bocpd_threshold: float
    pelt_penalty: float


class Arena(BaseModel):
    n_seeds: int
    tolerance: int


class Config(BaseSettings):
    """Top-level settings; mirrors config/settings.yaml."""

    model_config = SettingsConfigDict(
        yaml_file=str(DEFAULT_CONFIG),
        env_prefix="CPA_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    seed: int
    n: int
    noise_sd: float
    baseline_n: int
    mean_shift: MeanShift
    variance_shift: VarianceShift
    trend_change: TrendChange
    multi: Multi
    spike: Spike
    detectors: Detectors
    arena: Arena

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate configuration.

    With no path, read the repo default (plus any ``CPA_`` env overrides). With a
    path, validate that YAML file directly.
    """
    if path is None:
        return Config()
    data = yaml.safe_load(Path(path).read_text())
    return Config.model_validate(data)
