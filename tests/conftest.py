"""Pytest configuration and shared fixtures."""

import os
from pathlib import Path

import pytest

from liquidity_predictor.data.generator import LiquidityDataGenerator


def pytest_configure(config: pytest.Config) -> None:
    """Ensure Keras cache/home uses a writable local directory when home is restricted."""
    cache_dir = Path(".keras_cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(cache_dir))

    home_keras = Path.home() / ".keras"
    try:
        home_keras.mkdir(parents=True, exist_ok=True)
        probe = home_keras / ".write_probe"
        probe.touch()
        probe.unlink()
    except OSError:
        local_home = Path(".user_tmp").resolve()
        (local_home / ".keras").mkdir(parents=True, exist_ok=True)
        os.environ["USERPROFILE"] = str(local_home)
        os.environ["HOME"] = str(local_home)


@pytest.fixture
def sample_df():
    gen = LiquidityDataGenerator(num_days=150, initial_balance=500_000.0, seed=123)
    return gen.generate()
