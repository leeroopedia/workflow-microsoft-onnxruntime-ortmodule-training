"""Tests for configuration loading."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, merge_configs


def test_load_default_config():
    """Default config should load and contain expected sections."""
    config = load_config("config/default.yaml")
    assert "model" in config
    assert "training" in config
    assert "optimizer" in config
    assert "ortmodule" in config


def test_merge_configs():
    """Overrides should take precedence over base values."""
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    overrides = {"a": 10, "b": {"c": 20}}
    merged = merge_configs(base, overrides)

    assert merged["a"] == 10
    assert merged["b"]["c"] == 20
    assert merged["b"]["d"] == 3  # not overridden


if __name__ == "__main__":
    test_load_default_config()
    test_merge_configs()
    print("All tests passed.")
