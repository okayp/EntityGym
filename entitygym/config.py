"""Configuration loading.

Every tunable number in the simulator, reward and time models lives in a YAML
config file (see ``configs/default.yaml``); nothing is hard-coded in the
simulator modules.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config file, defaulting to ``configs/default.yaml``."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config at {path} did not parse to a mapping")
    cfg["_config_path"] = str(path)
    return cfg


def deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with ``overrides`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def make_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Build a NumPy generator from a seed (or pass an existing one through)."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def weighted_choice(rng: np.random.Generator, options: dict[str, dict[str, Any]],
                    weight_key: str = "weight") -> str:
    """Sample a key from ``{name: {..., weight: w}}`` proportionally to weights."""
    names = list(options)
    weights = np.asarray([float(options[n][weight_key]) for n in names], dtype=float)
    weights = weights / weights.sum()
    return str(rng.choice(names, p=weights))

