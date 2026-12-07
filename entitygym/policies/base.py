"""Policy interface shared by the fixed baselines and the trained RL models.

A policy only ever sees the observation vector -- the same information the RL
agent gets. Nothing reads the ``info`` dict, so no policy can peek at the true
value, the caller profile or the true noise level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..entities import ENTITY_TYPES
from ..env import OBS_FEATURE_NAMES

_INDEX = {name: i for i, name in enumerate(OBS_FEATURE_NAMES)}


class Policy(ABC):
    """Maps an observation to one of the four actions."""

    def __init__(self, config: dict[str, Any], name: str | None = None) -> None:
        self.cfg = config
        self.name = name or type(self).__name__
        obs_cfg = config["env"]["obs"]
        self._max_passes = float(obs_cfg["max_passes"])
        self._max_actions = float(config["env"]["max_actions_per_entity"])

    def reset(self) -> None:
        """Called at the start of every call. Stateless policies ignore it."""

    @abstractmethod
    def act(self, obs: np.ndarray) -> int:
        """Choose an action for the current situation."""

    # -- observation decoding helpers ---------------------------------------

    @staticmethod
    def feature(obs: np.ndarray, name: str) -> float:
        """Read a named observation feature."""
        return float(obs[_INDEX[name]])

    def n_passes(self, obs: np.ndarray) -> int:
        """How many capture passes this entity has had (the first is free)."""
        return int(round(self.feature(obs, "n_passes") * self._max_passes))

    def agreement(self, obs: np.ndarray) -> int:
        """How many of those passes match the current hypothesis."""
        return int(round(self.feature(obs, "agreement") * self._max_passes))

    def action_count(self, obs: np.ndarray, action_name: str) -> int:
        """How many times an action has been taken on this entity."""
        return int(round(self.feature(obs, f"n_{action_name.lower()}") * self._max_actions))

    @staticmethod
    def confirmed(obs: np.ndarray) -> bool:
        """True if the caller has said "yes" to the current hypothesis."""
        return Policy.feature(obs, "confirmed") > 0.5

    @staticmethod
    def confidence(obs: np.ndarray) -> float:
        """ASR confidence of the most recent capture pass."""
        return Policy.feature(obs, "confidence")

    @staticmethod
    def entity_type(obs: np.ndarray) -> str:
        """Decode the entity-type one-hot."""
        flags = [Policy.feature(obs, f"type_{t}") for t in ENTITY_TYPES]
        return ENTITY_TYPES[int(np.argmax(flags))]

