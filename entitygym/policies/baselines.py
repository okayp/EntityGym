"""Fixed-rule baselines: how voice agents decide verification today.

These stand in for prompt-level scaffolds -- "never verify", "always read
back", "always spell then read back" -- plus confidence thresholds that can be
tuned to trace an accuracy/time frontier.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..entities import ENTITY_TYPES
from ..env import ACCEPT, ASK_SPELL, READ_BACK
from .base import Policy


class NeverVerify(Policy):
    """Accept the first thing you hear. Fast, and silently wrong a lot."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config, name="NeverVerify")

    def act(self, obs: np.ndarray) -> int:
        return ACCEPT


class AlwaysReadBack(Policy):
    """Read the value back; if rejected, take the correction and read back again."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config, name="AlwaysReadBack")

    def act(self, obs: np.ndarray) -> int:
        return ACCEPT if self.confirmed(obs) else READ_BACK


class AlwaysSpellThenReadBack(Policy):
    """The full scaffold: spell it out, then read it back, then accept."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config, name="AlwaysSpellThenReadBack")

    def act(self, obs: np.ndarray) -> int:
        if self.confirmed(obs):
            return ACCEPT
        if self.action_count(obs, "ASK_SPELL") == 0:
            return ASK_SPELL
        return READ_BACK


class ThresholdPolicy(Policy):
    """Accept when confidence clears a threshold, otherwise verify.

    The threshold and the verification action may be a single value (applied to
    every entity type) or a per-entity-type mapping. This one class covers
    ``ConfidenceThreshold(t)``, ``PerTypeThreshold`` and the stronger per-type
    variant that is also allowed to choose spelling.
    """

    def __init__(
        self,
        config: dict[str, Any],
        threshold: float | dict[str, float],
        verify_action: int | dict[str, int] = READ_BACK,
        name: str | None = None,
    ) -> None:
        super().__init__(config, name=name or self._default_name(threshold))
        self.threshold = (
            dict(threshold)
            if isinstance(threshold, dict)
            else {t: float(threshold) for t in ENTITY_TYPES}
        )
        self.verify_action = (
            dict(verify_action)
            if isinstance(verify_action, dict)
            else {t: int(verify_action) for t in ENTITY_TYPES}
        )
        missing = set(ENTITY_TYPES) - set(self.threshold)
        if missing:
            raise ValueError(f"no threshold configured for: {sorted(missing)}")

    @staticmethod
    def _default_name(threshold: float | dict[str, float]) -> str:
        if isinstance(threshold, dict):
            return "PerTypeThreshold"
        return f"ConfidenceThreshold({threshold:.2f})"

    def act(self, obs: np.ndarray) -> int:
        if self.confirmed(obs):
            return ACCEPT
        etype = self.entity_type(obs)
        if self.confidence(obs) >= self.threshold[etype]:
            return ACCEPT
        action = self.verify_action[etype]
        # Spelling is only worth it once; after that fall back to read-back so
        # the policy can actually terminate on a confirmation.
        if action == ASK_SPELL and self.action_count(obs, "ASK_SPELL") > 0:
            return READ_BACK
        return action

    def describe(self) -> dict[str, str]:
        """Per-type summary of the tuned rule, for the results tables."""
        action_names = {ACCEPT: "accept", READ_BACK: "read_back", ASK_SPELL: "spell"}
        return {
            etype: f"t={self.threshold[etype]:.2f} -> {action_names[self.verify_action[etype]]}"
            for etype in ENTITY_TYPES
        }


def confidence_threshold(config: dict[str, Any], t: float) -> ThresholdPolicy:
    """Baseline 4: one global confidence threshold."""
    return ThresholdPolicy(config, threshold=t, verify_action=READ_BACK)


def per_type_threshold(
    config: dict[str, Any],
    thresholds: dict[str, float],
    verify_action: dict[str, int] | int = READ_BACK,
    name: str = "PerTypeThreshold",
) -> ThresholdPolicy:
    """Baseline 5: a separate threshold per entity type, tuned by grid search."""
    return ThresholdPolicy(config, thresholds, verify_action, name=name)


def fixed_baselines(config: dict[str, Any]) -> list[Policy]:
    """The three scaffold-style baselines that need no tuning."""
    return [NeverVerify(config), AlwaysReadBack(config), AlwaysSpellThenReadBack(config)]

