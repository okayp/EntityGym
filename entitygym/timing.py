"""Time cost model: how many seconds of call time each action spends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Action names shared by the environment, the policies and the time model.
ACCEPT = "ACCEPT"
READ_BACK = "READ_BACK"
ASK_SPELL = "ASK_SPELL"
ASK_REPEAT = "ASK_REPEAT"
ACTIONS: tuple[str, ...] = (ACCEPT, READ_BACK, ASK_SPELL, ASK_REPEAT)

#: Extra events that cost time but are not agent actions.
CORRECTION = "correction"
INITIAL_PASS = "initial_pass"

_CONFIG_KEYS = {
    ACCEPT: "accept",
    READ_BACK: "read_back",
    ASK_SPELL: "ask_spell",
    ASK_REPEAT: "ask_repeat",
    CORRECTION: "correction",
    INITIAL_PASS: "initial_pass",
}


@dataclass(frozen=True)
class TimeModel:
    """Linear per-action time cost: ``fixed + per_char * entity_length``."""

    costs: dict[str, tuple[float, float]]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TimeModel":
        """Build from the ``timing`` config section."""
        costs = {}
        for name, key in _CONFIG_KEYS.items():
            spec = cfg[key]
            costs[name] = (float(spec["fixed"]), float(spec["per_char"]))
        return cls(costs=costs)

    def cost(self, event: str, entity_length: int) -> float:
        """Seconds spent by ``event`` on an entity of ``entity_length`` chars."""
        if event not in self.costs:
            raise ValueError(f"unknown time-cost event: {event!r}")
        fixed, per_char = self.costs[event]
        return fixed + per_char * entity_length

