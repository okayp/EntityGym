"""Grid search for the threshold baselines, on training seeds only.

The per-entity reward is ``R_correct``/``R_wrong`` minus ``lambda`` times the
seconds spent, so one sweep of runs can be re-scored at every lambda without
re-running anything.
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from ..entities import ENTITY_TYPES
from ..env import ASK_SPELL, READ_BACK
from ..policies.baselines import ThresholdPolicy, per_type_threshold
from .runner import make_env, reward_at_lambda, run_policy, tuning_seeds

#: Config name -> action index for the verification action.
VERIFY_ACTIONS = {"read_back": READ_BACK, "spell": ASK_SPELL}


def sweep_thresholds(
    config: dict[str, Any],
    seeds: Sequence[int] | None = None,
    grid: Sequence[float] | None = None,
    verify_actions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Run every (threshold, verification action) combination on tuning seeds."""
    tcfg = config["eval"]["tuning"]
    seeds = list(seeds) if seeds is not None else tuning_seeds(config)
    grid = list(grid) if grid is not None else list(tcfg["threshold_grid"])
    verify_actions = (
        list(verify_actions) if verify_actions is not None else list(tcfg["verify_actions"])
    )
    env = make_env(config)
    frames = []
    for action_name in verify_actions:
        action = VERIFY_ACTIONS[action_name]
        for t in grid:
            policy = ThresholdPolicy(config, threshold=t, verify_action=action)
            df = run_policy(policy, env, seeds, policy_name=f"{action_name}@{t:.2f}")
            df["threshold"] = float(t)
            df["verify_action"] = action_name
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _mean_reward_table(
    sweep: pd.DataFrame, config: dict[str, Any], lam: float, by_type: bool
) -> pd.DataFrame:
    """Mean per-entity reward at ``lam`` for each grid point."""
    scored = sweep.copy()
    scored["lam_reward"] = reward_at_lambda(scored, config, lam)
    keys = ["verify_action", "threshold"] + (["entity_type"] if by_type else [])
    return scored.groupby(keys, sort=True)["lam_reward"].mean().reset_index()


def tune_global_threshold(
    sweep: pd.DataFrame,
    config: dict[str, Any],
    lam: float,
    verify_action: str = "read_back",
) -> float:
    """Best single threshold at this lambda (baseline 4, tuned)."""
    table = _mean_reward_table(sweep, config, lam, by_type=False)
    table = table[table["verify_action"] == verify_action]
    best = table.loc[table["lam_reward"].idxmax()]
    return float(best["threshold"])


def tune_per_type(
    sweep: pd.DataFrame,
    config: dict[str, Any],
    lam: float,
    allow_spell: bool = False,
) -> tuple[dict[str, float], dict[str, int]]:
    """Best threshold (and optionally verification action) per entity type.

    Each entity type is tuned independently: these policies never condition on
    anything outside the current entity, so the choices do not interact.
    """
    table = _mean_reward_table(sweep, config, lam, by_type=True)
    if not allow_spell:
        table = table[table["verify_action"] == "read_back"]
    thresholds: dict[str, float] = {}
    actions: dict[str, int] = {}
    for etype in ENTITY_TYPES:
        rows = table[table["entity_type"] == etype]
        best = rows.loc[rows["lam_reward"].idxmax()]
        thresholds[etype] = float(best["threshold"])
        actions[etype] = VERIFY_ACTIONS[str(best["verify_action"])]
    return thresholds, actions


def tuned_policies(
    sweep: pd.DataFrame, config: dict[str, Any], lam: float
) -> dict[str, ThresholdPolicy]:
    """Build the tuned threshold baselines for one lambda."""
    t_global = tune_global_threshold(sweep, config, lam)
    per_type, _ = tune_per_type(sweep, config, lam, allow_spell=False)
    per_type_spell, spell_actions = tune_per_type(sweep, config, lam, allow_spell=True)
    return {
        "TunedGlobalThreshold": ThresholdPolicy(
            config, threshold=t_global, verify_action=READ_BACK,
            name=f"TunedThreshold(l={lam})",
        ),
        "PerTypeThreshold": per_type_threshold(
            config, per_type, READ_BACK, name=f"PerTypeThreshold(l={lam})"
        ),
        "PerTypeThresholdSpell": per_type_threshold(
            config, per_type_spell, spell_actions,
            name=f"PerTypeThreshold+Spell(l={lam})",
        ),
    }

