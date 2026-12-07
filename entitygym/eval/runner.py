"""Run a policy over a fixed set of calls and collect one row per entity.

Every policy -- baseline or RL -- goes through this same function with the same
seeds, so comparisons are apples to apples.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import pandas as pd

from ..env import EntityCaptureEnv
from ..policies.base import Policy
from ..timing import ACTIONS

#: Columns produced for every captured entity.
ROW_COLUMNS: tuple[str, ...] = (
    "policy", "episode_seed", "entity_index", "entity_type", "caller_profile",
    "noise_level", "correct", "seconds", "reward", "n_actions", "n_passes",
    "first_pass_correct", "repaired", "forced_accept",
    *(f"n_{a}" for a in ACTIONS),
)


def eval_seeds(config: dict[str, Any]) -> list[int]:
    """The held-out evaluation seeds."""
    cfg = config["eval"]
    base = int(cfg["seed_base"])
    return list(range(base, base + int(cfg["n_calls"])))


def tuning_seeds(config: dict[str, Any]) -> list[int]:
    """Training/tuning seeds, disjoint from :func:`eval_seeds`."""
    cfg = config["eval"]["tuning"]
    base = int(cfg["seed_base"])
    return list(range(base, base + int(cfg["n_calls"])))


def make_env(
    config: dict[str, Any],
    lambda_time: float | None = None,
    allowed_profiles: list[str] | None = None,
) -> EntityCaptureEnv:
    """Build an environment for evaluation."""
    return EntityCaptureEnv(
        config=config, lambda_time=lambda_time, allowed_profiles=allowed_profiles
    )


def run_policy(
    policy: Policy,
    env: EntityCaptureEnv,
    seeds: Sequence[int] | Iterable[int],
    policy_name: str | None = None,
    reset_options: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run ``policy`` on one call per seed; return one row per captured entity.

    Rewards are recorded at the environment's own ``lambda_time``; use
    :func:`reward_at_lambda` to re-score the same runs under a different
    time penalty without re-running them. ``reset_options`` forces a caller
    profile or noise level (used by the generalization breakdowns).
    """
    name = policy_name or policy.name
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed), options=reset_options)
        policy.reset()
        terminated = False
        entity_reward = 0.0
        entity_index = 0
        while not terminated:
            obs, reward, terminated, _, info = env.step(policy.act(obs))
            entity_reward += reward
            if info["entity_done"]:
                outcome = info["outcome"]
                rows.append({
                    "policy": name,
                    "episode_seed": int(seed),
                    "entity_index": entity_index,
                    "entity_type": outcome["entity_type"],
                    "caller_profile": outcome["caller_profile"],
                    "noise_level": outcome["noise_level"],
                    "correct": bool(outcome["correct"]),
                    "seconds": float(outcome["seconds"]),
                    "reward": float(entity_reward),
                    "n_actions": int(outcome["n_actions"]),
                    "n_passes": int(outcome["n_passes"]),
                    "first_pass_correct": bool(outcome["first_pass_correct"]),
                    "repaired": bool(
                        not outcome["first_pass_correct"] and outcome["correct"]
                    ),
                    "forced_accept": bool(outcome["forced_accept"]),
                    **{f"n_{a}": int(outcome["action_counts"][a]) for a in ACTIONS},
                })
                entity_reward = 0.0
                entity_index += 1
    return pd.DataFrame(rows, columns=list(ROW_COLUMNS))


def reward_at_lambda(df: pd.DataFrame, config: dict[str, Any], lam: float) -> pd.Series:
    """Re-score recorded runs under a different seconds penalty.

    The per-entity reward is ``R_correct`` or ``R_wrong`` minus ``lam`` times
    the seconds spent, so a single run can be scored at any lambda.
    """
    reward_cfg = config["env"]["reward"]
    value = df["correct"].map(
        {True: float(reward_cfg["correct"]), False: float(reward_cfg["wrong"])}
    )
    return value - lam * df["seconds"]

