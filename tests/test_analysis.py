"""M5 additions: forced-profile evaluation and the analysis plots."""

from __future__ import annotations

import pandas as pd
import pytest

from entitygym.eval.plots import (
    VERIFY_ACTIONS,
    plot_action_distribution,
    plot_effort_by_profile,
)
from entitygym.eval.runner import make_env, run_policy
from entitygym.entities import ENTITY_TYPES
from entitygym.policies.baselines import AlwaysSpellThenReadBack, NeverVerify

SEEDS = range(3000, 3150)


@pytest.fixture(scope="module")
def forced_rows(cfg) -> pd.DataFrame:
    env = make_env(cfg)
    frames = []
    for policy in (NeverVerify(cfg), AlwaysSpellThenReadBack(cfg)):
        for profile in ("clear", "hard_to_recognize"):
            df = run_policy(policy, env, SEEDS, reset_options={"profile": profile})
            df["eval_profile"] = profile
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_reset_options_force_the_caller_profile(forced_rows):
    assert (forced_rows["caller_profile"] == forced_rows["eval_profile"]).all()
    assert set(forced_rows["caller_profile"]) == {"clear", "hard_to_recognize"}


def test_forcing_a_profile_keeps_the_same_entities(cfg):
    """Only the caller changes, so the comparison is like for like."""
    env = make_env(cfg)
    policy = NeverVerify(cfg)
    clear = run_policy(policy, env, SEEDS, reset_options={"profile": "clear"})
    hard = run_policy(policy, env, SEEDS, reset_options={"profile": "hard_to_recognize"})
    assert clear["entity_type"].tolist() == hard["entity_type"].tolist()
    assert clear["correct"].mean() > hard["correct"].mean()


def test_forcing_noise_level(cfg):
    env = make_env(cfg)
    rows = run_policy(NeverVerify(cfg), env, SEEDS, reset_options={"noise": "high"})
    assert (rows["noise_level"] == "high").all()


def test_action_distribution_plot(forced_rows, tmp_path):
    path = plot_action_distribution(
        forced_rows, tmp_path / "actions.png",
        policy="AlwaysSpellThenReadBack", order=list(ENTITY_TYPES),
    )
    assert path.exists() and path.stat().st_size > 5000


def test_action_distribution_excludes_accept():
    assert "ACCEPT" not in VERIFY_ACTIONS
    assert set(VERIFY_ACTIONS) == {"READ_BACK", "ASK_SPELL", "ASK_REPEAT"}


def test_effort_by_profile_plot(forced_rows, tmp_path):
    path = plot_effort_by_profile(
        forced_rows, tmp_path / "effort.png",
        policies=["NeverVerify", "AlwaysSpellThenReadBack"],
        order=["clear", "hard_to_recognize"],
    )
    assert path.exists() and path.stat().st_size > 5000


def test_effort_plot_rejects_more_policies_than_slots(forced_rows, tmp_path):
    with pytest.raises(ValueError):
        plot_effort_by_profile(
            forced_rows, tmp_path / "x.png",
            policies=["a", "b", "c", "d", "e"],
        )

