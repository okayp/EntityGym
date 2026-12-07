"""Baseline policies: correct rules, and no access to hidden state."""

from __future__ import annotations

import numpy as np
import pytest

from entitygym.env import ACCEPT, ASK_SPELL, READ_BACK, EntityCaptureEnv
from entitygym.eval.runner import make_env, run_policy
from entitygym.policies.baselines import (
    AlwaysReadBack,
    AlwaysSpellThenReadBack,
    NeverVerify,
    ThresholdPolicy,
    fixed_baselines,
)

SEEDS = range(500, 700)


def _run(policy, cfg):
    return run_policy(policy, make_env(cfg), SEEDS)


def test_never_verify_accepts_immediately(cfg):
    df = _run(NeverVerify(cfg), cfg)
    assert (df["n_actions"] == 1).all()
    assert (df["seconds"] == 0.0).all()
    assert (df["n_passes"] == 1).all()


def test_never_verify_accuracy_equals_first_pass_accuracy(cfg):
    """The spec's sanity check: accepting blindly = the ASR's own accuracy."""
    df = _run(NeverVerify(cfg), cfg)
    assert df["correct"].mean() == pytest.approx(df["first_pass_correct"].mean())
    assert df["repaired"].sum() == 0


def test_always_read_back_accepts_only_once_confirmed(cfg):
    df = _run(AlwaysReadBack(cfg), cfg)
    assert (df["n_READ_BACK"] >= 1).all()
    assert (df["n_ASK_SPELL"] == 0).all()
    # Every entity either ends confirmed or hits the action cap.
    capped = df["forced_accept"]
    assert df.loc[~capped, "n_READ_BACK"].min() >= 1
    assert df["correct"].mean() > 0.9


def test_always_spell_then_read_back_spells_exactly_once(cfg):
    df = _run(AlwaysSpellThenReadBack(cfg), cfg)
    assert (df["n_ASK_SPELL"] == 1).all()
    assert (df["n_READ_BACK"] >= 1).all()
    assert df["correct"].mean() > 0.95


def test_scaffold_is_more_accurate_and_slower_than_read_back(cfg):
    read_back = _run(AlwaysReadBack(cfg), cfg)
    scaffold = _run(AlwaysSpellThenReadBack(cfg), cfg)
    assert scaffold["correct"].mean() > read_back["correct"].mean()
    assert scaffold["seconds"].mean() > read_back["seconds"].mean()


def test_threshold_zero_is_never_verify(cfg):
    a = _run(ThresholdPolicy(cfg, threshold=0.0), cfg)
    b = _run(NeverVerify(cfg), cfg)
    assert a["correct"].tolist() == b["correct"].tolist()
    assert a["seconds"].sum() == b["seconds"].sum()


def test_threshold_above_one_is_always_read_back(cfg):
    a = _run(ThresholdPolicy(cfg, threshold=1.01), cfg)
    b = _run(AlwaysReadBack(cfg), cfg)
    assert a["correct"].tolist() == b["correct"].tolist()


def test_raising_the_threshold_trades_time_for_accuracy(cfg):
    results = [(_run(ThresholdPolicy(cfg, threshold=t), cfg)) for t in (0.2, 0.5, 0.8)]
    accuracies = [df["correct"].mean() for df in results]
    seconds = [df["seconds"].mean() for df in results]
    assert accuracies == sorted(accuracies)
    assert seconds == sorted(seconds)


def test_per_type_thresholds_only_verify_the_configured_types(cfg):
    thresholds = {t: 0.0 for t in ("zip", "phone", "dob", "name", "email")}
    thresholds["alnum_id"] = 1.01
    df = _run(ThresholdPolicy(cfg, threshold=thresholds), cfg)
    verified = df["n_READ_BACK"] > 0
    assert set(df.loc[verified, "entity_type"]) == {"alnum_id"}


def test_per_type_spell_action_is_used_once_then_read_back(cfg):
    thresholds = {t: 1.01 for t in ("zip", "phone", "dob", "name", "email", "alnum_id")}
    actions = {t: ASK_SPELL for t in thresholds}
    df = _run(ThresholdPolicy(cfg, threshold=thresholds, verify_action=actions), cfg)
    assert (df["n_ASK_SPELL"] <= 1).all()
    assert (df["n_ASK_SPELL"] == 1).mean() > 0.99


def test_missing_threshold_raises(cfg):
    with pytest.raises(ValueError):
        ThresholdPolicy(cfg, threshold={"zip": 0.5})


def test_policies_are_deterministic(cfg):
    for policy in fixed_baselines(cfg) + [ThresholdPolicy(cfg, threshold=0.6)]:
        a = _run(policy, cfg)
        b = _run(policy, cfg)
        assert a.equals(b), policy.name


def test_policies_only_read_the_observation(cfg):
    """A policy handed a bare observation array must behave identically."""
    env = EntityCaptureEnv(config=cfg)
    policy = ThresholdPolicy(cfg, threshold=0.6)
    obs, _ = env.reset(seed=1)
    bare = np.array(obs, dtype=np.float32)  # detached from the env entirely
    assert policy.act(obs) == policy.act(bare)


def test_decoding_helpers_round_trip(cfg):
    env = EntityCaptureEnv(config=cfg)
    policy = ThresholdPolicy(cfg, threshold=0.6)
    obs, _ = env.reset(seed=2)
    assert policy.entity_type(obs) == env.entities[0].etype
    assert policy.n_passes(obs) == 1
    assert policy.agreement(obs) == 1
    assert policy.confidence(obs) == pytest.approx(env._passes[0].confidence, abs=1e-6)
    obs, _, done, _, _ = env.step(READ_BACK)
    if not done:
        assert policy.action_count(obs, "READ_BACK") == 1
        assert policy.action_count(obs, "ACCEPT") == 0


def test_describe_summarizes_the_tuned_rule(cfg):
    policy = ThresholdPolicy(cfg, threshold=0.5, verify_action=ASK_SPELL)
    described = policy.describe()
    assert described["zip"] == "t=0.50 -> spell"


def test_accept_is_chosen_when_confirmed(cfg):
    """Every threshold policy must terminate on a confirmation."""
    policy = ThresholdPolicy(cfg, threshold=1.01)
    obs = np.zeros(len(__import__("entitygym").env.OBS_FEATURE_NAMES), dtype=np.float32)
    from entitygym.env import OBS_FEATURE_NAMES
    obs[OBS_FEATURE_NAMES.index("confirmed")] = 1.0
    obs[OBS_FEATURE_NAMES.index("type_zip")] = 1.0
    assert policy.act(obs) == ACCEPT

