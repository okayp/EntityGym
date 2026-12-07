"""Caller behaviour, profile sampling and the time cost model."""

from __future__ import annotations

import numpy as np
import pytest

from entitygym.caller import CallerFactory
from entitygym.config import make_rng
from entitygym.timing import (
    ACCEPT,
    ASK_REPEAT,
    ASK_SPELL,
    CORRECTION,
    READ_BACK,
    TimeModel,
)

N = 20000


def test_correct_read_back_is_confirmed_at_the_configured_rate(cfg):
    rng = make_rng(0)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    caller = factory.sample(rng, profile="average", noise="medium")
    yes = np.mean([caller.respond_to_read_back(True, rng) for _ in range(N)])
    assert yes == pytest.approx(cfg["callers"]["confirm_correct_prob"], abs=0.02)


@pytest.mark.parametrize("profile", ["clear", "average", "hard_to_recognize", "distracted"])
def test_wrong_read_back_is_caught_at_the_profile_rate(cfg, profile):
    rng = make_rng(1)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    caller = factory.sample(rng, profile=profile, noise="medium")
    caught = np.mean([not caller.respond_to_read_back(False, rng) for _ in range(N)])
    expected = cfg["callers"]["profiles"][profile]["catch_prob"]
    assert caught == pytest.approx(expected, abs=0.02)


def test_distracted_callers_wrongly_confirm_most_often(cfg):
    profiles = cfg["callers"]["profiles"]
    assert profiles["distracted"]["catch_prob"] == min(
        p["catch_prob"] for p in profiles.values()
    )


def test_profile_and_noise_sampling_follows_weights(cfg):
    rng = make_rng(2)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    callers = [factory.sample(rng) for _ in range(N)]
    for name, spec in cfg["callers"]["profiles"].items():
        share = np.mean([c.profile.name == name for c in callers])
        assert share == pytest.approx(spec["weight"], abs=0.02)
    for name, spec in cfg["noise"]["levels"].items():
        share = np.mean([c.noise.name == name for c in callers])
        assert share == pytest.approx(spec["weight"], abs=0.02)


def test_allowed_profiles_restricts_sampling(cfg):
    rng = make_rng(3)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    allowed = ["clear", "average"]
    seen = {factory.sample(rng, allowed_profiles=allowed).profile.name for _ in range(500)}
    assert seen == set(allowed)


def test_error_multiplier_combines_caller_and_noise(cfg):
    rng = make_rng(4)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    caller = factory.sample(rng, profile="hard_to_recognize", noise="high")
    assert caller.error_multiplier == pytest.approx(2.5 * 2.5)


def test_observed_noise_is_noisy_but_correlated(cfg):
    rng = make_rng(5)
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    low = factory.sample(rng, profile="average", noise="low")
    high = factory.sample(rng, profile="average", noise="high")
    low_obs = np.array([low.observed_noise(rng) for _ in range(2000)])
    high_obs = np.array([high.observed_noise(rng) for _ in range(2000)])
    assert low_obs.mean() < high_obs.mean()
    assert low_obs.std() > 0.05  # genuinely noisy, not a giveaway
    assert ((low_obs >= 0) & (low_obs <= 1)).all()


def test_time_costs_match_the_spec(cfg):
    model = TimeModel.from_config(cfg["timing"])
    length = 6
    assert model.cost(ACCEPT, length) == 0.0
    assert model.cost(READ_BACK, length) == pytest.approx(2.0 + 0.35 * length)
    assert model.cost(ASK_SPELL, length) == pytest.approx(3.0 + 0.6 * length)
    assert model.cost(ASK_REPEAT, length) == pytest.approx(1.5 + 0.3 * length)
    assert model.cost(CORRECTION, length) == model.cost(ASK_REPEAT, length)


def test_unknown_time_event_raises(cfg):
    model = TimeModel.from_config(cfg["timing"])
    with pytest.raises(ValueError):
        model.cost("HANG_UP", 5)

