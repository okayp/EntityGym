"""`EntityCaptureEnv`: API compliance, reward correctness, dynamics, no leakage."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from entitygym.env import (
    ACCEPT,
    ASK_REPEAT,
    ASK_SPELL,
    OBS_DIM,
    OBS_FEATURE_NAMES,
    READ_BACK,
    EntityCaptureEnv,
)
from entitygym.timing import ACTIONS


@pytest.fixture
def env(cfg) -> EntityCaptureEnv:
    return EntityCaptureEnv(config=cfg)


def _feature(obs: np.ndarray, name: str) -> float:
    return float(obs[OBS_FEATURE_NAMES.index(name)])


def _count(obs: np.ndarray, name: str, divisor: int = 6) -> int:
    """Undo the observation's normalization for a count feature."""
    return int(round(_feature(obs, name) * divisor))


def _spell_once(obs: np.ndarray) -> int:
    """Spell on the first pass, then accept."""
    return ASK_SPELL if _count(obs, "n_passes") <= 1 else ACCEPT


def _run_random_episode(env, seed=0, policy=None):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    steps, total_reward = [], 0.0
    terminated = False
    while not terminated:
        action = policy(obs) if policy else int(rng.integers(0, 4))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps.append((action, reward, info))
        assert not truncated
    return steps, total_reward


# -- API ---------------------------------------------------------------------

def test_passes_gymnasium_env_checker(cfg):
    check_env(EntityCaptureEnv(config=cfg), skip_render_check=True)


def test_spaces(env):
    assert env.action_space.n == 4
    assert env.observation_space.shape == (OBS_DIM,)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_observations_stay_in_bounds(env):
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        terminated = False
        rng = np.random.default_rng(seed)
        while not terminated:
            obs, _, terminated, _, _ = env.step(int(rng.integers(0, 4)))
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)


def test_same_seed_gives_identical_episodes(env, cfg):
    other = EntityCaptureEnv(config=cfg)
    a, ra = _run_random_episode(env, seed=7)
    b, rb = _run_random_episode(other, seed=7)
    assert ra == rb
    assert [s[0] for s in a] == [s[0] for s in b]
    assert [s[2]["true_value"] for s in a] == [s[2]["true_value"] for s in b]


def test_episode_covers_three_to_five_entities(env):
    for seed in range(10):
        _run_random_episode(env, seed=seed, policy=lambda obs: ACCEPT)
        assert 3 <= len(env.outcomes) <= 5
        assert len(env.outcomes) == len(env.entities)


def test_invalid_action_raises(env):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(9)


# -- no leakage --------------------------------------------------------------

def test_observation_never_contains_hidden_state(cfg):
    """Identical visible situations must not be separable by caller profile.

    The observation carries no caller-profile or noise-level field, and the
    noise estimate is deliberately noisy; here we assert the feature list
    itself exposes nothing hidden.
    """
    forbidden = ("profile", "caller", "true", "error_prob", "multiplier", "correct")
    for name in OBS_FEATURE_NAMES:
        assert not any(f in name for f in forbidden), name


def test_noise_estimate_is_not_the_true_level(cfg):
    """Adjacent noise levels must produce heavily overlapping observations."""
    env = EntityCaptureEnv(config=cfg)

    def sample(level):
        values = []
        for seed in range(400):
            obs, _ = env.reset(seed=seed, options={"profile": "average", "noise": level})
            values.append(_feature(obs, "noise_estimate"))
        return np.asarray(values)

    medium, high = sample("medium"), sample("high")
    assert medium.mean() < high.mean()          # informative
    assert medium.std() > 0.1                   # genuinely noisy
    # ...and genuinely ambiguous: the level gap is ~1.7 sigma, so roughly 1 in
    # 16 medium-noise calls looks noisier than the median high-noise call.
    assert (medium > np.median(high)).mean() > 0.03
    assert (high < np.median(medium)).mean() > 0.03


def test_confidence_feature_does_not_reveal_correctness(cfg):
    """Wrong first passes must sometimes look more confident than correct ones."""
    env = EntityCaptureEnv(config=cfg)
    confident_and_wrong = 0
    for seed in range(400):
        obs, info = env.reset(seed=seed, options={"profile": "hard_to_recognize"})
        wrong = info["hypothesis"] != info["true_value"]
        if wrong and _feature(obs, "confidence") > 0.7:
            confident_and_wrong += 1
    assert confident_and_wrong > 0


# -- reward ------------------------------------------------------------------

def test_accept_reward_matches_correctness(env, cfg):
    rewards = {True: [], False: []}
    for seed in range(60):
        _, info = env.reset(seed=seed)
        _, reward, _, _, step_info = env.step(ACCEPT)
        rewards[step_info["outcome"]["correct"]].append(reward)
    assert all(r == pytest.approx(cfg["env"]["reward"]["correct"]) for r in rewards[True])
    assert all(r == pytest.approx(cfg["env"]["reward"]["wrong"]) for r in rewards[False])


def test_time_penalty_matches_the_time_model(env, cfg):
    lam = cfg["env"]["reward"]["lambda_time"]
    env.reset(seed=3)
    length = env.entities[0].length
    _, reward, _, _, info = env.step(ASK_SPELL)
    expected_seconds = 3.0 + 0.6 * length
    assert info["seconds"] == pytest.approx(expected_seconds)
    assert reward == pytest.approx(-lam * expected_seconds)


def test_lambda_override_scales_the_time_penalty(cfg):
    cheap = EntityCaptureEnv(config=cfg, lambda_time=0.0)
    cheap.reset(seed=3)
    _, reward, _, _, _ = cheap.step(ASK_REPEAT)
    assert reward == pytest.approx(0.0)

    pricey = EntityCaptureEnv(config=cfg, lambda_time=0.4)
    pricey.reset(seed=3)
    _, reward, _, _, info = pricey.step(ASK_REPEAT)
    assert reward == pytest.approx(-0.4 * info["seconds"])


def test_rejected_read_back_also_charges_the_correction(cfg):
    """A rejected read-back costs the read-back plus the caller's correction."""
    env = EntityCaptureEnv(config=cfg)
    for seed in range(200):
        env.reset(seed=seed, options={"profile": "clear", "noise": "high"})
        entity = env.entities[0]
        if entity.matches(env.hypothesis):
            continue
        length = entity.length
        _, _, _, _, info = env.step(READ_BACK)
        read_back = 2.0 + 0.35 * length
        correction = 1.5 + 0.3 * length
        if info["seconds"] == pytest.approx(read_back + correction):
            return  # found a rejected read-back
    pytest.fail("no rejected read-back observed")


# -- dynamics ----------------------------------------------------------------

def test_accept_is_forced_after_the_cap(env, cfg):
    cap = cfg["env"]["max_actions_per_entity"]
    env.reset(seed=11)
    for _ in range(cap):
        _, _, _, _, info = env.step(ASK_REPEAT)
        assert not info["entity_done"]
    _, _, _, _, info = env.step(ASK_REPEAT)  # would be a 6th action
    assert info["entity_done"] and info["forced_accept"]
    assert info["outcome"]["n_actions"] == cap + 1
    assert info["action"] == "ACCEPT"


def test_confirmed_flag_set_by_a_yes_and_cleared_by_a_new_hypothesis(cfg):
    env = EntityCaptureEnv(config=cfg)
    saw_confirm, saw_clear = False, False
    for seed in range(200):
        obs, _ = env.reset(seed=seed, options={"profile": "clear"})
        obs, _, done, _, _ = env.step(READ_BACK)
        if done:
            continue
        if _feature(obs, "confirmed") == 1.0:
            saw_confirm = True
            obs, _, done, _, _ = env.step(ASK_REPEAT)
            if not done and _feature(obs, "confirmed") == 0.0:
                saw_clear = True  # a differing new pass drops the confirmation
        if saw_confirm and saw_clear:
            return
    assert saw_confirm, "a correct read-back was never confirmed"
    assert saw_clear, "confirmation never cleared after the hypothesis changed"


def test_rejected_read_back_shows_up_in_the_observation(cfg):
    env = EntityCaptureEnv(config=cfg)
    for seed in range(200):
        env.reset(seed=seed, options={"profile": "clear", "noise": "high"})
        if env.entities[0].matches(env.hypothesis):
            continue
        obs, _, done, _, _ = env.step(READ_BACK)
        if done:
            continue
        if _feature(obs, "last_read_back_rejected") == 1.0:
            assert _feature(obs, "call_read_back_reject_rate") > 0.0
            assert _count(obs, "n_passes") == 2  # the caller's correction
            return
    pytest.fail("no rejected read-back observed")


def test_spelling_fixes_more_errors_than_accepting(cfg):
    """Sanity check on the dynamics: verification actually helps."""
    env = EntityCaptureEnv(config=cfg)

    def accuracy(policy):
        correct = total = 0
        for seed in range(300):
            _run_random_episode(env, seed=seed, policy=policy)
            correct += sum(o.correct for o in env.outcomes)
            total += len(env.outcomes)
        return correct / total

    never = accuracy(lambda obs: ACCEPT)
    spell_then_accept = accuracy(_spell_once)
    assert spell_then_accept > never + 0.1


def test_agreement_counts_matching_passes(cfg):
    env = EntityCaptureEnv(config=cfg)
    for seed in range(100):
        obs, _ = env.reset(seed=seed, options={"profile": "clear", "noise": "low"})
        assert _feature(obs, "agreement") == pytest.approx(1 / 6)
        obs, _, done, _, _ = env.step(ASK_SPELL)
        if done:
            continue
        # Two passes now: they either agree (2) or they do not (1).
        assert _count(obs, "agreement") in (1, 2)
        assert _count(obs, "n_passes") == 2
        return


def test_action_counts_accumulate(cfg):
    env = EntityCaptureEnv(config=cfg)
    env.reset(seed=5)
    env.step(ASK_REPEAT)
    obs, _, _, _, _ = env.step(ASK_REPEAT)
    assert _feature(obs, "n_ask_repeat") == pytest.approx(2 / 5)
    assert _feature(obs, "n_ask_spell") == 0.0


def test_entities_done_advances(cfg):
    env = EntityCaptureEnv(config=cfg)
    obs, _ = env.reset(seed=6)
    assert _feature(obs, "entities_done") == 0.0
    obs, _, _, _, _ = env.step(ACCEPT)
    assert _feature(obs, "entities_done") == pytest.approx(1 / 5)


# -- outcomes / info ---------------------------------------------------------

def test_outcome_info_has_everything_evaluation_needs(env):
    env.reset(seed=1)
    _, _, _, _, info = env.step(ACCEPT)
    outcome = info["outcome"]
    for key in (
        "entity_type", "true_value", "accepted_value", "correct", "seconds",
        "caller_profile", "noise_level", "n_actions", "n_passes",
        "first_pass_correct", "forced_accept", "action_counts",
    ):
        assert key in outcome
    assert set(outcome["action_counts"]) == set(ACTIONS)


def test_terminal_step_reports_every_outcome(env):
    steps, _ = _run_random_episode(env, seed=2, policy=lambda obs: ACCEPT)
    final_info = steps[-1][2]
    assert len(final_info["call_outcomes"]) == len(env.entities)
    assert all(o["caller_profile"] == env.caller.profile.name
               for o in final_info["call_outcomes"])


def test_repair_flag(cfg):
    env = EntityCaptureEnv(config=cfg)
    repaired = 0
    for seed in range(300):
        _run_random_episode(env, seed=seed, policy=_spell_once)
        repaired += sum(o.repaired for o in env.outcomes)
    assert repaired > 0


def test_allowed_profiles_is_respected(cfg):
    env = EntityCaptureEnv(config=cfg, allowed_profiles=["clear", "average"])
    seen = set()
    for seed in range(100):
        env.reset(seed=seed)
        seen.add(env.caller.profile.name)
    assert seen == {"clear", "average"}


def test_render_returns_a_trace(cfg):
    env = EntityCaptureEnv(config=cfg, render_mode="ansi")
    _run_random_episode(env, seed=4)
    text = env.render()
    assert "ACCEPT" in text and "true=" in text

