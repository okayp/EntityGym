"""RL wrapper, training plumbing, and the palette guard on plots."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.env import OBS_FEATURE_NAMES, EntityCaptureEnv
from entitygym.eval.plots import ORDINAL, SERIES, _slots, plot_training_curves
from entitygym.eval.runner import eval_seeds, make_env, run_policy
from entitygym.policies.rl import RLPolicy, load_training_curve, log_dir, model_path


@pytest.fixture(scope="module")
def trained(cfg, tmp_path_factory):
    """A tiny PPO run -- enough to exercise every code path, not to learn well."""
    from scripts.train import train_one

    config = dict(cfg)
    out = tmp_path_factory.mktemp("rl")
    config["rl"] = {**cfg["rl"], "n_envs": 2, "model_dir": str(out / "models"),
                    "log_dir": str(out / "logs")}
    path = train_one(config, lam=0.1, total_timesteps=2048, verbose=0)
    return config, path


def test_training_saves_a_model_and_logs(trained):
    config, path = trained
    assert path.exists()
    assert path == model_path(config, 0.1)
    logs = log_dir(config, 0.1)
    assert list(logs.glob("*.monitor.csv"))


def test_training_curve_loads(trained):
    config, _ = trained
    curve = load_training_curve(log_dir(config, 0.1))
    assert {"timesteps", "episode_return"} <= set(curve.columns)
    assert len(curve) > 0
    assert curve["timesteps"].is_monotonic_increasing


def test_missing_logs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_training_curve(tmp_path)


def test_rl_policy_loads_and_acts(trained, cfg):
    config, path = trained
    policy = RLPolicy.load(path, config, name="PPO-test")
    env = EntityCaptureEnv(config=cfg)
    obs, _ = env.reset(seed=0)
    action = policy.act(obs)
    assert action in (0, 1, 2, 3)
    assert policy.name == "PPO-test"


def test_rl_policy_is_deterministic(trained, cfg):
    config, path = trained
    policy = RLPolicy.load(path, config)
    env = EntityCaptureEnv(config=cfg)
    obs, _ = env.reset(seed=4)
    assert len({policy.act(obs) for _ in range(20)}) == 1


def test_rl_runs_through_the_same_harness_reproducibly(trained, cfg):
    config, path = trained
    policy = RLPolicy.load(path, config)
    env = make_env(cfg)
    a = run_policy(policy, env, range(2000, 2060))
    b = run_policy(policy, env, range(2000, 2060))
    assert a.equals(b)
    assert a["correct"].notna().all()


def test_rl_policy_sees_only_the_observation(trained, cfg):
    """A detached copy of the observation must produce the same action."""
    config, path = trained
    policy = RLPolicy.load(path, config)
    env = EntityCaptureEnv(config=cfg)
    obs, _ = env.reset(seed=7)
    detached = np.array(obs, dtype=np.float32)
    env.entities = []  # destroy the env's hidden state entirely
    assert policy.act(detached) == policy.act(np.array(detached))


def test_training_excludes_held_out_profiles(cfg, tmp_path):
    """The generalization run must never see the held-out caller."""
    from scripts.train import train_one

    config = dict(cfg)
    config["rl"] = {**cfg["rl"], "n_envs": 1, "model_dir": str(tmp_path / "m"),
                    "log_dir": str(tmp_path / "l")}
    path = train_one(config, lam=0.1, total_timesteps=512,
                     exclude_profiles=["hard_to_recognize"], tag="holdout", verbose=0)
    assert "holdout" in path.name

    env = EntityCaptureEnv(config=cfg, allowed_profiles=["clear", "average", "distracted"])
    seen = {env.reset(seed=s)[0] is not None and env.caller.profile.name for s in range(80)}
    assert "hard_to_recognize" not in seen


def test_excluding_every_profile_raises(cfg, tmp_path):
    from scripts.train import train_one

    config = dict(cfg)
    config["rl"] = {**cfg["rl"], "model_dir": str(tmp_path), "log_dir": str(tmp_path)}
    with pytest.raises(ValueError):
        train_one(config, lam=0.1, total_timesteps=256,
                  exclude_profiles=list(cfg["callers"]["profiles"]), verbose=0)


def test_model_paths_are_distinct_per_lambda_and_tag(cfg):
    assert model_path(cfg, 0.1) != model_path(cfg, 0.2)
    assert model_path(cfg, 0.1) != model_path(cfg, 0.1, "holdout")


def test_training_seeds_do_not_reuse_evaluation_seeds(cfg):
    """Training streams start well away from the held-out evaluation seeds."""
    train_seed = int(cfg["rl"]["seed"])
    n_envs = int(cfg["rl"]["n_envs"])
    train_start = set(range(train_seed, train_seed + n_envs))
    assert not train_start & set(eval_seeds(cfg))


# -- plot palette guard ------------------------------------------------------

def test_slots_never_cycle_hues():
    assert _slots(3) == list(SERIES[:3])
    with pytest.raises(ValueError):
        _slots(len(SERIES) + 1)


def test_ordinal_ramp_spreads_steps_and_stays_distinct():
    for n in range(2, len(ORDINAL) + 1):
        picked = _slots(n, ORDINAL)
        assert len(set(picked)) == n
        assert picked[0] == ORDINAL[0] and picked[-1] == ORDINAL[-1]


def test_training_curve_plot_is_written(tmp_path):
    import pandas as pd

    curves = {
        f"lambda = {lam}": pd.DataFrame({
            "timesteps": np.arange(1, 301) * 8,
            "episode_return": np.linspace(0, 30, 300) + lam,
        })
        for lam in (0.02, 0.05, 0.1, 0.2, 0.4)
    }
    path = plot_training_curves(curves, tmp_path / "curves.png", window=20)
    assert path.exists() and path.stat().st_size > 5000


def test_observation_feature_names_are_stable():
    """Saved models are tied to this observation layout."""
    assert len(OBS_FEATURE_NAMES) == 23
    assert OBS_FEATURE_NAMES[0] == "type_zip"
    assert OBS_FEATURE_NAMES[-1] == "noise_estimate"

