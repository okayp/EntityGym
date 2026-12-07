"""Evaluation harness: runner, metrics, bootstrap CIs, tuning and plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from entitygym.eval.metrics import (
    METRICS,
    bootstrap_estimate,
    summarize,
    summarize_by,
)
from entitygym.eval.plots import plot_by_profile, plot_pareto
from entitygym.eval.runner import (
    ROW_COLUMNS,
    eval_seeds,
    make_env,
    reward_at_lambda,
    run_policy,
    tuning_seeds,
)
from entitygym.eval.tuning import sweep_thresholds, tune_global_threshold, tune_per_type
from entitygym.entities import ENTITY_TYPES
from entitygym.policies.baselines import NeverVerify, ThresholdPolicy

SEEDS = range(900, 1050)


@pytest.fixture(scope="module")
def rows(cfg) -> pd.DataFrame:
    env = make_env(cfg)
    frames = [
        run_policy(NeverVerify(cfg), env, SEEDS),
        run_policy(ThresholdPolicy(cfg, threshold=0.7), env, SEEDS),
        run_policy(ThresholdPolicy(cfg, threshold=1.01), env, SEEDS),
    ]
    return pd.concat(frames, ignore_index=True)


# -- runner ------------------------------------------------------------------

def test_rows_have_the_documented_schema(rows):
    assert list(rows.columns) == list(ROW_COLUMNS)
    assert rows["entity_type"].isin(ENTITY_TYPES).all()
    assert rows["caller_profile"].notna().all()


def test_one_row_per_entity_per_call(rows):
    per_call = rows[rows["policy"] == "NeverVerify"].groupby("episode_seed").size()
    assert per_call.between(3, 5).all()


def test_runner_is_reproducible(cfg):
    env = make_env(cfg)
    a = run_policy(ThresholdPolicy(cfg, threshold=0.7), env, SEEDS)
    b = run_policy(ThresholdPolicy(cfg, threshold=0.7), env, SEEDS)
    assert a.equals(b)


def test_eval_and_tuning_seeds_are_disjoint(cfg):
    assert not set(eval_seeds(cfg)) & set(tuning_seeds(cfg))
    assert len(eval_seeds(cfg)) >= 5000  # the spec's minimum


def test_recorded_reward_matches_the_reward_formula(cfg, rows):
    lam = cfg["env"]["reward"]["lambda_time"]
    expected = reward_at_lambda(rows, cfg, lam)
    assert np.allclose(rows["reward"], expected)


def test_reward_at_lambda_rescores_without_rerunning(cfg, rows):
    """Zero lambda keeps only the accuracy term; a bigger lambda costs more."""
    free = reward_at_lambda(rows, cfg, 0.0)
    expensive = reward_at_lambda(rows, cfg, 0.4)
    assert set(np.unique(free)) == {-30.0, 10.0}
    assert (expensive <= free).all()
    verified = rows["seconds"] > 0
    assert (expensive[verified] < free[verified]).all()


# -- metrics -----------------------------------------------------------------

def test_metrics_match_hand_computed_values(rows):
    never = rows[rows["policy"] == "NeverVerify"]
    summary = summarize(never, n_resamples=50).iloc[0]
    assert summary["accuracy"] == pytest.approx(never["correct"].mean())
    assert summary["wrong_accept_rate"] == pytest.approx(1 - never["correct"].mean())
    assert summary["seconds_per_entity"] == pytest.approx(never["seconds"].mean())
    assert summary["actions_per_entity"] == pytest.approx(never["n_actions"].mean())


def test_repair_rate_is_conditioned_on_a_wrong_first_pass(rows):
    df = rows[rows["policy"] != "NeverVerify"]
    est = bootstrap_estimate(df, "repair_rate", n_resamples=50)
    wrong_first = df[~df["first_pass_correct"]]
    assert est.value == pytest.approx(wrong_first["correct"].mean())
    assert 0.0 < est.value < 1.0


def test_bootstrap_ci_brackets_the_estimate(rows):
    for metric in METRICS:
        est = bootstrap_estimate(rows[rows["policy"] == "NeverVerify"], metric,
                                 n_resamples=200)
        if np.isnan(est.value):
            continue
        assert est.lo <= est.value <= est.hi, metric


def test_bootstrap_is_seeded(rows):
    kwargs = dict(metric="accuracy", n_resamples=200, seed=3)
    a = bootstrap_estimate(rows, **kwargs)
    b = bootstrap_estimate(rows, **kwargs)
    assert (a.lo, a.hi) == (b.lo, b.hi)
    c = bootstrap_estimate(rows, metric="accuracy", n_resamples=200, seed=4)
    assert (c.lo, c.hi) != (a.lo, a.hi)


def test_ci_narrows_with_more_calls(cfg):
    env = make_env(cfg)
    policy = ThresholdPolicy(cfg, threshold=0.7)
    small = bootstrap_estimate(run_policy(policy, env, range(0, 100)), "accuracy")
    large = bootstrap_estimate(run_policy(policy, env, range(0, 1500)), "accuracy")
    assert (large.hi - large.lo) < (small.hi - small.lo)


def test_bootstrap_resamples_calls_not_entities(rows):
    """Entities inside a call share a caller, so calls are the sampling unit."""
    df = rows[rows["policy"] == "NeverVerify"]
    n_calls = df["episode_seed"].nunique()
    est = bootstrap_estimate(df, "accuracy", n_resamples=400)
    # A naive per-entity bootstrap would be narrower than the per-call one.
    entity_se = np.sqrt(df["correct"].mean() * (1 - df["correct"].mean()) / len(df))
    assert (est.hi - est.lo) > 2 * 1.96 * entity_se * 0.8
    assert n_calls < len(df)


def test_summarize_covers_every_policy(rows):
    summary = summarize(rows, n_resamples=50)
    assert set(summary["policy"]) == set(rows["policy"])
    assert (summary["n_calls"] == rows["episode_seed"].nunique()).all()


def test_summarize_by_breaks_down_without_losing_entities(rows):
    by_type = summarize_by(rows, "entity_type", n_resamples=50)
    assert set(by_type["entity_type"]) == set(ENTITY_TYPES)
    totals = by_type.groupby("policy")["n_entities"].sum()
    assert (totals == rows.groupby("policy").size()).all()


def test_harder_callers_score_worse(rows):
    by_profile = summarize_by(rows, "caller_profile", n_resamples=50)
    never = by_profile[by_profile["policy"] == "NeverVerify"].set_index("caller_profile")
    assert never.loc["hard_to_recognize", "accuracy"] < never.loc["clear", "accuracy"]


# -- tuning ------------------------------------------------------------------

@pytest.fixture(scope="module")
def sweep(cfg) -> pd.DataFrame:
    return sweep_thresholds(
        cfg, seeds=range(0, 300), grid=[0.0, 0.3, 0.6, 0.9, 1.01],
        verify_actions=["read_back", "spell"],
    )


def test_sweep_covers_the_grid(sweep):
    assert set(sweep["threshold"]) == {0.0, 0.3, 0.6, 0.9, 1.01}
    assert set(sweep["verify_action"]) == {"read_back", "spell"}


def test_tuning_uses_training_seeds_only(cfg, sweep):
    assert not set(sweep["episode_seed"]) & set(eval_seeds(cfg))


def test_cheap_time_tunes_towards_more_verification(cfg, sweep):
    """A small lambda should pick a higher threshold than a large one."""
    cheap = tune_global_threshold(sweep, cfg, lam=0.02)
    pricey = tune_global_threshold(sweep, cfg, lam=0.4)
    assert cheap >= pricey


def test_per_type_tuning_returns_every_type(cfg, sweep):
    thresholds, actions = tune_per_type(sweep, cfg, lam=0.1)
    assert set(thresholds) == set(ENTITY_TYPES)
    assert set(actions) == set(ENTITY_TYPES)
    assert all(0.0 <= t <= 1.01 for t in thresholds.values())


def test_hard_types_get_verified_more_than_easy_ones(cfg, sweep):
    thresholds, _ = tune_per_type(sweep, cfg, lam=0.1)
    assert thresholds["alnum_id"] >= thresholds["zip"]


def test_allowing_spelling_never_hurts_the_tuned_objective(cfg, sweep):
    """Spelling is in the search space, so the tuned optimum can only improve."""
    from entitygym.eval.runner import reward_at_lambda as score
    scored = sweep.copy()
    scored["r"] = score(scored, cfg, 0.1)
    table = scored.groupby(["verify_action", "threshold", "entity_type"])["r"].mean()
    for etype in ENTITY_TYPES:
        read_back_best = table.xs((("read_back")), level="verify_action").xs(
            etype, level="entity_type").max()
        overall_best = table.xs(etype, level="entity_type").max()
        assert overall_best >= read_back_best - 1e-9


# -- plots -------------------------------------------------------------------

def test_plots_are_written(cfg, rows, tmp_path):
    summary = summarize(rows, n_resamples=50)
    points = summary.iloc[:1]
    lines = {"sweep": summary}
    pareto = plot_pareto(points, lines, tmp_path / "pareto.png")
    assert pareto.exists() and pareto.stat().st_size > 5000

    by_profile = summarize_by(rows, "caller_profile", n_resamples=50)
    bars = plot_by_profile(by_profile, tmp_path / "bars.png")
    assert bars.exists() and bars.stat().st_size > 5000

