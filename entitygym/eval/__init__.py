"""Evaluation harness: runner, metrics, tuning and plots."""

from .metrics import Estimate, METRICS, summarize, summarize_by
from .plots import plot_by_profile, plot_pareto
from .runner import eval_seeds, make_env, reward_at_lambda, run_policy, tuning_seeds
from .tuning import sweep_thresholds, tune_global_threshold, tune_per_type, tuned_policies

__all__ = [
    "Estimate",
    "METRICS",
    "eval_seeds",
    "make_env",
    "plot_by_profile",
    "plot_pareto",
    "reward_at_lambda",
    "run_policy",
    "summarize",
    "summarize_by",
    "sweep_thresholds",
    "tune_global_threshold",
    "tune_per_type",
    "tuned_policies",
    "tuning_seeds",
]

