"""Metrics and bootstrap confidence intervals.

Every metric is a ratio of two sums (correct/entities, seconds/entities,
repairs/initially-wrong...). Bootstrapping resamples whole **calls**, not
entities, because entities within a call share a hidden caller and are not
independent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

#: metric name -> (numerator column or expression, denominator)
_RATIOS: dict[str, tuple[Callable[[pd.DataFrame], pd.Series], Callable[[pd.DataFrame], pd.Series]]] = {
    "accuracy": (lambda d: d["correct"].astype(float), lambda d: pd.Series(1.0, index=d.index)),
    "wrong_accept_rate": (lambda d: 1.0 - d["correct"].astype(float),
                          lambda d: pd.Series(1.0, index=d.index)),
    "seconds_per_entity": (lambda d: d["seconds"], lambda d: pd.Series(1.0, index=d.index)),
    "actions_per_entity": (lambda d: d["n_actions"].astype(float),
                           lambda d: pd.Series(1.0, index=d.index)),
    "reward_per_entity": (lambda d: d["reward"], lambda d: pd.Series(1.0, index=d.index)),
    "repair_rate": (lambda d: d["repaired"].astype(float),
                    lambda d: (~d["first_pass_correct"]).astype(float)),
    "forced_accept_rate": (lambda d: d["forced_accept"].astype(float),
                           lambda d: pd.Series(1.0, index=d.index)),
}

METRICS: tuple[str, ...] = tuple(_RATIOS)


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a bootstrap confidence interval."""

    value: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


def _per_call_sums(df: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate the metric's numerator and denominator per call."""
    num_fn, den_fn = _RATIOS[metric]
    frame = pd.DataFrame({
        "episode_seed": df["episode_seed"].to_numpy(),
        "num": num_fn(df).to_numpy(dtype=float),
        "den": den_fn(df).to_numpy(dtype=float),
    })
    grouped = frame.groupby("episode_seed", sort=True).sum()
    return grouped["num"].to_numpy(), grouped["den"].to_numpy()


def _ratio(num: np.ndarray, den: np.ndarray) -> float:
    total = den.sum()
    return float(num.sum() / total) if total > 0 else float("nan")


def bootstrap_estimate(
    df: pd.DataFrame,
    metric: str,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 7,
) -> Estimate:
    """Point estimate plus a percentile bootstrap CI, resampling calls."""
    num, den = _per_call_sums(df, metric)
    value = _ratio(num, den)
    n_calls = len(num)
    if n_calls == 0 or not np.isfinite(value):
        return Estimate(value, float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_calls, size=(n_resamples, n_calls))
    nums = num[idx].sum(axis=1)
    dens = den[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        samples = np.where(dens > 0, nums / dens, np.nan)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.nanpercentile(samples, [100 * alpha, 100 * (1 - alpha)])
    return Estimate(value, float(lo), float(hi))


def summarize(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    metrics: tuple[str, ...] = METRICS,
    **kwargs: Any,
) -> pd.DataFrame:
    """One row per policy with every metric and its CI."""
    boot = dict(config["eval"]["bootstrap"]) if config else {}
    boot.update(kwargs)
    boot = {
        "n_resamples": int(boot.get("n_resamples", 1000)),
        "ci": float(boot.get("ci", 0.95)),
        "seed": int(boot.get("seed", 7)),
    }
    rows = []
    for policy, group in df.groupby("policy", sort=False):
        row: dict[str, Any] = {"policy": policy, "n_entities": len(group),
                               "n_calls": group["episode_seed"].nunique()}
        for metric in metrics:
            est = bootstrap_estimate(group, metric, **boot)
            row[metric] = est.value
            row[f"{metric}_lo"] = est.lo
            row[f"{metric}_hi"] = est.hi
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by(
    df: pd.DataFrame,
    column: str,
    config: dict[str, Any] | None = None,
    metrics: tuple[str, ...] = ("accuracy", "seconds_per_entity", "repair_rate"),
    **kwargs: Any,
) -> pd.DataFrame:
    """Breakdown of the metrics by ``column`` (entity type, profile, noise)."""
    frames = []
    for value, group in df.groupby(column, sort=True):
        summary = summarize(group, config=config, metrics=metrics, **kwargs)
        summary.insert(1, column, value)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def action_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Mean count of each action per entity, by policy and entity type."""
    action_cols = [c for c in df.columns if c.startswith("n_") and c.isupper() is False]
    action_cols = [c for c in action_cols if c[2:] in
                   ("ACCEPT", "READ_BACK", "ASK_SPELL", "ASK_REPEAT")]
    return (
        df.groupby(["policy", "entity_type"], sort=True)[action_cols]
        .mean()
        .reset_index()
    )

