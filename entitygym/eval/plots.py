"""Matplotlib figures for the results report.

Colors come from the validated categorical palette (blue / orange / aqua /
violet). That four-slot set clears the all-pairs CVD and normal-vision floors
on the light chart surface; aqua sits below 3:1 contrast, so every mark that
uses it is also directly labelled and mirrored in the CSV tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

#: Categorical slots, in fixed order. Never cycled, never reassigned by rank.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

#: Distinct marker per fixed baseline, so identity never rests on color alone.
POINT_MARKERS = ("o", "s", "^", "D", "P", "X")

#: One-hue blue ramp for ORDERED series (the lambda sweep): magnitude, not
#: identity, so it takes an ordinal ramp rather than categorical hues. Steps
#: 250-650, light->dark; the lightest clears 2:1 on the light surface.
ORDINAL = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlesize": 12,
})


def _slots(n: int, ramp: Sequence[str] = SERIES) -> list[str]:
    """Take ``n`` colors from a ramp in fixed order, never cycling.

    Cycling would give two series the same color, so ask for a ramp that is
    big enough -- or fold the extra series into "Other".
    """
    if n > len(ramp):
        raise ValueError(
            f"{n} series needs more slots than the {len(ramp)}-color ramp provides; "
            "fold series together or facet instead of cycling hues"
        )
    if ramp is ORDINAL and n < len(ramp):
        # Spread the requested steps across the ramp so gaps stay visible.
        step = (len(ramp) - 1) / max(n - 1, 1)
        return [ramp[round(i * step)] for i in range(n)]
    return list(ramp[:n])


def _style(ax: plt.Axes) -> None:
    """Recessive chrome: hairline grid, no top/right spines."""
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_pareto(
    points: pd.DataFrame,
    lines: Mapping[str, pd.DataFrame],
    out_path: str | Path,
    title: str = "Accuracy vs call time spent verifying",
    subtitle: str | None = None,
) -> Path:
    """The headline figure: accuracy against seconds spent per entity.

    Args:
        points: fixed baselines, one row each, with ``policy``,
            ``seconds_per_entity``, ``accuracy`` (+ ``accuracy_lo/hi``).
        lines: label -> swept frontier with the same columns.
        out_path: PNG destination.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    _style(ax)

    colors = _slots(len(lines))
    for i, (label, frame) in enumerate(lines.items()):
        frame = frame.sort_values("seconds_per_entity")
        ax.plot(
            frame["seconds_per_entity"], frame["accuracy"],
            color=colors[i], linewidth=2.0, marker="o",
            markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.0,
            label=label, zorder=3 + i,
        )

    # Fixed baselines are ink-colored with distinct markers and direct labels,
    # so they stay identifiable without spending a categorical slot.
    ax.margins(x=0.14)
    x_mid = points["seconds_per_entity"].max() if len(points) else 0.0
    for i, row in enumerate(points.itertuples()):
        marker = POINT_MARKERS[i % len(POINT_MARKERS)]
        ax.errorbar(
            row.seconds_per_entity, row.accuracy,
            yerr=[[row.accuracy - row.accuracy_lo], [row.accuracy_hi - row.accuracy]],
            fmt=marker, markersize=9, color=INK, ecolor=MUTED, elinewidth=1.2,
            capsize=3, markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=10,
        )
        right_edge = row.seconds_per_entity >= 0.8 * x_mid
        ax.annotate(
            row.policy, (row.seconds_per_entity, row.accuracy),
            textcoords="offset points",
            xytext=(-11, 7) if right_edge else (11, -4),
            ha="right" if right_edge else "left",
            va="bottom" if right_edge else "baseline",
            fontsize=9, color=INK_SECONDARY,
        )

    ax.set_xlabel("seconds spent per entity")
    ax.set_ylabel("exact-match accuracy")
    ax.set_title(title, color=INK, loc="left", pad=26 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, va="bottom",
                fontsize=9, color=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_by_profile(
    breakdown: pd.DataFrame,
    out_path: str | Path,
    policies: Sequence[str] | None = None,
    column: str = "caller_profile",
    title: str = "Accuracy and time by caller profile",
) -> Path:
    """Grouped bars, one panel per measure.

    Accuracy and seconds live on separate axes in separate panels -- never two
    y-scales on one chart.
    """
    policies = list(policies) if policies else list(dict.fromkeys(breakdown["policy"]))
    groups = list(dict.fromkeys(breakdown[column]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    specs = [
        ("accuracy", "exact-match accuracy", "{:.2f}"),
        ("seconds_per_entity", "seconds per entity", "{:.1f}"),
    ]
    width = 0.8 / max(len(policies), 1)
    colors = _slots(len(policies))
    for ax, (metric, ylabel, fmt) in zip(axes, specs):
        _style(ax)
        for i, policy in enumerate(policies):
            rows = breakdown[breakdown["policy"] == policy].set_index(column)
            values = [rows.loc[g, metric] if g in rows.index else 0.0 for g in groups]
            offsets = [j - 0.4 + width * (i + 0.5) for j in range(len(groups))]
            bars = ax.bar(
                offsets, values, width=width * 0.92,  # the gap keeps bars separate
                color=colors[i], label=policy, zorder=3,
                edgecolor=SURFACE, linewidth=1.0,
            )
            # Rotated so neighbouring values never collide.
            ax.bar_label(bars, fmt=fmt, fontsize=7, color=INK_SECONDARY,
                         padding=3, rotation=90)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("_", "\n") for g in groups], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.22)

    axes[0].set_title("Accuracy", color=INK, loc="left")
    axes[1].set_title("Verification time", color=INK, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncols=min(len(policies), 4),
        loc="lower center", fontsize=9, labelcolor=INK_SECONDARY,
    )
    fig.suptitle(title, color=INK, x=0.012, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    return _save(fig, out_path)


#: Verification actions, in the order they are drawn. ACCEPT is excluded --
#: it happens exactly once per entity, so it carries no information.
VERIFY_ACTIONS = ("READ_BACK", "ASK_SPELL", "ASK_REPEAT")


def plot_action_distribution(
    rows: pd.DataFrame,
    out_path: str | Path,
    policy: str | None = None,
    order: Sequence[str] | None = None,
    title: str | None = None,
) -> Path:
    """Which verification action the policy picks for which entity type.

    ``rows`` are entity rows from the runner; one policy at a time.
    """
    if policy is not None:
        rows = rows[rows["policy"] == policy]
    name = policy or str(rows["policy"].iloc[0])
    groups = list(order) if order else sorted(rows["entity_type"].unique())
    means = rows.groupby("entity_type")[[f"n_{a}" for a in VERIFY_ACTIONS]].mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    _style(ax)
    colors = _slots(len(VERIFY_ACTIONS))
    width = 0.8 / len(VERIFY_ACTIONS)
    for i, action in enumerate(VERIFY_ACTIONS):
        values = [means.loc[g, f"n_{action}"] if g in means.index else 0.0 for g in groups]
        offsets = [j - 0.4 + width * (i + 0.5) for j in range(len(groups))]
        bars = ax.bar(offsets, values, width=width * 0.9, color=colors[i],
                      label=action, zorder=3, edgecolor=SURFACE, linewidth=1.0)
        ax.bar_label(bars, fmt="{:.2f}", fontsize=7.5, color=INK_SECONDARY,
                     padding=2, rotation=90)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("mean count per entity")
    ax.set_xlabel("entity type")
    ax.margins(y=0.2)
    ax.set_title(title or f"Which action {name} chooses, by entity type",
                 color=INK, loc="left", pad=22)
    ax.text(0.0, 1.015, "every entity also ends in exactly one ACCEPT",
            transform=ax.transAxes, va="bottom", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, ncols=3)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_effort_by_profile(
    rows: pd.DataFrame,
    out_path: str | Path,
    policies: Sequence[str],
    order: Sequence[str] | None = None,
    title: str = "Does the policy spend more on the callers it struggles with?",
) -> Path:
    """Verification effort per caller profile, absolute and self-relative.

    The right panel divides by each policy's own mean, which is the thing the
    absolute panel hides: how sharply a policy *reallocates* effort.
    """
    policies = list(policies)
    groups = list(order) if order else sorted(rows["caller_profile"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = _slots(len(policies))
    width = 0.8 / max(len(policies), 1)

    means = rows.groupby(["policy", "caller_profile"])["seconds"].mean()
    overall = rows.groupby("policy")["seconds"].mean()

    for panel, (ax, relative) in enumerate(zip(axes, (False, True))):
        _style(ax)
        for i, policy in enumerate(policies):
            values = []
            for g in groups:
                value = means.get((policy, g), 0.0)
                if relative:
                    base = overall.get(policy, 0.0)
                    value = value / base if base > 0 else 0.0
                values.append(value)
            offsets = [j - 0.4 + width * (i + 0.5) for j in range(len(groups))]
            bars = ax.bar(offsets, values, width=width * 0.92, color=colors[i],
                          label=policy, zorder=3, edgecolor=SURFACE, linewidth=1.0)
            ax.bar_label(bars, fmt="{:.2f}", fontsize=7, color=INK_SECONDARY,
                         padding=3, rotation=90)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("_", "\n") for g in groups], fontsize=9)
        ax.margins(y=0.22)
        if relative:
            ax.axhline(1.0, color=BASELINE, linewidth=1.0, zorder=2)
            ax.set_ylabel("seconds / that policy's own average")
            ax.set_title("Relative effort (1.0 = its own average)", color=INK, loc="left")
        else:
            ax.set_ylabel("seconds per entity")
            ax.set_title("Absolute effort", color=INK, loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=min(len(policies), 4),
               loc="lower center", fontsize=9, labelcolor=INK_SECONDARY)
    fig.suptitle(title, color=INK, x=0.012, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    return _save(fig, out_path)


def plot_training_curves(
    curves: Mapping[str, pd.DataFrame],
    out_path: str | Path,
    window: int = 500,
    title: str = "PPO training curves",
) -> Path:
    """Smoothed episode return against environment steps, one line per run.

    Each curve needs ``timesteps`` and ``episode_return`` columns.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5))
    _style(ax)
    colors = _slots(len(curves), ORDINAL)
    for i, (label, frame) in enumerate(curves.items()):
        smoothed = frame["episode_return"].rolling(window, min_periods=max(window // 5, 1)).mean()
        ax.plot(
            frame["timesteps"], smoothed,
            color=colors[i], linewidth=2.0, label=label, zorder=3 + i,
        )
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"episode return (rolling mean, {window} episodes)")
    ax.set_title(title, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
              title="seconds penalty", title_fontsize=9)
    fig.tight_layout()
    return _save(fig, out_path)


def _save(fig: plt.Figure, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _unused(*args: Any) -> None:  # pragma: no cover - keeps linters quiet
    pass

