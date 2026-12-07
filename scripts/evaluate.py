"""M3 report: run every baseline through the shared harness and write results/.

    python scripts/evaluate.py --config configs/default.yaml
    python scripts/evaluate.py --quick          # small run while developing

Writes CSV tables and PNG plots to ``results/``. Baselines are tuned on
training seeds only; every policy is then evaluated on the same held-out
evaluation seeds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.config import load_config  # noqa: E402
from entitygym.entities import ENTITY_TYPES  # noqa: E402
from entitygym.eval.metrics import summarize, summarize_by  # noqa: E402
from entitygym.eval.plots import (  # noqa: E402
    plot_action_distribution,
    plot_by_profile,
    plot_pareto,
    plot_training_curves,
)
from entitygym.eval.runner import eval_seeds, make_env, run_policy  # noqa: E402
from entitygym.eval.tuning import (  # noqa: E402
    VERIFY_ACTIONS,
    sweep_thresholds,
    tune_global_threshold,
    tune_per_type,
)
from entitygym.policies.baselines import (  # noqa: E402
    ThresholdPolicy,
    fixed_baselines,
    per_type_threshold,
)
from entitygym.policies.rl import (  # noqa: E402
    RLPolicy,
    load_training_curve,
    log_dir,
    model_path,
)

FIXED_BASELINES = ("NeverVerify", "AlwaysReadBack", "AlwaysSpellThenReadBack")
FRONTIER_GRID = (0.0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)


def _quick(config: dict) -> dict:
    """Shrink the run for development."""
    config["eval"]["n_calls"] = 400
    config["eval"]["tuning"]["n_calls"] = 300
    config["eval"]["tuning"]["threshold_grid"] = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
    config["eval"]["bootstrap"]["n_resamples"] = 200
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="results")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-rl", action="store_true",
                        help="skip trained models even if they exist")
    parser.add_argument("--rl-tag", default="",
                        help="evaluate models saved with this tag instead")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.quick:
        config = _quick(config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = eval_seeds(config)
    env = make_env(config)
    lam_default = float(config["env"]["reward"]["lambda_time"])
    lambdas = list(config["eval"]["lambda_sweep"])

    # -- 1. tune the threshold baselines on training seeds only --------------
    start = time.time()
    print(f"tuning thresholds on {config['eval']['tuning']['n_calls']} training calls...")
    sweep = sweep_thresholds(config)
    print(f"  swept {sweep['policy'].nunique()} grid points in {time.time() - start:.1f}s")

    tuning_rows = []
    per_type_by_lambda: dict[float, tuple[dict, dict]] = {}
    for lam in sorted({*lambdas, lam_default}):
        t_global = tune_global_threshold(sweep, config, lam)
        thresholds, _ = tune_per_type(sweep, config, lam, allow_spell=False)
        spell_thresholds, spell_actions = tune_per_type(sweep, config, lam, allow_spell=True)
        per_type_by_lambda[lam] = (thresholds, (spell_thresholds, spell_actions))
        action_names = {v: k for k, v in VERIFY_ACTIONS.items()}
        tuning_rows.append({
            "lambda": lam,
            "global_threshold": t_global,
            **{f"t_{e}": thresholds[e] for e in ENTITY_TYPES},
            **{f"spell_t_{e}": spell_thresholds[e] for e in ENTITY_TYPES},
            **{f"spell_action_{e}": action_names[spell_actions[e]] for e in ENTITY_TYPES},
        })
    pd.DataFrame(tuning_rows).to_csv(out / "tuned_thresholds.csv", index=False)
    print(f"  wrote {out / 'tuned_thresholds.csv'}")

    # -- 2. evaluate every policy on the held-out seeds ----------------------
    print(f"\nevaluating on {len(seeds)} held-out calls...")
    frames: list[pd.DataFrame] = []

    for policy in fixed_baselines(config):
        frames.append(run_policy(policy, env, seeds))

    for t in FRONTIER_GRID:
        policy = ThresholdPolicy(config, threshold=t)
        frames.append(run_policy(policy, env, seeds, policy_name=f"ConfThreshold(t={t:.2f})"))

    for lam in lambdas:
        thresholds, (spell_thresholds, spell_actions) = per_type_by_lambda[lam]
        frames.append(run_policy(
            per_type_threshold(config, thresholds),
            env, seeds, policy_name=f"PerTypeThreshold(lam={lam})",
        ))
        frames.append(run_policy(
            per_type_threshold(config, spell_thresholds, spell_actions),
            env, seeds, policy_name=f"PerTypeThreshold+Spell(lam={lam})",
        ))

    rl_names: list[str] = []
    if not args.no_rl:
        for lam in lambdas:
            path = model_path(config, lam, args.rl_tag)
            if not path.exists():
                print(f"  (no model at {path} - skipping)")
                continue
            name = f"PPO(lam={lam})" + (f"[{args.rl_tag}]" if args.rl_tag else "")
            policy = RLPolicy.load(path, config, name=name)
            frames.append(run_policy(policy, env, seeds))
            rl_names.append(name)

    rows = pd.concat(frames, ignore_index=True)
    rows.to_csv(out / "entity_rows.csv.gz", index=False, compression="gzip")
    print(f"  {len(rows)} entity rows in {time.time() - start:.1f}s")

    # -- 3. tables -----------------------------------------------------------
    summary = summarize(rows, config)
    summary.to_csv(out / "summary.csv", index=False)
    for column, filename in (
        ("entity_type", "by_entity_type.csv"),
        ("caller_profile", "by_caller_profile.csv"),
        ("noise_level", "by_noise_level.csv"),
    ):
        summarize_by(rows, column, config).to_csv(out / filename, index=False)

    # -- 4. sanity check -----------------------------------------------------
    never = rows[rows["policy"] == "NeverVerify"]
    first_pass_accuracy = never["first_pass_correct"].mean()
    print(
        f"\nsanity: NeverVerify accuracy {never['correct'].mean():.4f} "
        f"vs first-pass accuracy {first_pass_accuracy:.4f} "
        f"(difference {abs(never['correct'].mean() - first_pass_accuracy):.5f})"
    )

    # -- 5. plots ------------------------------------------------------------
    points = summary[summary["policy"].isin(FIXED_BASELINES)]
    lines = {}
    if rl_names:
        # The headline series takes the first categorical slot.
        lines["PPO (lambda sweep)"] = summary[summary["policy"].isin(rl_names)]
    lines.update({
        "PerTypeThreshold + Spell (tuned)": summary[
            summary["policy"].str.startswith("PerTypeThreshold+Spell")
        ],
        "ConfidenceThreshold (t sweep)": summary[
            summary["policy"].str.startswith("ConfThreshold")
        ],
        "PerTypeThreshold (tuned per lambda)": summary[
            summary["policy"].str.startswith("PerTypeThreshold(")
        ],
    })
    name = "pareto.png" if rl_names else "pareto_baselines.png"
    plot_pareto(
        points, lines, out / name,
        subtitle=f"{len(seeds)} held-out calls - error bars are 95% bootstrap CIs",
    )

    main_policies = [
        "NeverVerify",
        f"PerTypeThreshold+Spell(lam={lam_default})",
        "AlwaysSpellThenReadBack",
    ]
    rl_main = f"PPO(lam={lam_default})" + (f"[{args.rl_tag}]" if args.rl_tag else "")
    if rl_main in rl_names:
        main_policies.insert(0, rl_main)
    by_profile = summarize_by(
        rows[rows["policy"].isin(main_policies)], "caller_profile", config
    )
    plot_by_profile(by_profile, out / "by_caller_profile.png", policies=main_policies)

    if rl_main in rl_names:
        plot_action_distribution(
            rows, out / "action_distribution.png", policy=rl_main, order=list(ENTITY_TYPES)
        )

    if rl_names:
        curves = {}
        for lam in lambdas:
            directory = log_dir(config, lam, args.rl_tag)
            if directory.exists():
                try:
                    curves[f"lambda = {lam}"] = load_training_curve(directory)
                except FileNotFoundError:
                    pass
        if curves:
            plot_training_curves(curves, out / "training_curves.png")
    print(f"  wrote plots to {out}/")

    # -- 6. console table ----------------------------------------------------
    pd.set_option("display.width", 160)
    view = summary[[
        "policy", "accuracy", "accuracy_lo", "accuracy_hi", "wrong_accept_rate",
        "seconds_per_entity", "repair_rate", "actions_per_entity", "reward_per_entity",
    ]].copy()
    print("\n" + view.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\ntotal {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()

