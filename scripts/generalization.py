"""M5: does a policy that never met the hardest callers still handle them?

Trains are done separately (``scripts/train.py --exclude-profiles ...``); this
script evaluates the held-out policy against the one trained on every profile,
on calls forced to each caller profile.

    python scripts/train.py --sweep --exclude-profiles hard_to_recognize --tag holdout
    python scripts/generalization.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.config import load_config  # noqa: E402
from entitygym.eval.metrics import summarize  # noqa: E402
from entitygym.eval.plots import plot_effort_by_profile  # noqa: E402
from entitygym.eval.runner import eval_seeds, make_env, run_policy  # noqa: E402
from entitygym.eval.tuning import sweep_thresholds, tune_per_type  # noqa: E402
from entitygym.policies.baselines import per_type_threshold  # noqa: E402
from entitygym.policies.rl import RLPolicy, model_path  # noqa: E402

HELD_OUT = "hard_to_recognize"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="results")
    parser.add_argument("--held-out", default=HELD_OUT)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--n-calls", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.n_calls:
        config["eval"]["n_calls"] = args.n_calls
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lam = args.lam if args.lam is not None else float(config["env"]["reward"]["lambda_time"])
    seeds = eval_seeds(config)
    env = make_env(config)
    profiles = list(config["callers"]["profiles"])
    start = time.time()

    policies = {}
    for tag, label in (("", "PPO (trained on all profiles)"),
                       ("holdout", f"PPO ({args.held_out} held out of training)")):
        path = model_path(config, lam, tag)
        if not path.exists():
            raise SystemExit(f"missing model {path} - train it first (see --help)")
        policies[label] = RLPolicy.load(path, config, name=label)

    # A tuned baseline for reference: it never saw any caller during "training"
    # beyond the grid search, so it is the control for "how hard is this profile".
    sweep = sweep_thresholds(config)
    thresholds, actions = tune_per_type(sweep, config, lam, allow_spell=True)
    policies["PerTypeThreshold+Spell (tuned)"] = per_type_threshold(
        config, thresholds, actions, name="PerTypeThreshold+Spell (tuned)"
    )

    frames = []
    for label, policy in policies.items():
        for profile in profiles:
            df = run_policy(policy, env, seeds, policy_name=label,
                            reset_options={"profile": profile})
            df["eval_profile"] = profile
            frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    print(f"  evaluated {len(policies)} policies x {len(profiles)} profiles "
          f"in {time.time() - start:.0f}s")

    records = []
    for (label, profile), group in rows.groupby(["policy", "eval_profile"], sort=False):
        summary = summarize(group, config).iloc[0]
        records.append({
            "policy": label,
            "eval_profile": profile,
            "seen_in_training": not (label.endswith("held out of training)")
                                     and profile == args.held_out),
            **{k: summary[k] for k in (
                "accuracy", "accuracy_lo", "accuracy_hi", "seconds_per_entity",
                "repair_rate", "reward_per_entity")},
        })
    table = pd.DataFrame(records)
    table.to_csv(out / "generalization.csv", index=False)
    rows.to_csv(out / "generalization_rows.csv.gz", index=False, compression="gzip")

    all_profiles = "PPO (trained on all profiles)"
    holdout = f"PPO ({args.held_out} held out of training)"
    plot_effort_by_profile(
        rows, out / "effort_by_profile.png",
        policies=[all_profiles, holdout, "PerTypeThreshold+Spell (tuned)"],
        order=["clear", "average", "distracted", args.held_out],
    )

    pd.set_option("display.width", 160)
    view = table.pivot(index="eval_profile", columns="policy",
                       values=["accuracy", "seconds_per_entity"])
    print(f"\nlambda = {lam}, {len(seeds)} calls per cell\n")
    print(view.to_string(float_format=lambda v: f"{v:.3f}"))

    drop = (table[(table.policy == all_profiles) & (table.eval_profile == args.held_out)]
            ["accuracy"].iloc[0]
            - table[(table.policy == holdout) & (table.eval_profile == args.held_out)]
            ["accuracy"].iloc[0])
    print(f"\naccuracy drop on the held-out profile: {100 * drop:+.2f} pp")
    print(f"wrote {out / 'generalization.csv'}")


if __name__ == "__main__":
    main()

