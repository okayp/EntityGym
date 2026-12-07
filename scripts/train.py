"""M4: train a PPO policy per lambda value.

    python scripts/train.py --lam 0.1
    python scripts/train.py --sweep
    python scripts/train.py --sweep --exclude-profiles hard_to_recognize --tag holdout

Each run saves a model to ``models/`` and episode logs to ``logs/``. Training
calls come from a seed stream disjoint from the held-out evaluation calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.config import load_config  # noqa: E402
from entitygym.env import EntityCaptureEnv  # noqa: E402
from entitygym.policies.rl import log_dir, model_path  # noqa: E402


def train_one(
    config: dict,
    lam: float,
    total_timesteps: int | None = None,
    exclude_profiles: list[str] | None = None,
    tag: str = "",
    verbose: int = 1,
):
    """Train one policy at the given seconds penalty and save it."""
    import stable_baselines3 as sb3
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.utils import set_random_seed

    rl_cfg = config["rl"]
    steps = int(total_timesteps if total_timesteps is not None else rl_cfg["total_timesteps"])
    seed = int(rl_cfg["seed"])
    set_random_seed(seed)

    allowed = None
    if exclude_profiles:
        allowed = [p for p in config["callers"]["profiles"] if p not in exclude_profiles]
        if not allowed:
            raise ValueError("every caller profile was excluded")

    logs = log_dir(config, lam, tag)
    logs.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        EntityCaptureEnv,
        n_envs=int(rl_cfg["n_envs"]),
        seed=seed,
        monitor_dir=str(logs),
        env_kwargs={
            "config": config,
            "lambda_time": lam,
            "allowed_profiles": allowed,
        },
    )

    algo_cls = getattr(sb3, rl_cfg["algo"])
    model = algo_cls(
        rl_cfg["policy"],
        env,
        seed=seed,
        device="cpu",
        verbose=verbose,
        policy_kwargs={"net_arch": list(rl_cfg["net_arch"])},
        **{k: float(v) if isinstance(v, (int, float)) and k in
           ("learning_rate", "gamma", "gae_lambda", "clip_range", "ent_coef",
            "vf_coef", "max_grad_norm") else v
           for k, v in rl_cfg["hyperparams"].items()},
    )

    start = time.time()
    model.learn(total_timesteps=steps, progress_bar=False)
    elapsed = time.time() - start

    path = model_path(config, lam, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    env.close()
    print(f"  lam={lam:g}{' [' + tag + ']' if tag else ''}: "
          f"{steps} steps in {elapsed:.0f}s -> {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--lam", type=float, default=None,
                        help="train a single lambda (default: the config's lambda_time)")
    parser.add_argument("--sweep", action="store_true",
                        help="train every lambda in eval.lambda_sweep")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--exclude-profiles", nargs="*", default=None,
                        help="caller profiles to hold out of training (M5 generalization)")
    parser.add_argument("--tag", default="", help="suffix for model/log names")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.sweep:
        lambdas = list(config["eval"]["lambda_sweep"])
    else:
        lambdas = [args.lam if args.lam is not None
                   else float(config["env"]["reward"]["lambda_time"])]

    print(f"training {len(lambdas)} policy/policies: lambda = {lambdas}")
    start = time.time()
    for lam in lambdas:
        train_one(
            config, lam,
            total_timesteps=args.timesteps,
            exclude_profiles=args.exclude_profiles,
            tag=args.tag,
            verbose=0 if args.quiet else 1,
        )
    print(f"total {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()

