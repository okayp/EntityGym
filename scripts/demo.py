"""Play out one call as a readable transcript, RL side by side with the scaffold.

    python scripts/demo.py --seed 42
    python scripts/demo.py --seed 42 --lam 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.config import load_config  # noqa: E402
from entitygym.env import EntityCaptureEnv  # noqa: E402
from entitygym.policies.baselines import AlwaysSpellThenReadBack, NeverVerify  # noqa: E402
from entitygym.policies.rl import RLPolicy, model_path  # noqa: E402


def play(env: EntityCaptureEnv, policy, seed: int) -> tuple[str, float, int, int, float]:
    """Run one call and return its trace plus a summary."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    total, terminated = 0.0, False
    while not terminated:
        obs, reward, terminated, _, _ = env.step(policy.act(obs))
        total += reward
    correct = sum(o.correct for o in env.outcomes)
    seconds = sum(o.seconds for o in env.outcomes)
    return env.render(), total, correct, len(env.outcomes), seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lam", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    lam = args.lam if args.lam is not None else float(config["env"]["reward"]["lambda_time"])
    env = EntityCaptureEnv(config=config, render_mode="ansi")

    policies = [NeverVerify(config), AlwaysSpellThenReadBack(config)]
    path = model_path(config, lam)
    if path.exists():
        policies.append(RLPolicy.load(path, config, name=f"PPO(lam={lam})"))
    else:
        print(f"(no trained model at {path}; showing baselines only)\n")

    for policy in policies:
        trace, total, correct, n, seconds = play(env, policy, args.seed)
        print(f"\n{'=' * 78}\n{policy.name}\n{'=' * 78}")
        print(trace)
        print(f"  --> {correct}/{n} correct, {seconds:.1f}s spent verifying, "
              f"return {total:+.2f}")


if __name__ == "__main__":
    main()

