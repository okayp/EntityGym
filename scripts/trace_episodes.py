"""M2 report: print human-readable traces of a few example calls.

    python scripts/trace_episodes.py --episodes 3 --policy spell_then_read_back

Policies here are throwaway hand-written rules just to exercise the dynamics;
the real baselines arrive in M3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.env import (  # noqa: E402
    ACCEPT,
    ASK_REPEAT,
    ASK_SPELL,
    OBS_FEATURE_NAMES,
    READ_BACK,
    EntityCaptureEnv,
)


def _f(obs: np.ndarray, name: str) -> float:
    return float(obs[OBS_FEATURE_NAMES.index(name)])


def never_verify(obs: np.ndarray) -> int:
    return ACCEPT


def always_read_back(obs: np.ndarray) -> int:
    return ACCEPT if _f(obs, "confirmed") > 0.5 else READ_BACK


def spell_then_read_back(obs: np.ndarray) -> int:
    if _f(obs, "confirmed") > 0.5:
        return ACCEPT
    if round(_f(obs, "n_ask_spell") * 5) == 0:
        return ASK_SPELL
    return READ_BACK


def confidence_threshold(obs: np.ndarray) -> int:
    if _f(obs, "confirmed") > 0.5 or _f(obs, "confidence") >= 0.7:
        return ACCEPT
    if round(_f(obs, "n_passes") * 6) <= 1:
        return ASK_REPEAT
    return READ_BACK


POLICIES = {
    "never_verify": never_verify,
    "always_read_back": always_read_back,
    "spell_then_read_back": spell_then_read_back,
    "confidence_threshold": confidence_threshold,
}


def run(env: EntityCaptureEnv, policy, seed: int) -> float:
    obs, _ = env.reset(seed=seed)
    total, terminated = 0.0, False
    while not terminated:
        obs, reward, terminated, _, _ = env.step(policy(obs))
        total += reward
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", default=None, choices=sorted(POLICIES))
    args = parser.parse_args()

    names = [args.policy] if args.policy else list(POLICIES)
    env = EntityCaptureEnv(config=args.config, render_mode="ansi")

    for episode in range(args.episodes):
        seed = args.seed + episode
        print(f"\n{'=' * 78}\nEPISODE seed={seed}\n{'=' * 78}")
        for name in names:
            total = run(env, POLICIES[name], seed)
            seconds = sum(o.seconds for o in env.outcomes)
            correct = sum(o.correct for o in env.outcomes)
            print(f"\n### {name}")
            print(env.render())
            print(
                f"  -> {correct}/{len(env.outcomes)} correct, "
                f"{seconds:.1f}s, return {total:+.2f}"
            )


if __name__ == "__main__":
    main()

