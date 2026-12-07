"""Wrap a trained Stable-Baselines3 model in the shared :class:`Policy` API.

The wrapper sees exactly the same observation vector as the baselines, so the
evaluation harness cannot tell an RL policy from a hand-written rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import Policy


class RLPolicy(Policy):
    """A trained SB3 model, acting greedily by default."""

    def __init__(
        self,
        config: dict[str, Any],
        model: Any,
        name: str = "PPO",
        deterministic: bool = True,
    ) -> None:
        super().__init__(config, name=name)
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: dict[str, Any],
        name: str | None = None,
        deterministic: bool = True,
        algo: str | None = None,
    ) -> "RLPolicy":
        """Load a saved model from ``path``."""
        import stable_baselines3 as sb3

        algo_name = algo or config["rl"]["algo"]
        algo_cls = getattr(sb3, algo_name)
        model = algo_cls.load(str(path), device="cpu")
        return cls(config, model, name=name or Path(path).stem,
                   deterministic=deterministic)

    def act(self, obs: np.ndarray) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)


def model_path(config: dict[str, Any], lam: float, tag: str = "") -> Path:
    """Canonical save path for the model trained at ``lam``."""
    suffix = f"_{tag}" if tag else ""
    directory = Path(config["rl"]["model_dir"])
    return directory / f"{config['rl']['algo'].lower()}_lam{lam:g}{suffix}.zip"


def log_dir(config: dict[str, Any], lam: float, tag: str = "") -> Path:
    """Canonical monitor-log directory for the run trained at ``lam``."""
    suffix = f"_{tag}" if tag else ""
    return Path(config["rl"]["log_dir"]) / f"{config['rl']['algo'].lower()}_lam{lam:g}{suffix}"


def load_training_curve(directory: str | Path) -> "pd.DataFrame":
    """Read SB3 Monitor logs into a timesteps/return training curve.

    Episodes from every parallel env are merged in wall-clock order, which is
    how SB3's own plotting helper reconstructs the timestep axis.
    """
    import pandas as pd

    files = sorted(Path(directory).glob("*.monitor.csv"))
    if not files:
        raise FileNotFoundError(f"no monitor logs in {directory}")
    frames = [pd.read_csv(f, skiprows=1) for f in files]
    episodes = pd.concat(frames, ignore_index=True).sort_values("t")
    episodes["timesteps"] = episodes["l"].cumsum()
    return episodes.rename(columns={"r": "episode_return", "l": "episode_length"})[
        ["timesteps", "episode_return", "episode_length", "t"]
    ].reset_index(drop=True)

