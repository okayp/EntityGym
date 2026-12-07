"""Caller profiles, line-noise levels and caller behaviour.

The caller profile and the true noise level are *hidden* state: the agent never
observes them, it can only infer them from how passes have gone so far.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import weighted_choice


@dataclass(frozen=True)
class CallerProfile:
    """A hidden caller type: how hard they are to transcribe, how attentive."""

    name: str
    asr_multiplier: float
    catch_prob: float


@dataclass(frozen=True)
class NoiseLevel:
    """A hidden line-noise level and the index used for the noisy observation."""

    name: str
    multiplier: float
    index: float


@dataclass
class Caller:
    """A simulated caller for one call."""

    profile: CallerProfile
    noise: NoiseLevel
    confirm_correct_prob: float
    observation_noise_std: float

    @property
    def error_multiplier(self) -> float:
        """Combined caller x line-noise multiplier on the ASR error rate."""
        return self.profile.asr_multiplier * self.noise.multiplier

    def observed_noise(self, rng: np.random.Generator) -> float:
        """A noisy, observable estimate of the line-noise level in [0, 1]."""
        value = self.noise.index + rng.normal(0.0, self.observation_noise_std)
        return float(np.clip(value, 0.0, 1.0))

    def respond_to_read_back(self, hypothesis_correct: bool, rng: np.random.Generator) -> bool:
        """Answer a read-back: ``True`` means the caller said "yes".

        A correct value is confirmed with ``confirm_correct_prob`` (small chance
        of a false "no"); a wrong value is rejected with the profile's catch
        probability, otherwise it is wrongly confirmed.
        """
        if hypothesis_correct:
            return bool(rng.random() < self.confirm_correct_prob)
        return bool(rng.random() >= self.profile.catch_prob)


def load_profiles(cfg: dict[str, Any]) -> dict[str, CallerProfile]:
    """Build the caller profiles from the ``callers`` config section."""
    return {
        name: CallerProfile(
            name=name,
            asr_multiplier=float(spec["asr_multiplier"]),
            catch_prob=float(spec["catch_prob"]),
        )
        for name, spec in cfg["profiles"].items()
    }


def load_noise_levels(cfg: dict[str, Any]) -> dict[str, NoiseLevel]:
    """Build the noise levels from the ``noise`` config section."""
    return {
        name: NoiseLevel(
            name=name,
            multiplier=float(spec["multiplier"]),
            index=float(spec["index"]),
        )
        for name, spec in cfg["levels"].items()
    }


class CallerFactory:
    """Samples a hidden caller profile and noise level for each call."""

    def __init__(self, caller_cfg: dict[str, Any], noise_cfg: dict[str, Any]) -> None:
        self.caller_cfg = caller_cfg
        self.noise_cfg = noise_cfg
        self.profiles = load_profiles(caller_cfg)
        self.noise_levels = load_noise_levels(noise_cfg)

    def sample(
        self,
        rng: np.random.Generator,
        profile: str | None = None,
        noise: str | None = None,
        allowed_profiles: list[str] | None = None,
    ) -> Caller:
        """Sample a caller for one call.

        ``profile`` / ``noise`` force a specific choice (used by evaluation
        breakdowns); ``allowed_profiles`` restricts sampling (used by the
        held-out-profile generalization test).
        """
        if profile is None:
            options = self.caller_cfg["profiles"]
            if allowed_profiles is not None:
                options = {k: v for k, v in options.items() if k in allowed_profiles}
                if not options:
                    raise ValueError("allowed_profiles excluded every caller profile")
            profile = weighted_choice(rng, options)
        if noise is None:
            noise = weighted_choice(rng, self.noise_cfg["levels"])
        return Caller(
            profile=self.profiles[profile],
            noise=self.noise_levels[noise],
            confirm_correct_prob=float(self.caller_cfg["confirm_correct_prob"]),
            observation_noise_std=float(self.noise_cfg["observation_noise_std"]),
        )

