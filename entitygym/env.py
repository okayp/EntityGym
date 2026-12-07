"""`EntityCaptureEnv`: one episode is one call, one step is one agent decision.

The agent hears a value through the simulated ASR and repeatedly chooses to
``ACCEPT`` it, ``READ_BACK`` for confirmation, ``ASK_SPELL`` or ``ASK_REPEAT``.
Accepting a correct value pays ``+R_correct``, accepting a wrong one costs
``R_wrong``, and every second of call time is charged at ``lambda_time``.

The caller profile, the true line-noise level and the true value are hidden:
they drive the dynamics but never appear in the observation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .asr import MODES, ASRResult, make_asr
from .caller import Caller, CallerFactory
from .config import load_config
from .entities import ENTITY_TYPES, Entity, generate_call_entities, normalize
from .timing import ACTIONS, CORRECTION, INITIAL_PASS, TimeModel

#: Action indices (also the order of the `Discrete(4)` action space).
ACCEPT, READ_BACK, ASK_SPELL, ASK_REPEAT = range(4)

#: One name per observation feature, in order. Used by tests and plots.
OBS_FEATURE_NAMES: tuple[str, ...] = (
    *(f"type_{t}" for t in ENTITY_TYPES),
    "entity_length",
    "confidence",
    *(f"mode_{m}" for m in MODES),
    "n_passes",
    "agreement",
    "confirmed",
    "last_read_back_rejected",
    *(f"n_{a.lower()}" for a in ACTIONS),
    "entities_done",
    "call_read_back_reject_rate",
    "call_mean_confidence",
    "noise_estimate",
)
OBS_DIM = len(OBS_FEATURE_NAMES)


@dataclass
class EntityOutcome:
    """Everything the evaluation harness needs about one captured entity."""

    entity_type: str
    true_value: str
    accepted_value: str
    correct: bool
    seconds: float
    n_actions: int
    n_passes: int
    first_pass_correct: bool
    caller_profile: str
    noise_level: str
    forced_accept: bool
    action_counts: dict[str, int] = field(default_factory=dict)

    @property
    def repaired(self) -> bool:
        """A first pass that was wrong but ended up accepted correctly."""
        return (not self.first_pass_correct) and self.correct


class EntityCaptureEnv(gym.Env):
    """Gymnasium environment for entity capture over a noisy phone line."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        config: dict[str, Any] | str | Path | None = None,
        lambda_time: float | None = None,
        allowed_profiles: list[str] | None = None,
        render_mode: str | None = None,
    ) -> None:
        """Build an environment.

        Args:
            config: a loaded config dict, a path to a YAML file, or ``None`` for
                ``configs/default.yaml``.
            lambda_time: override the reward's seconds penalty (used for the
                lambda sweep that traces the RL frontier).
            allowed_profiles: restrict which caller profiles are sampled (used
                for the held-out-profile generalization test).
            render_mode: ``"human"`` prints a readable call trace, ``"ansi"``
                returns it as a string.
        """
        super().__init__()
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.entity_cfg = self.cfg["entities"]
        self.env_cfg = self.cfg["env"]
        self.asr = make_asr(self.cfg["asr"])
        self.caller_factory = CallerFactory(self.cfg["callers"], self.cfg["noise"])
        self.time_model = TimeModel.from_config(self.cfg["timing"])

        reward_cfg = self.env_cfg["reward"]
        self.r_correct = float(reward_cfg["correct"])
        self.r_wrong = float(reward_cfg["wrong"])
        self.lambda_time = float(
            lambda_time if lambda_time is not None else reward_cfg["lambda_time"]
        )
        self.max_actions = int(self.env_cfg["max_actions_per_entity"])
        obs_cfg = self.env_cfg["obs"]
        self._max_length = float(obs_cfg["max_entity_length"])
        self._max_passes = float(obs_cfg["max_passes"])
        self._max_entities = float(self.entity_cfg["entities_per_call"]["max"])
        self.allowed_profiles = allowed_profiles
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        # Per-call state (set in reset).
        self.caller: Caller | None = None
        self.entities: list[Entity] = []
        self.outcomes: list[EntityOutcome] = []
        self.trace: list[str] = []

    # -- gym API -------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new call. ``options`` may force ``profile`` / ``noise``."""
        super().reset(seed=seed)
        options = options or {}
        self.caller = self.caller_factory.sample(
            self.np_random,
            profile=options.get("profile"),
            noise=options.get("noise"),
            allowed_profiles=self.allowed_profiles,
        )
        self.entities = generate_call_entities(self.np_random, self.entity_cfg)
        self.outcomes = []
        self.trace = [
            f"--- call: {len(self.entities)} entities "
            f"[hidden: profile={self.caller.profile.name}, noise={self.caller.noise.name}]"
        ]
        # Call-level history.
        self._entity_index = 0
        self._call_confidences: list[float] = []
        self._call_read_backs = 0
        self._call_read_backs_rejected = 0

        self._start_entity()
        return self._observe(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Take one agent decision on the current entity."""
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action!r}")

        forced = self._actions_this_entity >= self.max_actions
        if forced:
            action = ACCEPT

        seconds = 0.0
        reward = 0.0
        entity_done = False
        entity = self.entities[self._entity_index]
        length = entity.length
        trace_mark = len(self.trace)

        if action == ACCEPT:
            correct = entity.matches(self.hypothesis)
            reward += self.r_correct if correct else self.r_wrong
            entity_done = True
            self.trace.append(
                f"  {'FORCED ' if forced else ''}ACCEPT   "
                f"{'OK ' if correct else 'BAD'} '{self.hypothesis}'"
            )
        elif action == READ_BACK:
            seconds += self.time_model.cost(ACTIONS[READ_BACK], length)
            hypothesis_correct = entity.matches(self.hypothesis)
            said_yes = self.caller.respond_to_read_back(hypothesis_correct, self.np_random)
            self._call_read_backs += 1
            self._last_read_back_rejected = not said_yes
            if said_yes:
                self._confirmed.add(normalize(entity.etype, self.hypothesis))
                self.trace.append(
                    f"  READ_BACK ({seconds:.1f}s) '{self.hypothesis}' -> caller says YES"
                )
            else:
                # The caller rejects and immediately repeats the value.
                self._call_read_backs_rejected += 1
                seconds += self.time_model.cost(CORRECTION, length)
                self.trace.append(
                    f"  READ_BACK ({seconds:.1f}s) '{self.hypothesis}' -> caller says NO, repeats"
                )
                self._capture("repeat")
        elif action == ASK_SPELL:
            seconds += self.time_model.cost(ACTIONS[ASK_SPELL], length)
            self.trace.append(f"  ASK_SPELL ({seconds:.1f}s)")
            self._capture("spell")
        else:  # ASK_REPEAT
            seconds += self.time_model.cost(ACTIONS[ASK_REPEAT], length)
            self.trace.append(f"  ASK_REPEAT ({seconds:.1f}s)")
            self._capture("repeat")

        reward -= self.lambda_time * seconds
        self.trace[trace_mark] = f"{self.trace[trace_mark]:<62} r={reward:+6.2f}"
        self._actions_this_entity += 1
        self._action_counts[action] += 1
        self._entity_seconds += seconds

        info: dict[str, Any] = {}
        terminated = False
        if entity_done:
            outcome = self._finish_entity(entity, forced)
            info["outcome"] = asdict(outcome)
            self._entity_index += 1
            terminated = self._entity_index >= len(self.entities)
            if not terminated:
                self._start_entity()

        info.update(self._info(entity_done=entity_done, action=action, forced=forced))
        if terminated:
            info["call_outcomes"] = [asdict(o) for o in self.outcomes]
        if self.render_mode == "human" and terminated:
            self.render()
        obs = self._observe() if not terminated else self._terminal_obs()
        return obs, float(reward), terminated, False, info

    def render(self) -> str | None:
        """Return (or print) a human-readable trace of the call so far."""
        text = "\n".join(self.trace)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    # -- internals -----------------------------------------------------------

    def _start_entity(self) -> None:
        """Begin the next entity with a free initial capture pass."""
        self._actions_this_entity = 0
        self._action_counts = {a: 0 for a in range(len(ACTIONS))}
        self._passes: list[ASRResult] = []
        self._confirmed: set[str] = set()
        self._last_read_back_rejected = False
        entity = self.entities[self._entity_index]
        self._entity_seconds = self.time_model.cost(INITIAL_PASS, entity.length)
        self._capture("initial")
        self._first_pass_correct = self._passes[0].correct
        self.trace.append(
            f"[{entity.etype}] true='{entity.value}' | heard='{self.hypothesis}' "
            f"(conf {self._passes[0].confidence:.2f})"
        )

    def _capture(self, mode: str) -> None:
        """Run one ASR pass and make its output the current hypothesis."""
        entity = self.entities[self._entity_index]
        result = self.asr.transcribe(
            entity, mode, self.caller.error_multiplier, self.np_random
        )
        self._passes.append(result)
        self.hypothesis = result.hypothesis
        self._call_confidences.append(result.confidence)
        if mode != "initial":
            self.trace.append(
                f"       heard='{result.hypothesis}' (conf {result.confidence:.2f}, {mode})"
            )

    def _finish_entity(self, entity: Entity, forced: bool) -> EntityOutcome:
        outcome = EntityOutcome(
            entity_type=entity.etype,
            true_value=entity.value,
            accepted_value=self.hypothesis,
            correct=entity.matches(self.hypothesis),
            seconds=self._entity_seconds,
            n_actions=self._actions_this_entity,
            n_passes=len(self._passes),
            first_pass_correct=self._first_pass_correct,
            caller_profile=self.caller.profile.name,
            noise_level=self.caller.noise.name,
            forced_accept=forced,
            action_counts={ACTIONS[a]: n for a, n in self._action_counts.items()},
        )
        self.outcomes.append(outcome)
        return outcome

    def _observe(self) -> np.ndarray:
        """Build the flat, normalized observation (no hidden state)."""
        entity = self.entities[self._entity_index]
        last = self._passes[-1]
        norm_hypothesis = normalize(entity.etype, self.hypothesis)
        agreement = sum(
            1 for p in self._passes if normalize(entity.etype, p.hypothesis) == norm_hypothesis
        )
        features: list[float] = []
        features += [1.0 if entity.etype == t else 0.0 for t in ENTITY_TYPES]
        features.append(entity.length / self._max_length)
        features.append(last.confidence)
        features += [1.0 if last.mode == m else 0.0 for m in MODES]
        features.append(len(self._passes) / self._max_passes)
        features.append(agreement / self._max_passes)
        features.append(1.0 if norm_hypothesis in self._confirmed else 0.0)
        features.append(1.0 if self._last_read_back_rejected else 0.0)
        features += [self._action_counts[a] / self.max_actions for a in range(len(ACTIONS))]
        features.append(self._entity_index / self._max_entities)
        features.append(
            self._call_read_backs_rejected / self._call_read_backs
            if self._call_read_backs
            else 0.0
        )
        features.append(
            float(np.mean(self._call_confidences)) if self._call_confidences else 0.0
        )
        features.append(self.caller.observed_noise(self.np_random))
        return np.clip(np.asarray(features, dtype=np.float32), 0.0, 1.0)

    def _terminal_obs(self) -> np.ndarray:
        return np.zeros(OBS_DIM, dtype=np.float32)

    def _info(
        self, entity_done: bool = False, action: int | None = None, forced: bool = False
    ) -> dict[str, Any]:
        """Evaluation-only metadata. Never fed to a policy."""
        index = min(self._entity_index, len(self.entities) - 1)
        entity = self.entities[index]
        return {
            "entity_type": entity.etype,
            "true_value": entity.value,
            "hypothesis": self.hypothesis,
            "caller_profile": self.caller.profile.name,
            "noise_level": self.caller.noise.name,
            "seconds": self._entity_seconds,
            "entity_done": entity_done,
            "forced_accept": forced,
            "action": ACTIONS[action] if action is not None else None,
        }


def make_env(
    config: dict[str, Any] | str | Path | None = None, **kwargs: Any
) -> EntityCaptureEnv:
    """Convenience constructor (handy for SB3's vectorized env helpers)."""
    return EntityCaptureEnv(config=config, **kwargs)

