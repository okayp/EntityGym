"""EntityGym: learning *when* a voice agent should verify what it heard."""

from .asr import ASRResult, SimulatedASR, make_asr
from .caller import Caller, CallerFactory, CallerProfile, NoiseLevel
from .config import DEFAULT_CONFIG_PATH, load_config, make_rng
from .entities import ENTITY_TYPES, Entity, generate_entity, normalize
from .env import (
    OBS_DIM,
    OBS_FEATURE_NAMES,
    EntityCaptureEnv,
    EntityOutcome,
    make_env,
)
from .timing import ACTIONS, TimeModel

__all__ = [
    "ACTIONS",
    "OBS_DIM",
    "OBS_FEATURE_NAMES",
    "EntityCaptureEnv",
    "EntityOutcome",
    "make_env",
    "ASRResult",
    "Caller",
    "CallerFactory",
    "CallerProfile",
    "DEFAULT_CONFIG_PATH",
    "ENTITY_TYPES",
    "Entity",
    "NoiseLevel",
    "SimulatedASR",
    "TimeModel",
    "generate_entity",
    "load_config",
    "make_asr",
    "make_rng",
    "normalize",
]

__version__ = "0.1.0"

