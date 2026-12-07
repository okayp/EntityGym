"""ASR error model, confidence model and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from entitygym.asr import SimulatedASR, _auroc, make_asr
from entitygym.caller import CallerFactory
from entitygym.config import make_rng
from entitygym.entities import ENTITY_TYPES, Entity, generate_entity

N_SAMPLES = 10000
TOLERANCE = 0.02  # +-2 percentage points


def _measure_error_rate(cfg, etype, mode, multiplier, n=N_SAMPLES, seed=11):
    rng = make_rng(seed)
    asr = SimulatedASR(cfg["asr"])
    errors = 0
    for _ in range(n):
        entity = generate_entity(etype, rng, cfg["entities"])
        errors += not asr.transcribe(entity, mode, multiplier, rng).correct
    return errors / n


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_error_rate_matches_configured_target(cfg, etype):
    """Average caller (1.0x) with medium noise (1.6x) on an initial pass."""
    target = cfg["asr"]["targets_average_medium_initial"][etype]
    multiplier = (
        cfg["callers"]["profiles"]["average"]["asr_multiplier"]
        * cfg["noise"]["levels"]["medium"]["multiplier"]
    )
    measured = _measure_error_rate(cfg, etype, "initial", multiplier)
    assert abs(measured - target) <= TOLERANCE, f"{etype}: {measured:.3f} vs {target:.3f}"


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_mode_factors_order_error_rates(cfg, etype):
    """Spelling is the most reliable mode, repeating is better than the first try."""
    multiplier = 1.6
    rates = {
        mode: _measure_error_rate(cfg, etype, mode, multiplier, n=4000)
        for mode in ("initial", "repeat", "spell")
    }
    assert rates["spell"] <= rates["repeat"] <= rates["initial"] + TOLERANCE


def test_error_probability_formula(cfg):
    asr = SimulatedASR(cfg["asr"])
    entity = Entity("zip", "94107")
    base = cfg["asr"]["base_error_rate"]["zip"]
    assert asr.error_prob(entity, "initial", 1.0) == pytest.approx(base)
    assert asr.error_prob(entity, "spell", 1.0) == pytest.approx(
        base * cfg["asr"]["mode_factors"]["spell"]
    )
    assert asr.error_prob(entity, "initial", 2.0) == pytest.approx(2 * base)


def test_error_probability_is_capped(cfg):
    asr = SimulatedASR(cfg["asr"])
    entity = Entity("alnum_id", "B74D92")
    assert asr.error_prob(entity, "initial", 1000.0) == cfg["asr"]["max_error_prob"]


def test_longer_entities_are_harder(cfg):
    asr = SimulatedASR(cfg["asr"])
    short = asr.error_prob(Entity("name", "Jon Xu"), "initial", 1.0)
    long = asr.error_prob(Entity("name", "Oluwaseun Quintanilla"), "initial", 1.0)
    assert long > short


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_corruption_always_changes_the_normalized_value(cfg, etype):
    rng = make_rng(5)
    asr = SimulatedASR(cfg["asr"])
    for _ in range(500):
        entity = generate_entity(etype, rng, cfg["entities"])
        corrupted = asr._corrupt(entity, rng)
        assert not entity.matches(corrupted), (entity.value, corrupted)


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_transcription_is_deterministic_under_a_seed(cfg, etype):
    def run():
        rng = make_rng(99)
        asr = SimulatedASR(cfg["asr"])
        out = []
        for _ in range(50):
            entity = generate_entity(etype, rng, cfg["entities"])
            result = asr.transcribe(entity, "initial", 2.0, rng)
            out.append((entity.value, result.hypothesis, round(result.confidence, 9)))
        return out

    assert run() == run()


def test_confidence_auroc_is_in_the_configured_range(cfg):
    rng = make_rng(21)
    asr = SimulatedASR(cfg["asr"])
    n = 50000
    correct = np.asarray([asr.sample_confidence(True, rng) for _ in range(n)])
    wrong = np.asarray([asr.sample_confidence(False, rng) for _ in range(n)])
    auroc = _auroc(correct, wrong)
    low, high = cfg["asr"]["confidence"]["target_auroc"]
    assert low <= auroc <= high, auroc


def test_confidence_does_not_leak_ground_truth(cfg):
    """The correct and incorrect confidence distributions must overlap."""
    rng = make_rng(22)
    asr = SimulatedASR(cfg["asr"])
    correct = np.asarray([asr.sample_confidence(True, rng) for _ in range(5000)])
    wrong = np.asarray([asr.sample_confidence(False, rng) for _ in range(5000)])
    assert correct.min() < wrong.max() and wrong.max() > correct.mean()
    assert (wrong > np.median(correct)).mean() > 0.1


def test_end_to_end_error_rate_with_caller_and_noise(cfg):
    """A hard caller on a bad line is much worse than a clear caller on a good one."""
    rng = make_rng(31)
    asr = SimulatedASR(cfg["asr"])
    factory = CallerFactory(cfg["callers"], cfg["noise"])
    easy = factory.sample(rng, profile="clear", noise="low")
    hard = factory.sample(rng, profile="hard_to_recognize", noise="high")
    entity = Entity("alnum_id", "B74D92")
    assert asr.error_prob(entity, "initial", easy.error_multiplier) < 0.2
    assert asr.error_prob(entity, "initial", hard.error_multiplier) > 0.8


def test_make_asr_rejects_unknown_backend(cfg):
    with pytest.raises(ValueError):
        make_asr({**cfg["asr"], "backend": "whisper"})

