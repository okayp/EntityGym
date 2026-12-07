"""Entity generators and normalizers."""

from __future__ import annotations

import re

import pytest

from entitygym.config import make_rng
from entitygym.entities import (
    ENTITY_TYPES,
    Entity,
    generate_call_entities,
    generate_entity,
    normalize,
    sample_entity_type,
)

_PATTERNS = {
    "zip": re.compile(r"^[1-9]\d{4}$"),
    "phone": re.compile(r"^\d{10}$"),
    "dob": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "name": re.compile(r"^[A-Za-z]+ [A-Za-z]+$"),
    "email": re.compile(r"^[a-z0-9._]+@[a-z]+\.[a-z]+$"),
    "alnum_id": re.compile(r"^[A-Z0-9]{6}$"),
}


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_generated_values_have_expected_shape(cfg, etype):
    rng = make_rng(0)
    for _ in range(200):
        entity = generate_entity(etype, rng, cfg["entities"])
        assert _PATTERNS[etype].match(entity.value), entity.value


def test_alnum_ids_mix_letters_and_digits(cfg):
    rng = make_rng(1)
    for _ in range(200):
        value = generate_entity("alnum_id", rng, cfg["entities"]).value
        assert any(c.isalpha() for c in value) and any(c.isdigit() for c in value)


@pytest.mark.parametrize("etype", ENTITY_TYPES)
def test_generation_is_deterministic_under_a_seed(cfg, etype):
    a = [generate_entity(etype, make_rng(7), cfg["entities"]).value for _ in range(3)]
    b = [generate_entity(etype, make_rng(7), cfg["entities"]).value for _ in range(3)]
    assert a == b


def test_normalization_rules():
    # Numeric types ignore separators and case.
    assert normalize("phone", "(415) 555-0192") == "4155550192"
    assert normalize("dob", "1987-03-14") == "19870314"
    assert normalize("alnum_id", "b74 d92") == "B74D92"
    # Names are case-insensitive with collapsed whitespace.
    assert normalize("name", "  Siobhan   Kearney ") == "siobhan kearney"
    # Emails are case-insensitive but internal spaces still make them wrong.
    assert normalize("email", " J.Doe92@Gmail.com ") == "j.doe92@gmail.com"
    assert normalize("email", "j.doe92@g mail.com") != "j.doe92@gmail.com"


def test_entity_matches_and_length():
    entity = Entity("dob", "1987-03-14")
    assert entity.length == 8
    assert entity.matches("1987 03 14")
    assert not entity.matches("1987-03-15")


def test_call_has_three_to_five_entities(cfg):
    rng = make_rng(3)
    for _ in range(100):
        entities = generate_call_entities(rng, cfg["entities"])
        assert 3 <= len(entities) <= 5
        assert all(e.etype in ENTITY_TYPES for e in entities)


def test_entity_type_sampling_covers_all_types(cfg):
    rng = make_rng(4)
    seen = {sample_entity_type(rng, cfg["entities"]) for _ in range(500)}
    assert seen == set(ENTITY_TYPES)


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        normalize("passport", "X1")

