"""Entity generators and normalizers.

An *entity* is one exact value a voice agent has to capture from a caller
(a zip code, a phone number, a date of birth, a name, an email, an ID code).
Each type has a generator and a normalizer; the normalizer defines what
"exactly right" means when the agent commits a value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

ENTITY_TYPES: tuple[str, ...] = ("zip", "phone", "dob", "name", "email", "alnum_id")

#: Characters stripped before comparing numeric / alphanumeric values.
_STRIP_CHARS = re.compile(r"[\s\-().,/]")


@dataclass(frozen=True)
class Entity:
    """One value to capture, with its type and true string form."""

    etype: str
    value: str

    @property
    def normalized(self) -> str:
        """The canonical form used for exact-match comparison."""
        return normalize(self.etype, self.value)

    @property
    def length(self) -> int:
        """Length in characters of the normalized value (drives cost + errors)."""
        return len(self.normalized)

    def matches(self, hypothesis: str) -> bool:
        """True if ``hypothesis`` is an exact match after normalization."""
        return normalize(self.etype, hypothesis) == self.normalized


def normalize(etype: str, value: str) -> str:
    """Normalize a value for comparison.

    Numeric and alphanumeric types are upper-cased with separators stripped;
    names are lower-cased with whitespace collapsed; emails are lower-cased and
    only outer whitespace is stripped (so a mangled ``"g mail.com"`` stays
    wrong).
    """
    if etype in ("zip", "phone", "dob", "alnum_id"):
        return _STRIP_CHARS.sub("", value).upper()
    if etype == "name":
        return " ".join(value.lower().split())
    if etype == "email":
        return value.lower().strip()
    raise ValueError(f"unknown entity type: {etype!r}")


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def _gen_zip(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    length = int(cfg["zip"]["length"])
    first = str(rng.integers(1, 10))
    rest = "".join(str(d) for d in rng.integers(0, 10, size=length - 1))
    return first + rest


def _gen_phone(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    pcfg = cfg["phone"]
    area = str(rng.choice(pcfg["area_codes"]))
    if rng.random() < float(pcfg["fictional_exchange_prob"]):
        exchange = str(pcfg["fictional_exchange"])
    else:
        exchange = str(rng.integers(2, 10)) + "".join(
            str(d) for d in rng.integers(0, 10, size=2)
        )
    line = "".join(str(d) for d in rng.integers(0, 10, size=4))
    return area + exchange + line


_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _gen_dob(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    dcfg = cfg["dob"]
    year = int(rng.integers(int(dcfg["year_min"]), int(dcfg["year_max"]) + 1))
    month = int(rng.integers(1, 13))
    day = int(rng.integers(1, _DAYS_IN_MONTH[month - 1] + 1))
    return f"{year:04d}-{month:02d}-{day:02d}"


def _gen_name(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    ncfg = cfg["name"]
    first = str(rng.choice(ncfg["first"]))
    last = str(rng.choice(ncfg["last"]))
    return f"{first} {last}"


def _gen_email(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    ecfg = cfg["email"]
    first = str(rng.choice(cfg["name"]["first"])).lower()
    last = str(rng.choice(cfg["name"]["last"])).lower()
    weights = np.asarray(ecfg["separator_weights"], dtype=float)
    sep = str(rng.choice(ecfg["separators"], p=weights / weights.sum()))
    local = (first[0] if rng.random() < float(ecfg["initial_only_prob"]) else first) + sep + last
    if rng.random() < float(ecfg["digit_suffix_prob"]):
        local += str(rng.integers(1, int(ecfg["digit_suffix_max"]) + 1))
    domain = str(rng.choice(ecfg["domains"]))
    return f"{local}@{domain}"


def _gen_alnum_id(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    acfg = cfg["alnum_id"]
    alphabet = list(str(acfg["alphabet"]))
    length = int(acfg["length"])
    letters = [c for c in alphabet if c.isalpha()]
    digits = [c for c in alphabet if c.isdigit()]
    while True:
        value = "".join(str(c) for c in rng.choice(alphabet, size=length))
        # Keep IDs genuinely alphanumeric (the hardest category).
        if any(c in letters for c in value) and any(c in digits for c in value):
            return value


_GENERATORS = {
    "zip": _gen_zip,
    "phone": _gen_phone,
    "dob": _gen_dob,
    "name": _gen_name,
    "email": _gen_email,
    "alnum_id": _gen_alnum_id,
}


def generate_entity(etype: str, rng: np.random.Generator, cfg: dict[str, Any]) -> Entity:
    """Generate one entity of the given type.

    ``cfg`` is the ``entities`` section of the config.
    """
    if etype not in _GENERATORS:
        raise ValueError(f"unknown entity type: {etype!r}")
    return Entity(etype=etype, value=_GENERATORS[etype](rng, cfg))


def sample_entity_type(rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    """Sample an entity type according to the configured weights."""
    types = list(cfg["types"])
    weights = np.asarray(cfg["type_weights"], dtype=float)
    return str(rng.choice(types, p=weights / weights.sum()))


def generate_call_entities(rng: np.random.Generator, cfg: dict[str, Any]) -> list[Entity]:
    """Generate the 3-5 entities asked for during one call."""
    bounds = cfg["entities_per_call"]
    n = int(rng.integers(int(bounds["min"]), int(bounds["max"]) + 1))
    return [generate_entity(sample_entity_type(rng, cfg), rng, cfg) for _ in range(n)]

