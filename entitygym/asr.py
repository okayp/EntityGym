"""Simulated ASR: entity-type-aware corruption plus an imperfect confidence score.

A *capture pass* is one attempt at hearing the value. The pass is wrong with a
probability that depends on entity type, length, caller, line noise and the
speaking mode (``initial`` / ``repeat`` / ``spell``). When it is wrong, the
value is corrupted with confusions appropriate to its type -- the "E-set"
letters for IDs, dropped digits in long numbers, plausible spelling variants
for names, mangled domains for emails.

``SimulatedASR`` defines the backend interface; an audio-based backend (M6)
would implement the same :meth:`transcribe` signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .entities import Entity, normalize

MODES: tuple[str, ...] = ("initial", "repeat", "spell")


@dataclass(frozen=True)
class ASRResult:
    """One capture pass.

    ``correct`` is ground truth: it is used by the environment for rewards and
    by the evaluation harness, and never exposed in observations.
    """

    hypothesis: str
    confidence: float
    correct: bool
    mode: str
    error_prob: float


class ASRBackend(Protocol):
    """Interface shared by the simulated backend and any future audio backend."""

    def transcribe(
        self,
        entity: Entity,
        mode: str,
        error_multiplier: float,
        rng: np.random.Generator,
    ) -> ASRResult:
        ...


class SimulatedASR:
    """Character-level ASR error model driven entirely by config."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """``cfg`` is the ``asr`` section of the config."""
        self.cfg = cfg
        self.mode_factors = {k: float(v) for k, v in cfg["mode_factors"].items()}
        self.base_rate = {k: float(v) for k, v in cfg["base_error_rate"].items()}
        self.reference_length = {k: float(v) for k, v in cfg["reference_length"].items()}
        self.length_exponent = float(cfg["length_exponent"])
        self.max_error_prob = float(cfg["max_error_prob"])
        self.conf_cfg = cfg["confidence"]
        self.conf = cfg["confusions"]
        edits = cfg["n_edits"]
        self._edit_counts = np.asarray([int(k) for k in edits], dtype=int)
        weights = np.asarray([float(v) for v in edits.values()], dtype=float)
        self._edit_probs = weights / weights.sum()

    # -- error probability ---------------------------------------------------

    def error_prob(self, entity: Entity, mode: str, error_multiplier: float) -> float:
        """Probability that a pass in ``mode`` mis-transcribes ``entity``."""
        if mode not in self.mode_factors:
            raise ValueError(f"unknown mode: {mode!r}")
        length_factor = (
            entity.length / self.reference_length[entity.etype]
        ) ** self.length_exponent
        p = (
            self.base_rate[entity.etype]
            * length_factor
            * error_multiplier
            * self.mode_factors[mode]
        )
        return float(min(p, self.max_error_prob))

    # -- transcription -------------------------------------------------------

    def transcribe(
        self,
        entity: Entity,
        mode: str,
        error_multiplier: float,
        rng: np.random.Generator,
    ) -> ASRResult:
        """Run one capture pass and return the hypothesis and its confidence."""
        p = self.error_prob(entity, mode, error_multiplier)
        is_error = bool(rng.random() < p)
        if is_error:
            hypothesis = self._corrupt(entity, rng)
            correct = entity.matches(hypothesis)
            # _corrupt guarantees a different normalized value; be defensive.
            if correct:  # pragma: no cover - defensive
                is_error, correct = False, True
        else:
            hypothesis = entity.value
            correct = True
        confidence = self.sample_confidence(correct, rng)
        return ASRResult(
            hypothesis=hypothesis,
            confidence=confidence,
            correct=correct,
            mode=mode,
            error_prob=p,
        )

    def sample_confidence(self, correct: bool, rng: np.random.Generator) -> float:
        """Sample a confidence score from the correct/incorrect Beta mixture."""
        spec = self.conf_cfg["correct" if correct else "incorrect"]
        return float(rng.beta(float(spec["alpha"]), float(spec["beta"])))

    # -- corruption ----------------------------------------------------------

    def _corrupt(self, entity: Entity, rng: np.random.Generator) -> str:
        """Corrupt a value until it no longer matches after normalization."""
        n_edits = int(rng.choice(self._edit_counts, p=self._edit_probs))
        for _ in range(12):
            value = entity.value
            for _ in range(n_edits):
                value = self._apply_edit(entity.etype, value, rng)
            if normalize(entity.etype, value) != entity.normalized:
                return value
        return self._force_difference(entity, rng)

    def _apply_edit(self, etype: str, value: str, rng: np.random.Generator) -> str:
        if etype in ("zip", "phone"):
            return self._edit_digits(value, rng)
        if etype == "dob":
            return self._edit_dob(value, rng)
        if etype == "alnum_id":
            return self._edit_alnum(value, rng)
        if etype == "name":
            return self._edit_name(value, rng)
        if etype == "email":
            return self._edit_email(value, rng)
        raise ValueError(f"unknown entity type: {etype!r}")  # pragma: no cover

    def _force_difference(self, entity: Entity, rng: np.random.Generator) -> str:
        """Last-resort edit: substitute one character for a guaranteed mismatch."""
        chars = list(entity.value)
        positions = [i for i, c in enumerate(chars) if c.isalnum()]
        idx = int(rng.choice(positions))
        current = chars[idx]
        pool = "0123456789" if current.isdigit() else "abcdefghijklmnopqrstuvwxyz"
        alt = [c for c in pool if c != current.lower()]
        replacement = str(rng.choice(alt))
        chars[idx] = replacement.upper() if current.isupper() else replacement
        return "".join(chars)

    # -- per-type edits ------------------------------------------------------

    def _pick_op(self, ops: dict[str, float], available: list[str],
                 rng: np.random.Generator) -> str:
        weights = np.asarray([float(ops[o]) for o in available], dtype=float)
        if weights.sum() <= 0:  # pragma: no cover - config guard
            return available[0]
        return str(rng.choice(available, p=weights / weights.sum()))

    def _substitute_char(self, char: str, table: dict[str, list[str]],
                         rng: np.random.Generator, fallback_pool: str) -> str:
        options = table.get(char.upper(), table.get(char, []))
        if options:
            replacement = str(rng.choice(list(options)))
        else:
            alt = [c for c in fallback_pool if c != char.upper()]
            replacement = str(rng.choice(alt))
        return replacement.lower() if char.islower() else replacement

    def _edit_digits(self, value: str, rng: np.random.Generator) -> str:
        ops_cfg = self.conf["digit_ops"]
        long_min = int(self.conf["long_sequence_min_length"])
        available = ["substitute", "transpose"]
        if len(value) >= long_min:
            available += ["drop", "duplicate"]
        if len(value) < 2:
            available.remove("transpose")
        op = self._pick_op(ops_cfg, available, rng)
        chars = list(value)
        idx = int(rng.integers(0, len(chars)))
        if op == "substitute":
            chars[idx] = self._substitute_char(chars[idx], self.conf["digits"], rng, "0123456789")
        elif op == "drop":
            del chars[idx]
        elif op == "duplicate":
            chars.insert(idx, chars[idx])
        else:  # transpose
            idx = int(rng.integers(0, len(chars) - 1))
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)

    def _edit_dob(self, value: str, rng: np.random.Generator) -> str:
        year, month, day = value.split("-")
        teen_tens = self.conf["teen_tens"]
        available = ["substitute"]
        if int(day) <= 12 and day != month:
            available.append("month_day_swap")
        if day in teen_tens:
            available.append("teen_tens")
        op = self._pick_op(self.conf["dob_ops"], available, rng)
        if op == "month_day_swap":
            return f"{year}-{day}-{month}"
        if op == "teen_tens":
            return f"{year}-{month}-{teen_tens[day]}"
        field = int(rng.choice([0, 1, 2], p=[0.4, 0.3, 0.3]))
        parts = [year, month, day]
        chars = list(parts[field])
        idx = int(rng.integers(0, len(chars)))
        chars[idx] = self._substitute_char(chars[idx], self.conf["digits"], rng, "0123456789")
        parts[field] = "".join(chars)
        return "-".join(parts)

    def _edit_alnum(self, value: str, rng: np.random.Generator) -> str:
        chars = list(value)
        available = ["substitute", "cross"]
        if len(chars) >= 2:
            available.append("transpose")
        op = self._pick_op(self.conf["alnum_ops"], available, rng)
        if op == "transpose":
            idx = int(rng.integers(0, len(chars) - 1))
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            return "".join(chars)
        idx = int(rng.integers(0, len(chars)))
        char = chars[idx]
        if op == "cross" and char.upper() in self.conf["alnum_cross"]:
            table = self.conf["alnum_cross"]
        else:
            table = self.conf["digits"] if char.isdigit() else self.conf["letters"]
        pool = "0123456789" if char.isdigit() else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        chars[idx] = self._substitute_char(char, table, rng, pool)
        return "".join(chars)

    def _edit_name(self, value: str, rng: np.random.Generator) -> str:
        parts = value.split()
        idx = int(rng.integers(0, len(parts)))
        part = parts[idx]
        variants = self.conf["name_variants"].get(part.lower())
        available = ["phonetic", "letter"]
        if variants:
            available.append("variant")
        op = self._pick_op(self.conf["name_ops"], available, rng)
        if op == "variant":
            parts[idx] = str(rng.choice(list(variants))).capitalize()
            return " ".join(parts)
        if op == "phonetic":
            subs = [(a, b) for a, b in self.conf["phonetic_substitutions"]
                    if a in part.lower()]
            if subs:
                pattern, replacement = subs[int(rng.integers(0, len(subs)))]
                lowered = part.lower()
                pos = lowered.find(pattern)
                new = part[:pos] + replacement + part[pos + len(pattern):]
                parts[idx] = new.capitalize()
                return " ".join(parts)
        chars = list(part)
        pos = int(rng.integers(0, len(chars)))
        chars[pos] = self._substitute_char(
            chars[pos], self.conf["letters"], rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        )
        parts[idx] = "".join(chars)
        return " ".join(parts)

    def _edit_email(self, value: str, rng: np.random.Generator) -> str:
        local, _, domain = value.partition("@")
        domain_variants = self.conf["domain_variants"].get(domain)
        digits = [i for i, c in enumerate(local) if c.isdigit()]
        separators = [i for i, c in enumerate(local) if c in "._"]
        available = ["local_letter"]
        if domain_variants:
            available.append("domain_mangle")
        if digits:
            available.append("drop_digit")
        if separators:
            available.append("separator_swap")
        op = self._pick_op(self.conf["email_ops"], available, rng)
        if op == "domain_mangle":
            return f"{local}@{rng.choice(list(domain_variants))}"
        chars = list(local)
        if op == "drop_digit":
            del chars[int(rng.choice(digits))]
        elif op == "separator_swap":
            pos = int(rng.choice(separators))
            chars[pos] = "_" if chars[pos] == "." else "."
        else:
            letters = [i for i, c in enumerate(chars) if c.isalpha()]
            pos = int(rng.choice(letters))
            chars[pos] = self._substitute_char(
                chars[pos], self.conf["letters"], rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            )
        return f"{''.join(chars)}@{domain}"


def make_asr(cfg: dict[str, Any]) -> ASRBackend:
    """Build the ASR backend named in the ``asr`` config section."""
    backend = cfg.get("backend", "simulated")
    if backend == "simulated":
        return SimulatedASR(cfg)
    raise ValueError(f"unknown ASR backend: {backend!r}")


def confidence_auroc(
    asr: SimulatedASR, rng: np.random.Generator, n: int = 20000
) -> float:
    """Monte-Carlo AUROC of the confidence score for separating correct passes.

    This is the probability that a correct pass gets a higher confidence than an
    incorrect one, i.e. how informative (but imperfect) the signal is.
    """
    correct = np.asarray([asr.sample_confidence(True, rng) for _ in range(n)])
    wrong = np.asarray([asr.sample_confidence(False, rng) for _ in range(n)])
    wins = (correct[:, None] > wrong[None, :]).mean() if n <= 2000 else _auroc(correct, wrong)
    return float(wins)


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank-based AUROC (memory-friendly for large samples)."""
    values = np.concatenate([pos, neg])
    order = values.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    n_pos, n_neg = len(pos), len(neg)
    rank_sum = ranks[:n_pos].sum()
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

