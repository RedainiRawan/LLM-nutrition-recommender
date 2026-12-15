"""Verdict, violation, and advisory data models for deterministic safety gates."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from src.generation.meal_schema import Meal


class Verdict(str, Enum):
    PASS = "pass"
    REJECT = "reject"
    HYPO_CORRECTION = "hypo_correction"


_SEVERITY = {Verdict.PASS: 0, Verdict.REJECT: 1, Verdict.HYPO_CORRECTION: 2}


def worst(a: Verdict, b: Verdict) -> Verdict:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


@dataclass
class GlucoseContext:
    current: float
    predicted_30: float
    predicted_60: float
    predicted_90: float
    trend: str

    @property
    def max_glucose(self) -> float:
        return max(self.current, self.predicted_30, self.predicted_60, self.predicted_90)


@dataclass
class Violation:
    gate: str
    rule: str
    nutrient: str | None = None
    limit: float | None = None
    actual: float | None = None
    message: str = ""


@dataclass
class CandidateVerdict:
    meal_id: str
    verdict: Verdict = Verdict.PASS
    violations: list[Violation] = field(default_factory=list)
    sodium_advisory: "SodiumAdvisory | None" = None
    fiber_advisory: str | None = None
    pregnancy_carb_advisory: str | None = None
    instruction: str | None = None

    def reject(self, v: Violation) -> None:
        self.violations.append(v)
        self.verdict = Verdict.REJECT


@dataclass
class SafetyLimitResult:
    verdicts: list[CandidateVerdict]
    survivors: list[Meal]
    hypo: bool = False
    instruction: str | None = None
