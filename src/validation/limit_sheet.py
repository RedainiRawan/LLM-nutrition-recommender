"""Gate 2 — General Limit Sheet (v3).

Saturated fat remains a deterministic reject rule. Fiber is calculated as a
meal-specific target and reported only as advice; low fiber never rejects a
meal. Calories/carbohydrate/protein/fat remain display-only values.
"""

from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import BaseModel

from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.verdicts import Violation
from src.validation.safety_config import LimitSheetConfig

_MEAL_DISTRIBUTION_PATH = Path(__file__).resolve().parents[2] / "config" / "meal_distribution.yaml"
_MEAL_DISTRIBUTION: dict[str, float] = yaml.safe_load(
    _MEAL_DISTRIBUTION_PATH.read_text(encoding="utf-8")
)["distribution"]


def get_meal_pct(meal_type: str) -> float:
    """Fraction of daily calories/macros allotted to this meal type."""
    return _MEAL_DISTRIBUTION[meal_type]


class NutrientLimits(BaseModel):
    """Patient-specific, meal-specific nutrient targets."""

    max_calories: float
    max_carbs: float
    max_protein: float
    max_fat: float
    min_fiber: float
    max_saturated_fat: float


def calculate_limits(
    patient: PatientProfile,
    meal_type: str,
    daily_calories: float,
    config: LimitSheetConfig,
) -> NutrientLimits:
    """Derive per-meal nutrient targets from daily energy and meal share."""
    meal_pct = get_meal_pct(meal_type)
    ratios = config.daily_ratios

    return NutrientLimits(
        max_calories=daily_calories * meal_pct,
        max_carbs=daily_calories * ratios.carbs / 4 * meal_pct,
        max_protein=daily_calories * ratios.protein / 4 * meal_pct,
        max_fat=daily_calories * ratios.fat / 9 * meal_pct,
        min_fiber=config.fiber_per_1000kcal * (daily_calories / 1000) * meal_pct,
        max_saturated_fat=daily_calories * config.satfat_ratio / 9 * meal_pct,
    )


def get_fiber_advisory(meal: Meal, limits: NutrientLimits) -> str | None:
    """Return advice when the meal provides less fiber than the scaled target."""
    actual = meal.nutrition.total_fiber
    if actual >= limits.min_fiber:
        return None
    return (
        f"You need at least {limits.min_fiber:.2f} g fiber for this meal; "
        f"this meal provides {actual:g} g."
    )


def check_meal_against_limits(meal: Meal, limits: NutrientLimits) -> list[Violation]:
    """Reject only when saturated fat is above the meal-specific ceiling."""
    violations: list[Violation] = []
    n = meal.nutrition

    if n.total_saturated_fat > limits.max_saturated_fat:
        violations.append(Violation(
            gate="limit_sheet",
            rule="satfat",
            nutrient="saturated_fat",
            limit=limits.max_saturated_fat,
            actual=n.total_saturated_fat,
            message=(
                f"Saturated fat {n.total_saturated_fat:g}g exceeds target "
                f"{limits.max_saturated_fat:.2f}g"
            ),
        ))

    return violations
