"""Gate 0 — Glucose-aware carbohydrate safety.

Non-pregnant main meals use fixed gram ceilings. Pregnant main meals use a
meal-specific ceiling calculated from the glucose-regime carbohydrate energy
ratio, the patient's estimated daily energy, and the requested meal share.
Snacks use fixed pregnancy-specific gram ceilings across all glucose regimes.
"""

from __future__ import annotations

from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.verdicts import Violation, GlucoseContext
from src.validation.safety_config import GlucoseAwareConfig


def classify_regime(glucose: GlucoseContext, cfg: GlucoseAwareConfig) -> str:
    """Return high, elevated, or standard from current and predicted glucose."""
    high = cfg.regimes["high"]
    if (high.current_ge is not None and glucose.current >= high.current_ge) or (
        high.max_ge is not None and glucose.max_glucose >= high.max_ge
    ):
        return "high"

    # High is evaluated first. Therefore, the elevated regime only needs lower
    # bounds; any value at or above the high threshold has already returned.
    # This avoids decimal gaps such as 179.5 mg/dL being misclassified as
    # standard when configuration upper bounds are stored as the integer 179.
    elevated = cfg.regimes["elevated"]
    current_is_elevated = (
        elevated.current_lo is not None
        and glucose.current >= elevated.current_lo
    )
    max_is_elevated = (
        elevated.max_lo is not None
        and glucose.max_glucose >= elevated.max_lo
    )
    if current_is_elevated or max_is_elevated:
        return "elevated"

    return "standard"


def pregnancy_main_meal_ceiling_g(
    daily_calories: float,
    meal_pct: float,
    carb_energy_ratio: float,
) -> float:
    """Convert a daily carbohydrate energy ratio into a per-meal gram ceiling."""
    if daily_calories <= 0:
        raise ValueError("daily_calories must be greater than zero")
    if not 0 < meal_pct <= 1:
        raise ValueError("meal_pct must be in the interval (0, 1]")
    if not 0 < carb_energy_ratio <= 1:
        raise ValueError("carb_energy_ratio must be in the interval (0, 1]")

    daily_carb_grams = daily_calories * carb_energy_ratio / 4
    return daily_carb_grams * meal_pct


def pregnancy_daily_carb_advisory(
    patient: PatientProfile,
    cfg: GlucoseAwareConfig,
    *,
    meal_carbs_g: float | None = None,
) -> str | None:
    """Return daily pregnancy carbohydrate advice with the meal contribution."""
    if "pregnancy" not in patient.conditions:
        return None

    message = (
        "You need at least "
        f"{cfg.pregnancy_min_daily_carbs_g:g} g carbohydrate per day during pregnancy."
    )
    if meal_carbs_g is not None:
        message += f" This meal provides {meal_carbs_g:g} g carbohydrate."
    return message


def evaluate(
    patient: PatientProfile,
    meal: Meal,
    glucose: GlucoseContext,
    cfg: GlucoseAwareConfig,
    *,
    daily_calories: float,
    meal_pct: float,
) -> list[Violation]:
    """Reject when total carbohydrates exceed the applicable ceiling.

    The requested meal type is taken from validated patient input rather than
    the LLM-returned meal_type. Hypoglycemia is handled by the caller before
    this function is reached.
    """
    pregnant = "pregnancy" in patient.conditions
    total_carbs = meal.nutrition.total_carbs

    if patient.requested_meal_type == "snack":
        band = cfg.snack_carb_ceiling
        ceiling = band.pregnant if pregnant else band.non_pregnant
        population = "pregnancy" if pregnant else "non-pregnant"
        rule = "snack_carb_ceiling"
        message = (
            f"Snack carbohydrates {total_carbs:g}g exceed the {population} "
            f"snack ceiling {ceiling:g}g"
        )
    else:
        regime = classify_regime(glucose, cfg)
        band = cfg.carb_ceiling[regime]
        rule = "carb_ceiling"

        if pregnant:
            ceiling = round(
                pregnancy_main_meal_ceiling_g(
                    daily_calories=daily_calories,
                    meal_pct=meal_pct,
                    carb_energy_ratio=band.pregnant_energy_ratio,
                ),
                2,
            )
            ratio_pct = band.pregnant_energy_ratio * 100
            message = (
                f"Carbs {total_carbs:g}g exceed the pregnancy {regime} regime "
                f"ceiling {ceiling:.2f}g, calculated from {ratio_pct:g}% of "
                "daily energy and the requested meal share"
            )
        else:
            ceiling = band.non_pregnant_g
            message = (
                f"Carbs {total_carbs:g}g exceed the non-pregnant {regime} "
                f"regime ceiling {ceiling:g}g"
            )

    if total_carbs > ceiling:
        return [Violation(
            gate="glucose_aware",
            rule=rule,
            nutrient="carbs",
            limit=round(ceiling, 2),
            actual=total_carbs,
            message=message,
        )]
    return []
