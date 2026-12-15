"""Layer 1 orchestrator: glucose-aware → condition-specific → limit sheet."""

from __future__ import annotations
import logging

from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.verdicts import Verdict, CandidateVerdict, GlucoseContext, SafetyLimitResult
from src.validation.safety_config import SafetyLimitConfig
from src.validation import glucose_aware
from src.validation import specific_conditions
from src.validation.limit_sheet import (
    calculate_limits,
    check_meal_against_limits,
    get_fiber_advisory,
    get_meal_pct,
)

logger = logging.getLogger(__name__)

HYPO_INSTRUCTION = (
    "Current glucose is at or below the hypoglycemia threshold. Take 15 g "
    "fast-acting carbohydrate, recheck glucose after 15 minutes, and then "
    "provide a balanced meal or snack."
)


def _evaluate_candidate(
    patient: PatientProfile,
    meal: Meal,
    glucose: GlucoseContext,
    daily_calories: float,
    config: SafetyLimitConfig,
) -> CandidateVerdict:
    cv = CandidateVerdict(meal_id=meal.meal_id)

    # Use validated requested meal type, not the value echoed by the LLM.
    meal_type = patient.requested_meal_type
    meal_pct = get_meal_pct(meal_type)
    limits = calculate_limits(patient, meal_type, daily_calories, config.limit_sheet)

    for violation in glucose_aware.evaluate(
        patient,
        meal,
        glucose,
        config.glucose_aware,
        daily_calories=daily_calories,
        meal_pct=meal_pct,
    ):
        cv.reject(violation)

    cv.pregnancy_carb_advisory = glucose_aware.pregnancy_daily_carb_advisory(
        patient,
        config.glucose_aware,
        meal_carbs_g=meal.nutrition.total_carbs,
    )

    gate1 = specific_conditions.evaluate(
        patient,
        meal,
        meal_pct,
        config.specific_condition,
        config.sodium_advisory,
    )
    for violation in gate1.violations:
        cv.reject(violation)
    cv.sodium_advisory = gate1.sodium_advisory

    cv.fiber_advisory = get_fiber_advisory(meal, limits)
    for violation in check_meal_against_limits(meal, limits):
        cv.reject(violation)

    return cv


def run_safety_and_limits(
    patient: PatientProfile,
    meals: list[Meal],
    glucose: GlucoseContext,
    daily_calories: float,
    config: SafetyLimitConfig,
) -> SafetyLimitResult:
    if (
        config.policy.hypo_short_circuits
        and glucose.current <= config.glucose_aware.hypo_threshold
    ):
        logger.info(
            "Hypo short-circuit: current glucose %.1f <= threshold %.1f",
            glucose.current,
            config.glucose_aware.hypo_threshold,
        )
        return SafetyLimitResult(
            verdicts=[],
            survivors=[],
            hypo=True,
            instruction=HYPO_INSTRUCTION,
        )

    verdicts = [
        _evaluate_candidate(patient, meal, glucose, daily_calories, config)
        for meal in meals
    ]

    if config.policy.log_only_mode:
        survivors = list(meals)
    else:
        survivors = [
            meal
            for meal, candidate_verdict in zip(meals, verdicts)
            if candidate_verdict.verdict == Verdict.PASS
        ]

    return SafetyLimitResult(
        verdicts=verdicts,
        survivors=survivors,
        hypo=False,
    )
