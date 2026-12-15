"""Orchestrates the 3-layer validation: safety+limits (Layer 1) → simulator (Layer 2) → scoring (Layer 3)."""

import logging
from src.input.patient_profile import PatientProfile
from src.input.energy import estimate_daily_calories
from src.generation.meal_schema import Meal
from src.validation.verdicts import GlucoseContext, SafetyLimitResult
from src.validation.safety_config import SafetyLimitConfig
from src.validation.gate_runner import run_safety_and_limits
from src.validation.limit_sheet import calculate_limits
from src.validation.simulator import simulate_glucose_impact
from src.validation.scoring import MealScore, score_meals, select_best_meal

logger = logging.getLogger(__name__)


def run_validation(
    patient: PatientProfile,
    meals: list[Meal],
    glucose: GlucoseContext,
    config: SafetyLimitConfig,
) -> SafetyLimitResult | MealScore:
    """Estimate daily calories, then run Layer 1 (safety + limits) and, unless
    it short-circuits on hypoglycemia, hand its survivors to Layer 2
    (simulator) and Layer 3 (scoring). Layer 1 is fully implemented; Layers
    2/3 remain stubs.
    """
    daily_calories = estimate_daily_calories(patient, config.energy)
    layer1 = run_safety_and_limits(patient, meals, glucose, daily_calories, config)
    if layer1.hypo:
        return layer1

    sim_results = [simulate_glucose_impact(patient, meal) for meal in layer1.survivors]
    limits = calculate_limits(patient, patient.requested_meal_type, daily_calories, config.limit_sheet)
    scored = score_meals(layer1.survivors, sim_results, limits)
    return select_best_meal(scored)
