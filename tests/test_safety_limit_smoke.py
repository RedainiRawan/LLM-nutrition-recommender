"""Deterministic smoke test for Layer 1 (safety + limit sheet), v2. No LLM/network."""

import pytest

from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal, MealComponent, NutritionProfile
from src.validation.verdicts import Verdict, GlucoseContext
from src.validation.safety_config import load_safety_config
from src.validation.gate_runner import run_safety_and_limits

CONFIG = load_safety_config()

PATIENT = PatientProfile(
    patient_id="SMOKE-1",
    age=45,
    gender="female",
    weight=69.0,
    height=170.0,
    diabetes_duration=5,
    smoking_years=0,
    conditions=["chronic_kidney_disease", "hypertension"],
    allergies=[],
    cgm_readings=[150.0] * 20,
    requested_meal_type="lunch",
    physical_activity_level="moderately_active",
)

DAILY_CALORIES = 2000.0


def _meal(meal_id: str, carbs: float, protein: float, fiber: float, satfat: float, sodium: float) -> Meal:
    fat = 12.0
    sugar = 0.0
    calories = carbs * 4 + protein * 4 + fat * 9
    return Meal(
        meal_id=meal_id,
        meal_name=f"Candidate {meal_id}",
        meal_description="Smoke-test candidate meal.",
        meal_type="lunch",
        components=[
            MealComponent(
                name="Grilled chicken and vegetables",
                quantity="300g",
                grams=300.0,
                calories=calories,
                carbs=carbs,
                protein=protein,
                fat=fat,
                fiber=fiber,
                sodium=sodium,
                gi_value=40.0,
            )
        ],
        nutrition=NutritionProfile(
            total_calories=calories,
            total_carbs=carbs,
            total_protein=protein,
            total_fat=fat,
            total_fiber=fiber,
            total_sodium=sodium,
            total_saturated_fat=satfat,
            total_added_sugar=sugar,
        ),
        explanation="Smoke-test candidate.",
    )


MEAL_A = _meal("A", carbs=40, protein=10, fiber=6, satfat=4.0, sodium=600)
MEAL_B = _meal("B", carbs=40, protein=10, fiber=5, satfat=4.0, sodium=700)
MEAL_C = _meal("C", carbs=50, protein=14, fiber=4, satfat=6.0, sodium=1300)

GLUCOSE_ELEVATED = GlucoseContext(
    current=150.0, predicted_30=175.0, predicted_60=168.0, predicted_90=160.0, trend="rising"
)


def test_smoke_three_candidates_expected_verdicts():
    result = run_safety_and_limits(
        PATIENT, [MEAL_A, MEAL_B, MEAL_C], GLUCOSE_ELEVATED, DAILY_CALORIES, CONFIG
    )

    assert result.hypo is False
    verdicts = [cv.verdict for cv in result.verdicts]
    assert verdicts == [Verdict.PASS, Verdict.PASS, Verdict.REJECT]

    survivor_ids = [m.meal_id for m in result.survivors]
    assert survivor_ids == ["A", "B"]

    cv_b = result.verdicts[1]
    assert cv_b.violations == []
    assert cv_b.fiber_advisory is not None

    cv_c = result.verdicts[2]
    rules_c = {v.rule for v in cv_c.violations}
    assert rules_c == {"carb_ceiling", "ckd_protein", "satfat"}
    assert cv_c.fiber_advisory is not None
    assert "fiber" not in rules_c
    assert "sodium" not in {v.nutrient for v in cv_c.violations}

    for cv in result.verdicts:
        assert cv.sodium_advisory is not None
        assert cv.sodium_advisory.meal_sodium_mg is not None
        conditions_covered = {r.condition for r in cv.sodium_advisory.recommendations}
        assert conditions_covered == {"hypertension_cvd", "ckd"}


def test_smoke_hypo_short_circuit():
    hypo_glucose = GlucoseContext(
        current=60.0, predicted_30=90.0, predicted_60=100.0, predicted_90=105.0, trend="rising"
    )
    result = run_safety_and_limits(
        PATIENT, [MEAL_A, MEAL_B, MEAL_C], hypo_glucose, DAILY_CALORIES, CONFIG
    )
    assert result.hypo is True
    assert result.survivors == []
