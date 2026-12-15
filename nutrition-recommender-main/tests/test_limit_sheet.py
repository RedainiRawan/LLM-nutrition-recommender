"""Deterministic tests for src/validation/limit_sheet.py."""

import pytest

from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile
from src.validation.limit_sheet import (
    calculate_limits,
    check_meal_against_limits,
    get_meal_pct,
)
from src.validation.safety_config import load_safety_config


CONFIG = load_safety_config()


def _patient(**overrides) -> PatientProfile:
    values = {
        "patient_id": "LIMIT-TEST",
        "age": 45,
        "gender": "female",
        "weight": 72.0,
        "height": 164.0,
        "diabetes_duration": 3,
        "smoking_years": 0,
        "conditions": [],
        "allergies": [],
        "cgm_readings": [115.0] * 20,
        "requested_meal_type": "breakfast",
        "physical_activity_level": "lightly_active",
    }
    values.update(overrides)
    return PatientProfile(**values)


def _meal(*, fiber: float, saturated_fat: float) -> Meal:
    carbs = 90.0
    protein = 35.0
    fat = 40.0
    calories = carbs * 4 + protein * 4 + fat * 9

    return Meal(
        meal_id="A",
        meal_name="Limit Sheet Test Meal",
        meal_description="A deterministic meal used only for unit tests.",
        meal_type="breakfast",
        components=[
            {
                "name": "Whole-grain test plate",
                "quantity": "1 serving",
                "grams": 300.0,
                "calories": calories,
                "carbs": carbs,
                "protein": protein,
                "fat": fat,
                "fiber": fiber,
                "sodium": 1500.0,
                "gi_value": 40.0,
            }
        ],
        nutrition={
            "total_calories": calories,
            "total_carbs": carbs,
            "total_protein": protein,
            "total_fat": fat,
            "total_fiber": fiber,
            "total_sodium": 1500.0,
            "total_saturated_fat": saturated_fat,
            "total_added_sugar": 20.0,
        },
        explanation="Deterministic unit-test meal.",
    )


def test_limits_respect_meal_distribution():
    patient = _patient()
    daily_calories = 2000.0

    breakfast = calculate_limits(
        patient, "breakfast", daily_calories, CONFIG.limit_sheet
    )
    dinner = calculate_limits(
        patient, "dinner", daily_calories, CONFIG.limit_sheet
    )

    breakfast_pct = get_meal_pct("breakfast")
    dinner_pct = get_meal_pct("dinner")

    assert breakfast.max_calories == pytest.approx(daily_calories * breakfast_pct)
    assert dinner.max_calories == pytest.approx(daily_calories * dinner_pct)
    assert breakfast.max_carbs / dinner.max_carbs == pytest.approx(
        breakfast_pct / dinner_pct
    )
    assert breakfast.min_fiber == pytest.approx(
        CONFIG.limit_sheet.fiber_per_1000kcal
        * (daily_calories / 1000)
        * breakfast_pct
    )


def test_ckd_is_handled_outside_the_general_limit_sheet():
    base = _patient()
    ckd = _patient(conditions=["chronic_kidney_disease"])
    daily_calories = 2000.0

    base_limits = calculate_limits(
        base, "breakfast", daily_calories, CONFIG.limit_sheet
    )
    ckd_limits = calculate_limits(
        ckd, "breakfast", daily_calories, CONFIG.limit_sheet
    )

    assert ckd_limits.model_dump() == base_limits.model_dump()
    assert not hasattr(ckd_limits, "max_sodium")


def test_obesity_effect_enters_through_daily_energy_not_limit_sheet():
    normal = _patient(weight=65.0, conditions=[])
    obesity = _patient(weight=95.0, conditions=["obesity"])
    fixed_daily_calories = 1800.0

    normal_limits = calculate_limits(
        normal, "breakfast", fixed_daily_calories, CONFIG.limit_sheet
    )
    obesity_limits = calculate_limits(
        obesity, "breakfast", fixed_daily_calories, CONFIG.limit_sheet
    )

    assert obesity_limits.model_dump() == normal_limits.model_dump()


def test_check_meal_detects_only_active_rejecting_limit_sheet_violations():
    limits = calculate_limits(
        _patient(), "breakfast", 2000.0, CONFIG.limit_sheet
    )
    meal = _meal(
        fiber=max(0.0, limits.min_fiber - 0.1),
        saturated_fat=limits.max_saturated_fat + 0.1,
    )

    violations = check_meal_against_limits(meal, limits)

    assert {violation.rule for violation in violations} == {"satfat"}
    assert all(violation.rule != "fiber" for violation in violations)
    assert {violation.gate for violation in violations} == {"limit_sheet"}
