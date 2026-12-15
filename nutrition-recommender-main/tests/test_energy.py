"""Tests for Mifflin-St Jeor RMR and total daily energy estimation."""

import pytest
from pydantic import ValidationError

from src.input.energy import (
    estimate_daily_calories,
    estimate_energy,
    estimate_resting_metabolic_rate,
)
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config

CONFIG = load_safety_config()


def _patient(**overrides) -> PatientProfile:
    base = dict(
        patient_id="E1",
        age=55,
        gender="male",
        weight=69.0,
        height=170.0,
        diabetes_duration=5,
        smoking_years=0,
        conditions=[],
        allergies=[],
        cgm_readings=[110.0] * 20,
        requested_meal_type="lunch",
        physical_activity_level="sedentary",
    )
    base.update(overrides)
    return PatientProfile(**base)


def test_male_mifflin_st_jeor_estimates_rmr_not_bmr():
    patient = _patient(gender="male", age=55, weight=69.0, height=170.0)
    assert estimate_resting_metabolic_rate(patient) == pytest.approx(1482.5)


def test_female_mifflin_st_jeor_rmr():
    patient = _patient(gender="female", age=30, weight=60.0, height=160.0)
    assert estimate_resting_metabolic_rate(patient) == pytest.approx(1289.0)


@pytest.mark.parametrize(
    ("activity_level", "expected_factor", "expected_total"),
    [
        ("sedentary", 1.20, 1779.0),
        ("low_active", 1.50, 2223.75),
        ("active", 1.75, 2594.375),
        ("very_active", 2.20, 3261.5),
    ],
)
def test_canonical_activity_midpoints(activity_level, expected_factor, expected_total):
    patient = _patient(physical_activity_level=activity_level)
    estimate = estimate_energy(patient, CONFIG.energy)

    assert estimate.activity_level == activity_level
    assert estimate.activity_factor == pytest.approx(expected_factor)
    assert estimate.total_energy_kcal_day == pytest.approx(expected_total)
    assert estimate_daily_calories(patient, CONFIG.energy) == pytest.approx(
        expected_total
    )


@pytest.mark.parametrize(
    ("legacy_value", "canonical_value"),
    [
        ("lightly_active", "low_active"),
        ("moderately_active", "active"),
        ("extra_active", "very_active"),
        ("Lightly Active", "low_active"),
        ("Moderately-Active", "active"),
    ],
)
def test_legacy_activity_labels_are_normalized(legacy_value, canonical_value):
    patient = _patient(physical_activity_level=legacy_value)
    assert patient.physical_activity_level == canonical_value


def test_legacy_moderately_active_now_uses_active_midpoint():
    patient = _patient(
        gender="female",
        age=30,
        weight=60.0,
        height=160.0,
        physical_activity_level="moderately_active",
    )
    estimate = estimate_energy(patient, CONFIG.energy)
    assert estimate.activity_level == "active"
    assert estimate.activity_factor == pytest.approx(1.75)
    assert estimate.total_energy_kcal_day == pytest.approx(2255.75)


def test_unknown_activity_level_is_rejected_at_input_validation():
    with pytest.raises(ValidationError, match="Unsupported physical activity level"):
        _patient(physical_activity_level="weekend_only")


def test_configured_points_are_inside_their_documented_ranges():
    for level, factor in CONFIG.energy.activity_factors.items():
        band = CONFIG.energy.activity_factor_ranges[level]
        assert band.lower <= factor < band.upper_exclusive


def test_config_records_method_selection_and_references():
    assert CONFIG.energy.method == "mifflin_st_jeor_rmr_times_activity_factor"
    assert CONFIG.energy.activity_factor_selection == "midpoint_of_and_activity_range"
    assert any("Academy of Nutrition and Dietetics" in ref for ref in CONFIG.energy.references)
    assert any("Dietary Reference Intakes for Energy" in ref for ref in CONFIG.energy.references)
    assert set(CONFIG.energy.activity_category_definitions) == {
        "sedentary", "low_active", "active", "very_active"
    }
