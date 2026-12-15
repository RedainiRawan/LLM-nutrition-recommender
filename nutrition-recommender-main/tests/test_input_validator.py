"""Tests for src/input/input_validator.py."""

import pytest
from src.input.patient_profile import PatientProfile
from src.input import input_validator


_BASE = dict(
    patient_id="T001",
    age=45,
    gender="female",
    weight=70.0,
    height=165.0,
    diabetes_duration=3,
    smoking_years=0,
    conditions=[],
    cgm_readings=[110.0] * 20,
    requested_meal_type="lunch",
    physical_activity_level="moderately_active",
)


def test_valid_patient_passes():
    patient = PatientProfile(**_BASE)
    result = input_validator.validate(patient)
    assert result.patient_id == "T001"


def test_invalid_condition_raises():
    patient = PatientProfile(**{**_BASE, "conditions": ["unknown_condition"]})
    with pytest.raises(ValueError, match="Unknown conditions"):
        input_validator.validate(patient)


def test_wrong_cgm_length_raises():
    patient = PatientProfile(**{**_BASE, "cgm_readings": [120.0] * 10})
    with pytest.raises(ValueError, match="20 CGM"):
        input_validator.validate(patient)


def test_bmi_computed_from_weight_and_height():
    patient = PatientProfile(**_BASE)
    expected_bmi = patient.weight / (patient.height / 100) ** 2
    assert patient.bmi == pytest.approx(expected_bmi)


def test_current_glucose_taken_from_last_cgm_reading():
    patient = PatientProfile(**{**_BASE, "cgm_readings": [100.0] * 19 + [142.5]})
    assert patient.current_glucose == 142.5
    assert patient.current_glucose == patient.cgm_readings[-1]


def test_valid_conditions_pass():
    patient = PatientProfile(**{**_BASE, "conditions": ["hypertension", "obesity"]})
    result = input_validator.validate(patient)
    assert result.conditions == ["hypertension", "obesity"]
