"""Tests for src/generation/prompt_builder.py."""

import pytest
from src.input.patient_profile import PatientProfile
from src.glucose.glucose_predictor import GlucosePrediction
from src.generation import prompt_builder


_PATIENT = PatientProfile(
    patient_id="T001",
    age=45,
    gender="female",
    weight=70.0,
    height=165.0,
    diabetes_duration=3,
    smoking_years=0,
    conditions=["hypertension"],
    cgm_readings=[110.0] * 20,
    requested_meal_type="lunch",
    physical_activity_level="moderately_active",
)

_GLUCOSE = GlucosePrediction(
    glucose_30min=130.0, glucose_60min=125.0, glucose_90min=120.0, trend="stable"
)


def test_prompt_contains_patient_data():
    prompt = prompt_builder.build_prompt(_PATIENT, _GLUCOSE, guidelines=[])
    assert "T001" in prompt
    assert "45" in prompt
    assert "hypertension" in prompt
    assert "lunch" in prompt


def test_prompt_contains_glucose_info():
    prompt = prompt_builder.build_prompt(_PATIENT, _GLUCOSE, guidelines=[])
    assert "120.0" in prompt
    assert "130.0" in prompt


def test_prompt_contains_cultural_constraint():
    prompt = prompt_builder.build_prompt(_PATIENT, _GLUCOSE, guidelines=[])
    assert "Saudi" in prompt


def test_prompt_skips_guidelines_section_when_empty():
    prompt = prompt_builder.build_prompt(_PATIENT, _GLUCOSE, guidelines=[])
    assert "Relevant Clinical Guidelines" not in prompt


def test_prompt_includes_guidelines_when_provided():
    prompt = prompt_builder.build_prompt(_PATIENT, _GLUCOSE, guidelines=["Guideline A", "Guideline B"])
    assert "Guideline A" in prompt
    assert "Guideline B" in prompt
    assert "Relevant Clinical Guidelines" in prompt


def test_hypoglycemia_status_label():
    # current_glucose is computed from the last CGM reading, so vary that instead.
    low_patient = PatientProfile(**{
        **_PATIENT.model_dump(),
        "cgm_readings": [110.0] * 19 + [60.0],
    })
    prompt = prompt_builder.build_prompt(low_patient, _GLUCOSE, guidelines=[])
    assert "hypoglycemia" in prompt


def test_hyperglycemia_status_label():
    high_patient = PatientProfile(**{
        **_PATIENT.model_dump(),
        "cgm_readings": [110.0] * 19 + [250.0],
    })
    prompt = prompt_builder.build_prompt(high_patient, _GLUCOSE, guidelines=[])
    assert "hyperglycemia" in prompt
