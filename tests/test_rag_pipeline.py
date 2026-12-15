"""Contract tests for the legacy src/rag/rag_pipeline.py entry point.

The active Iteration-2 implementation is src.rag.recommend/retrieve. This legacy
wrapper is still an explicit stub, so the tests verify that contract rather than
pretending retrieval is implemented here.
"""

import inspect

import pytest

from src.glucose.glucose_predictor import GlucosePrediction
from src.input.patient_profile import PatientProfile
from src.rag.rag_pipeline import retrieve_guidelines


def _patient() -> PatientProfile:
    return PatientProfile(
        patient_id="RAG-STUB",
        age=45,
        gender="female",
        weight=72.0,
        height=164.0,
        diabetes_duration=3,
        smoking_years=0,
        conditions=[],
        allergies=[],
        cgm_readings=[115.0] * 20,
        requested_meal_type="breakfast",
        physical_activity_level="lightly_active",
    )


def _prediction() -> GlucosePrediction:
    return GlucosePrediction(
        glucose_30min=120.0,
        glucose_60min=125.0,
        glucose_90min=130.0,
        trend="stable",
    )


def test_retrieve_guidelines_is_an_explicit_legacy_stub():
    with pytest.raises(NotImplementedError):
        retrieve_guidelines(_patient(), _prediction())


def test_retrieve_guidelines_top_n_contract_is_preserved():
    signature = inspect.signature(retrieve_guidelines)

    assert "top_n" in signature.parameters
    assert signature.parameters["top_n"].default == 7
