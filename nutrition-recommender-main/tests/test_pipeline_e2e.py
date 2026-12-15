"""Network-free integration tests for the implemented Iteration-1 pipeline."""

from unittest.mock import patch

import pytest

from src.generation.meal_generator import MealGenerationResult
from src.generation.meal_schema import Meal
from src.glucose.glucose_predictor import GlucosePrediction
from src.input.patient_profile import PatientProfile
from src.pipeline import recommend_meal_iter1


def _patient(**overrides) -> PatientProfile:
    values = {
        "patient_id": "PIPELINE-TEST",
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


def _meal(meal_id: str) -> Meal:
    return Meal(
        meal_id=meal_id,
        meal_name=f"Meal {meal_id}",
        meal_description="A deterministic pipeline test meal.",
        meal_type="breakfast",
        components=[
            {
                "name": "Whole-grain bowl",
                "quantity": "1 serving",
                "grams": 250.0,
                "calories": 300.0,
                "carbs": 35.0,
                "protein": 12.0,
                "fat": 10.0,
                "fiber": 10.0,
                "sodium": 180.0,
                "gi_value": 45.0,
            }
        ],
        nutrition={
            "total_calories": 300.0,
            "total_carbs": 35.0,
            "total_protein": 12.0,
            "total_fat": 10.0,
            "total_fiber": 10.0,
            "total_sodium": 180.0,
            "total_saturated_fat": 2.0,
            "total_added_sugar": 0.0,
        },
        explanation="Deterministic pipeline test meal.",
    )


def _generation() -> MealGenerationResult:
    return MealGenerationResult(
        meals=[_meal("A"), _meal("B"), _meal("C")],
        raw_output='{"meals": []}',
        tokens={"prompt": 100, "completion": 200, "total": 300},
        latency_ms=25.0,
        model="test-model",
    )


def _prediction() -> GlucosePrediction:
    return GlucosePrediction(
        glucose_30min=120.0,
        glucose_60min=125.0,
        glucose_90min=130.0,
        trend="stable",
    )


def test_recommend_meal_returns_valid_response():
    patient = _patient()

    with (
        patch("src.pipeline.glucose_predictor.predict", return_value=_prediction()),
        patch("src.pipeline.prompt_builder.build_prompt", return_value="test prompt"),
        patch("src.pipeline.generate_meals", return_value=_generation()),
        patch("src.pipeline.logging_utils.log_run") as log_run,
    ):
        result = recommend_meal_iter1(patient)

    assert result["iteration"] == "1_llm_only"
    assert result["patient_id"] == patient.patient_id
    assert result["requested_meal_type"] == "breakfast"
    assert [meal["meal_id"] for meal in result["candidates"]] == ["A", "B", "C"]
    assert result["glucose_context"]["current"] == 115.0
    assert result["glucose_context"]["predicted_90"] == 130.0
    assert result["metadata"]["tokens_total"] == 300
    assert result["generation"]["prompt"] == "test prompt"
    assert result["generation"]["raw_llm_output"] == '{"meals": []}'
    assert result["generation"]["tokens"] == {"prompt": 100, "completion": 200, "total": 300}
    log_run.assert_called_once()


def test_pipeline_handles_all_supported_conditions():
    patient = _patient(
        conditions=[
            "obesity",
            "chronic_kidney_disease",
            "hypertension",
            "cardiovascular_disease",
            "pregnancy",
        ],
        allergies=["eggs"],
    )

    with (
        patch("src.pipeline.glucose_predictor.predict", return_value=_prediction()),
        patch("src.pipeline.prompt_builder.build_prompt", return_value="test prompt") as build_prompt,
        patch("src.pipeline.generate_meals", return_value=_generation()),
        patch("src.pipeline.logging_utils.log_run"),
    ):
        result = recommend_meal_iter1(patient)

    validated_patient = build_prompt.call_args.args[0]
    guidelines = build_prompt.call_args.kwargs["guidelines"]

    assert validated_patient.conditions == patient.conditions
    assert validated_patient.allergies == ["eggs"]
    assert guidelines == []
    assert len(result["candidates"]) == 3


@pytest.mark.parametrize("apply_safety", [False, True])
def test_rag_path_shares_generation_response_and_keeps_retrieval_metadata(apply_safety):
    import src.rag.recommend as rag

    with (
        patch.object(rag.glucose_predictor, "predict", return_value=_prediction()),
        patch.object(rag, "retrieve", return_value=[]),
        patch.object(rag, "build_prompt", return_value="retrieval prompt"),
        patch.object(rag, "generate_meals", return_value=_generation()),
        patch.object(rag, "_log_run") as log_run,
    ):
        result = rag.recommend_meal_iter2(
            _patient(), collection=object(), embedder=object(), reranker=object(),
            apply_safety=apply_safety,
        )
    assert result["generation"]["prompt"] == "retrieval prompt"
    assert len(result["candidates"]) == 3
    assert result["retrieval"]["chunks"] == []
    assert result["metadata"]["tokens_total"] == 300
    if apply_safety:
        assert result["status"] == "safe_candidates"
        assert result["safety"]["attempt_history"][0]["candidates"] == result["candidates"]
    else:
        assert "safety" not in result
    log_run.assert_called_once()
