"""Deterministic tests for automatic conditional regeneration.

No network, model, or RAG calls are made. A fake generator returns predefined
MealGenerationResult batches so the retry control flow can be tested exactly.
"""

from __future__ import annotations

import pytest

from src.generation.meal_generator import MealGenerationResult
from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config
from src.validation.safety_retry import (
    generate_meals_with_safety,
    safety_result_to_dict,
)
from src.validation.verdicts import GlucoseContext


CONFIG = load_safety_config()


def make_patient(**overrides) -> PatientProfile:
    values = {
        "patient_id": "RETRY",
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


def make_meal(
    meal_id: str,
    *,
    name_suffix: str = "",
    meal_type: str = "breakfast",
    carbs: float = 30.0,
    protein: float = 10.0,
    fiber: float = 12.0,
    saturated_fat: float = 2.0,
) -> Meal:
    fat = 8.0
    calories = carbs * 4 + protein * 4 + fat * 9
    return Meal(
        meal_id=meal_id,
        meal_name=f"Meal {meal_id}{name_suffix}",
        meal_description="Deterministic retry test meal.",
        meal_type=meal_type,
        components=[
            {
                "name": f"Whole-grain component {name_suffix}",
                "quantity": "1 serving",
                "grams": 250.0,
                "calories": calories,
                "carbs": carbs,
                "protein": protein,
                "fat": fat,
                "fiber": fiber,
                "sodium": 100,
                "gi_value": 40.0,
            }
        ],
        nutrition={
            "total_calories": calories,
            "total_carbs": carbs,
            "total_protein": protein,
            "total_fat": fat,
            "total_fiber": fiber,
            "total_sodium": 100,
            "total_saturated_fat": saturated_fat,
            "total_added_sugar": 0,
        },
        explanation="Used only for deterministic tests.",
    )


def batch(meals: list[Meal], label: str, latency: float = 10.0) -> MealGenerationResult:
    return MealGenerationResult(
        meals=meals,
        raw_output=f"raw-{label}",
        tokens={"prompt": 10, "completion": 20, "total": 30},
        latency_ms=latency,
        model="test-model",
    )


def g(current: float = 115.0) -> GlucoseContext:
    return GlucoseContext(
        current=current,
        predicted_30=116,
        predicted_60=117,
        predicted_90=118,
        trend="stable",
    )


def all_rejected(label: str = "rejected") -> MealGenerationResult:
    """Return three standard-state meals that exceed the 60 g carb ceiling."""
    return batch(
        [
            make_meal("A", name_suffix=label, carbs=61, fiber=12),
            make_meal("B", name_suffix=label, carbs=61, fiber=12),
            make_meal("C", name_suffix=label, carbs=61, fiber=12),
        ],
        label,
    )


def one_safe(label: str = "safe") -> MealGenerationResult:
    """Return one passing meal and two meals rejected for excess carbohydrate."""
    return batch(
        [
            make_meal("A", name_suffix=label, carbs=30, fiber=12),
            make_meal("B", name_suffix=label, carbs=61, fiber=12),
            make_meal("C", name_suffix=label, carbs=61, fiber=12),
        ],
        label,
    )


def queue_generator(batches: list[MealGenerationResult]):
    calls: list[str] = []

    def generator(prompt: str) -> MealGenerationResult:
        calls.append(prompt)
        return batches[len(calls) - 1]

    return generator, calls


def test_hypoglycemia_does_not_call_generator():
    generator, calls = queue_generator([one_safe()])

    result = generate_meals_with_safety(
        patient=make_patient(cgm_readings=[65.0] * 20),
        glucose=g(current=65),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
    )

    assert result.status == "hypo_correction"
    assert calls == []
    assert result.attempts == []


def test_initial_batch_stops_immediately_when_at_least_one_meal_passes():
    generator, calls = queue_generator([one_safe("initial")])

    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
        max_regenerations=2,
    )

    assert result.status == "safe_candidates"
    assert len(calls) == 1
    assert len(result.attempts) == 1
    assert [meal.meal_id for meal in result.selected_meals] == ["A"]


def test_all_three_rejected_triggers_one_automatic_regeneration():
    generator, calls = queue_generator([
        all_rejected("original"),
        one_safe("regenerated"),
    ])

    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
        max_regenerations=2,
    )

    assert result.status == "safe_candidates"
    assert len(calls) == 2
    assert len(result.attempts) == 2
    assert "Mandatory Regeneration After Safety Rejection" in calls[1]
    assert "Keep total meal carbohydrates at or below 60 g." in calls[1]
    assert [meal.meal_id for meal in result.selected_meals] == ["A"]


def test_retry_exhaustion_returns_no_safe_candidate_after_three_total_attempts():
    generator, calls = queue_generator([
        all_rejected("first"),
        all_rejected("second"),
        all_rejected("third"),
    ])

    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
        max_regenerations=2,
    )

    assert result.status == "no_safe_candidate"
    assert len(calls) == 3
    assert len(result.attempts) == 3
    assert result.selected_meals == []


@pytest.mark.parametrize(
    ("conditions", "expected"),
    [([], "25 g"), (["pregnancy"], "30 g")],
)
def test_initial_snack_prompt_contains_mandatory_ceiling(conditions, expected):
    patient = make_patient(
        conditions=conditions,
        requested_meal_type="snack",
    )
    safe_snack = batch(
        [
            make_meal("A", meal_type="snack", carbs=10, fiber=5),
            make_meal("B", meal_type="snack", carbs=10, fiber=5),
            make_meal("C", meal_type="snack", carbs=10, fiber=5),
        ],
        "snack",
    )
    generator, calls = queue_generator([safe_snack])

    result = generate_meals_with_safety(
        patient=patient,
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
    )

    assert result.status == "safe_candidates"
    assert expected in calls[0]
    assert "Deterministic Safety Constraints" in calls[0]


def test_safe_runtime_disables_log_only_mode_so_rejected_meals_are_not_returned():
    config = CONFIG.model_copy(deep=True)
    config.policy.log_only_mode = True
    generator, _ = queue_generator([all_rejected()])

    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=config,
        max_regenerations=0,
    )

    assert result.status == "no_safe_candidate"
    assert result.selected_meals == []


def test_serialized_history_preserves_original_and_regenerated_batches():
    generator, _ = queue_generator([
        all_rejected("original"),
        one_safe("regenerated"),
    ])
    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
        max_regenerations=2,
    )

    payload = safety_result_to_dict(result)

    assert payload["generation_attempts"] == 2
    assert payload["selected_meal_ids"] == ["A"]
    assert len(payload["attempt_history"]) == 2
    assert payload["attempt_history"][0]["attempt_type"] == "original"
    assert payload["attempt_history"][1]["attempt_type"] == "safety_regeneration"
    assert payload["attempt_history"][0]["raw_llm_output"] == "raw-original"
    assert payload["attempt_history"][1]["raw_llm_output"] == "raw-regenerated"
    assert len(payload["attempt_history"][0]["candidates"]) == 3
    assert len(payload["attempt_history"][0]["verdicts"]) == 3
    assert payload["attempt_history"][0]["survivor_ids"] == []
    assert payload["attempt_history"][1]["survivor_ids"] == ["A"]


def test_total_latency_and_tokens_accumulate_across_attempts():
    generator, _ = queue_generator([
        batch(all_rejected("one").meals, "one", latency=11.5),
        batch(one_safe("two").meals, "two", latency=20.5),
    ])
    result = generate_meals_with_safety(
        patient=make_patient(),
        glucose=g(),
        base_prompt="base",
        generator=generator,
        config=CONFIG,
    )

    assert result.total_latency_ms == pytest.approx(32.0)
    assert result.total_tokens == {"prompt": 20, "completion": 40, "total": 60}


def test_negative_max_regenerations_is_rejected():
    generator, _ = queue_generator([one_safe()])
    with pytest.raises(ValueError, match="max_regenerations"):
        generate_meals_with_safety(
            patient=make_patient(),
            glucose=g(),
            base_prompt="base",
            generator=generator,
            config=CONFIG,
            max_regenerations=-1,
        )
