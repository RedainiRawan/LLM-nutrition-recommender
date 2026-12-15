"""Tests for src/generation/meal_generator.py."""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.generation.meal_schema import Meal
from src.generation.meal_generator import generate_meals, MealGenerationResult


def _make_meal_dict(meal_id: str, meal_type: str = "lunch") -> dict:
    return {
        "meal_id": meal_id,
        "meal_name": f"Test Meal {meal_id}",
        "meal_description": "A test meal used in unit tests.",
        "meal_type": meal_type,
        "components": [
            {
                "name": "Grilled chicken",
                "quantity": "150g",
                "grams": 150,
                "calories": 200,
                "carbs": 0,
                "protein": 30,
                "fat": 8,
                "fiber": 0,
                "sodium": 400,
                "gi_value": 0,
            }
        ],
        "nutrition": {
            "total_calories": 200,
            "total_carbs": 0,
            "total_protein": 30,
            "total_fat": 8,
            "total_fiber": 0,
            "total_sodium": 400,
            "total_saturated_fat": 2,
            "total_added_sugar": 0,
        },
        "explanation": "Good protein source with minimal carbohydrates.",
    }


def _make_valid_json(meal_type: str = "lunch") -> str:
    return json.dumps({
        "meals": [
            _make_meal_dict("A", meal_type),
            _make_meal_dict("B", meal_type),
            _make_meal_dict("C", meal_type),
        ]
    })


def _make_meal_dict_with_component(component: dict, meal_id: str = "A") -> dict:
    meal = _make_meal_dict(meal_id)
    meal["components"] = [component]
    return meal


def _make_json_with_component(component: dict) -> str:
    return json.dumps({
        "meals": [
            _make_meal_dict_with_component(component, "A"),
            _make_meal_dict("B"),
            _make_meal_dict("C"),
        ]
    })


def _mock_response(content: str, prompt_tokens: int = 100, completion_tokens: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = prompt_tokens
    resp.usage.completion_tokens = completion_tokens
    resp.usage.total_tokens = prompt_tokens + completion_tokens
    return resp


def test_generates_three_meals():
    with patch("src.generation.meal_generator.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        client.chat.completions.create.return_value = _mock_response(_make_valid_json())

        result = generate_meals("test prompt")

    assert isinstance(result, MealGenerationResult)
    assert len(result.meals) == 3
    assert all(isinstance(m, Meal) for m in result.meals)
    assert {m.meal_id for m in result.meals} == {"A", "B", "C"}
    assert result.tokens["total"] == 300


def test_retry_on_malformed_json():
    """First call returns wrong meal count; second call returns valid JSON."""
    bad = _mock_response('{"meals": []}', prompt_tokens=50, completion_tokens=10)
    good = _mock_response(_make_valid_json(), prompt_tokens=100, completion_tokens=200)

    with patch("src.generation.meal_generator.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        client.chat.completions.create.side_effect = [bad, good]

        result = generate_meals("test prompt")

    assert len(result.meals) == 3
    assert client.chat.completions.create.call_count == 2
    assert result.tokens == {"prompt": 150, "completion": 210, "total": 360}
    assert len(result.responses) == 2
    assert result.responses[0]["error"]
    assert result.responses[1]["error"] is None


def test_raises_after_all_retries_exhausted():
    bad = _mock_response('{"meals": []}', prompt_tokens=50, completion_tokens=10)

    with patch("src.generation.meal_generator.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        # Always return invalid response
        client.chat.completions.create.return_value = bad

        with pytest.raises(RuntimeError, match="Failed to generate valid meals") as captured:
            generate_meals("test prompt")
    record = captured.value.generation_record
    assert record["tokens"]["total"] == 60 * client.chat.completions.create.call_count
    assert len(record["responses"]) == client.chat.completions.create.call_count


def test_tiny_component_rounding_noise_is_tolerated():
    """Real production case: a 1g garnish (ground cinnamon) whose reported macros
    sum to 1.5g — a huge relative overshoot but nutritionally meaningless rounding
    noise at this scale. Must not trigger a retry."""
    component = {
        "name": "Ground cinnamon", "quantity": "1g", "grams": 1.0, "calories": 3,
        "carbs": 0.7, "protein": 0.1, "fat": 0.05, "fiber": 0.65, "sodium": 0,
        "gi_value": 0,
    }
    payload = _make_json_with_component(component)

    with patch("src.generation.meal_generator.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        client.chat.completions.create.return_value = _mock_response(payload)

        result = generate_meals("test prompt")

    assert client.chat.completions.create.call_count == 1
    assert len(result.meals) == 3


def test_grossly_implausible_mass_still_rejected():
    """A component with macros far exceeding its serving size (not just rounding
    noise) must still trigger the retry/failure path."""
    component = {
        "name": "Suspicious ingredient", "quantity": "50g", "grams": 50.0, "calories": 800,
        "carbs": 100.0, "protein": 50.0, "fat": 50.0, "fiber": 20.0, "sodium": 100,
        "gi_value": 50,
    }
    payload = _make_json_with_component(component)

    with patch("src.generation.meal_generator.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        client.chat.completions.create.return_value = _mock_response(payload)

        with pytest.raises(RuntimeError, match="Failed to generate valid meals"):
            generate_meals("test prompt")
