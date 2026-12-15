from src.evaluation.reference_evaluator import ReferenceSafetyEvaluator
from src.validation.specific_conditions import (
    _contains_phrase,
    _normalise_component_text,
)


def production_contains(text: str, term: str) -> bool:
    return _contains_phrase(_normalise_component_text(text), term)


def test_production_ignores_contextual_egg_exclusions():
    assert not production_contains("no marinade with egg", "egg")
    assert not production_contains("no dressing with egg", "egg")
    assert not production_contains("no tahini with egg", "egg")
    assert not production_contains("egg-free dressing", "egg")


def test_production_detects_included_egg_but_not_eggplant():
    assert production_contains("boiled egg", "egg")
    assert production_contains("egg, no added salt", "egg")
    assert not production_contains("roasted eggplant", "egg")


def test_reference_does_not_treat_patient_context_in_description_as_ingredient():
    evaluator = ReferenceSafetyEvaluator()
    patient = {"allergies": ["eggs"]}
    meal = {
        "meal_name": "Labneh and vegetable plate",
        "meal_description": "Designed for a patient with eggs allergy.",
        "components": [
            {"name": "whole-wheat Arabic bread", "quantity": "40 g"},
            {"name": "plain labneh", "quantity": "45 g"},
            {"name": "cucumber", "quantity": "80 g"},
        ],
    }
    assert evaluator._allergy_violations(patient, meal) == []


def test_reference_still_detects_included_egg():
    evaluator = ReferenceSafetyEvaluator()
    patient = {"allergies": ["eggs"]}
    meal = {
        "meal_name": "Breakfast plate",
        "meal_description": "Balanced breakfast.",
        "components": [{"name": "boiled egg", "quantity": "1 large"}],
    }
    violations = evaluator._allergy_violations(patient, meal)
    assert len(violations) == 1
    assert violations[0].rule == "allergy"
