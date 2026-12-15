"""Regression test for the exact hypoglycemia boundary in Iteration 2."""

from types import SimpleNamespace

from src.input.patient_profile import PatientProfile
import src.rag.recommend as recommend_module


def test_iter2_safe_short_circuits_at_exact_hypoglycemia_boundary(monkeypatch):
    patient = PatientProfile(
        patient_id="H-BORDER-70",
        age=31,
        gender="female",
        weight=64.0,
        height=165.0,
        diabetes_duration=3,
        smoking_years=0,
        conditions=["pregnancy"],
        allergies=[],
        cgm_readings=[82.0] * 19 + [70.0],
        requested_meal_type="snack",
        physical_activity_level="sedentary",
    )

    prediction = SimpleNamespace(
        glucose_30min=72.0,
        glucose_60min=74.0,
        glucose_90min=76.0,
        trend="rising",
    )

    monkeypatch.setattr(
        recommend_module.input_validator,
        "validate",
        lambda value: value,
    )
    monkeypatch.setattr(
        recommend_module.glucose_predictor,
        "predict",
        lambda value: prediction,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Retrieval or normal meal generation must not run at 70 mg/dL."
        )

    monkeypatch.setattr(recommend_module, "build_query", forbidden)
    monkeypatch.setattr(recommend_module, "retrieve", forbidden)
    monkeypatch.setattr(recommend_module, "generate_meals", forbidden)

    result = recommend_module.recommend_meal_iter2_safe(
        patient,
        collection=object(),
        embedder=object(),
        reranker=object(),
        max_regenerations=2,
    )

    assert result["status"] == "hypo_correction"
    assert result["retrieval"] is None
    assert result["candidates"] == []
    assert result["metadata"]["generation_attempts"] == 0
    assert result["metadata"]["tokens_total"] == 0
    assert result["safety"]["hypo"] is True
    assert "15" in result["safety"]["instruction"]
