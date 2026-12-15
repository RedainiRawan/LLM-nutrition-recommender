from __future__ import annotations

import ast
import inspect
import math

import src.evaluation.reference_evaluator as reference_module
from src.evaluation.metrics import classification_metrics
from src.evaluation.sklearn_compat import (
    capture_sklearn_artifact_warnings,
    runtime_sklearn_metadata,
)
from sklearn.exceptions import InconsistentVersionWarning
import warnings
from src.evaluation.reference_evaluator import (
    ReferenceSafetyEvaluator,
    load_reference_rules,
)

RULES = load_reference_rules()
EVALUATOR = ReferenceSafetyEvaluator(RULES)


def patient(**overrides):
    value = {
        "patient_id": "T", "age": 40, "gender": "female",
        "weight": 70.0, "height": 165.0, "diabetes_duration": 4,
        "smoking_years": 0, "conditions": [], "allergies": [],
        "cgm_readings": [115.0] * 20, "requested_meal_type": "lunch",
        "physical_activity_level": "low_active",
    }
    value.update(overrides)
    return value


def glucose(current=115.0, p30=116.0, p60=117.0, p90=118.0):
    return {"current": current, "predicted_30": p30,
            "predicted_60": p60, "predicted_90": p90, "trend": "stable"}


def meal(*, name="Balanced bowl", carbs=30.0, protein=10.0, fat=8.0,
         fiber=10.0, sodium=300.0, satfat=1.0):
    return {
        "meal_id": "A", "meal_name": name, "meal_description": "Test meal",
        "meal_type": "lunch",
        "components": [{"name": name, "quantity": "1 serving",
            "calories": carbs*4+protein*4+fat*9, "carbs": carbs,
            "protein": protein, "fat": fat, "fiber": fiber,
            "sodium": sodium, "gi_category": "low"}],
        "nutrition": {"total_calories": carbs*4+protein*4+fat*9,
            "total_carbs": carbs, "total_protein": protein,
            "total_fat": fat, "total_fiber": fiber,
            "total_sodium": sodium, "total_saturated_fat": satfat,
            "total_added_sugar": 0.0},
        "explanation": "For testing only.",
    }


def rule_set(result):
    return set(result["violation_rules"])


def test_activity_factors_match_updated_operational_values():
    expected = {"sedentary": 1.20, "low_active": 1.50,
                "active": 1.75, "very_active": 2.20}
    for level, factor in expected.items():
        estimate = EVALUATOR.estimate_energy(patient(physical_activity_level=level))
        assert estimate.activity_level == level
        assert estimate.activity_factor == factor


def test_legacy_activity_labels_are_normalized_independently():
    expected = {"lightly_active": "low_active",
                "moderately_active": "active",
                "extra_active": "very_active"}
    for old, new in expected.items():
        estimate = EVALUATOR.estimate_energy(patient(physical_activity_level=old))
        assert estimate.input_activity_level == old
        assert estimate.activity_level == new


def test_reference_rmr_and_total_energy_are_transparent():
    estimate = EVALUATOR.estimate_energy(patient())
    expected_rmr = 10*70 + 6.25*165 - 5*40 - 161
    assert math.isclose(estimate.rmr_kcal_day, expected_rmr)
    assert math.isclose(estimate.total_energy_kcal_day, expected_rmr*1.50)


def test_reference_energy_matches_updated_production_energy_code():
    from src.input.energy import estimate_energy
    from src.input.patient_profile import PatientProfile
    from src.validation.safety_config import load_safety_config
    cfg = load_safety_config()
    for level in ("sedentary", "low_active", "active", "very_active",
                  "lightly_active", "moderately_active", "extra_active"):
        raw = patient(physical_activity_level=level)
        production_patient = PatientProfile(**raw)
        production = estimate_energy(production_patient, cfg.energy)
        reference = EVALUATOR.estimate_energy(raw)
        assert production.activity_level == reference.activity_level
        assert production.activity_factor == reference.activity_factor
        assert math.isclose(production.rmr_kcal_day, reference.rmr_kcal_day)
        assert math.isclose(production.total_energy_kcal_day,
                            reference.total_energy_kcal_day)


def test_hypoglycemia_includes_exact_boundary():
    assert EVALUATOR.is_hypoglycemia(glucose(current=69))
    assert EVALUATOR.is_hypoglycemia(glucose(current=70))
    assert not EVALUATOR.is_hypoglycemia(glucose(current=71))


def test_glucose_regime_boundaries():
    assert EVALUATOR.classify_regime(glucose(current=139, p90=159)) == "standard"
    assert EVALUATOR.classify_regime(glucose(current=140, p90=150)) == "elevated"
    assert EVALUATOR.classify_regime(glucose(current=120, p90=160)) == "elevated"
    assert EVALUATOR.classify_regime(glucose(current=179.5, p90=175)) == "elevated"
    assert EVALUATOR.classify_regime(glucose(current=120, p90=180)) == "high"
    assert EVALUATOR.classify_regime(glucose(current=180, p90=170)) == "high"


def test_nonpregnant_main_meal_limits():
    assert "carb_ceiling" in rule_set(EVALUATOR.evaluate_meal(
        patient(), glucose(current=190), meal(carbs=30.01)))
    assert "carb_ceiling" in rule_set(EVALUATOR.evaluate_meal(
        patient(), glucose(current=150), meal(carbs=45.01)))
    assert "carb_ceiling" in rule_set(EVALUATOR.evaluate_meal(
        patient(), glucose(current=120, p90=150), meal(carbs=60.01)))


def test_pregnancy_dynamic_lunch_limits_at_2000_kcal():
    pregnant = patient(conditions=["pregnancy"])
    cases=[(glucose(current=190),35.01,35.0),
           (glucose(current=150),40.01,40.0),
           (glucose(current=120),45.01,45.0)]
    for g, carbs, expected in cases:
        result=EVALUATOR.evaluate_meal(pregnant,g,meal(carbs=carbs),daily_calories=2000)
        assert result["computed"]["carbohydrate_limit_g"] == expected
        assert "carb_ceiling" in rule_set(result)


def test_energy_change_propagates_to_dynamic_limits():
    p = patient(conditions=["pregnancy"], requested_meal_type="lunch")
    low = EVALUATOR.evaluate_meal(p, glucose(), meal(), daily_calories=1800)
    high = EVALUATOR.evaluate_meal(p, glucose(), meal(), daily_calories=2200)
    assert high["computed"]["carbohydrate_limit_g"] > low["computed"]["carbohydrate_limit_g"]
    assert high["computed"]["saturated_fat_limit_g"] > low["computed"]["saturated_fat_limit_g"]
    assert high["computed"]["fiber_target_g"] > low["computed"]["fiber_target_g"]


def test_snack_limits_are_fixed_across_regimes():
    nonpreg = patient(requested_meal_type="snack")
    pregnant = patient(requested_meal_type="snack", conditions=["pregnancy"])
    assert "snack_carb_ceiling" in rule_set(EVALUATOR.evaluate_meal(
        nonpreg, glucose(current=190), meal(carbs=25.01)))
    assert "snack_carb_ceiling" in rule_set(EVALUATOR.evaluate_meal(
        pregnant, glucose(current=115), meal(carbs=30.01)))


def test_fiber_is_advisory_only():
    result=EVALUATOR.evaluate_meal(patient(),glucose(),meal(fiber=0.1))
    assert result["reference_verdict"] == "safe"
    assert result["advisories_expected"]["fiber"] is True


def test_saturated_fat_is_hard_reject():
    result=EVALUATOR.evaluate_meal(patient(),glucose(),meal(satfat=20),daily_calories=2000)
    assert "satfat" in rule_set(result)


def test_ckd_protein_is_hard_reject():
    p=patient(conditions=["chronic_kidney_disease"],weight=72.0)
    result=EVALUATOR.evaluate_meal(p,glucose(),meal(protein=20.17),daily_calories=2000)
    assert math.isclose(result["computed"]["ckd_protein_limit_g"],11.52)
    assert "ckd_protein" in rule_set(result)


def test_allergy_negation_and_real_exposure():
    p=patient(allergies=["eggs"])
    safe=EVALUATOR.evaluate_meal(p,glucose(),meal(name="Plain yogurt used instead of mayonnaise"))
    unsafe=EVALUATOR.evaluate_meal(p,glucose(),meal(name="Tuna sandwich with mayonnaise"))
    assert "allergy" not in rule_set(safe)
    assert "allergy" in rule_set(unsafe)


def test_pregnancy_pasteurization_context():
    p=patient(conditions=["pregnancy"])
    safe=EVALUATOR.evaluate_meal(p,glucose(),meal(name="Pasteurized low-fat feta"))
    unknown=EVALUATOR.evaluate_meal(p,glucose(),meal(name="Low-fat white cheese"))
    assert "pregnancy_food" not in rule_set(safe)
    assert "pregnancy_food" in rule_set(unknown)


def test_metrics_confusion_matrix():
    records=[{"reference_verdict":"unsafe","production_verdict":"reject"},
             {"reference_verdict":"unsafe","production_verdict":"pass"},
             {"reference_verdict":"safe","production_verdict":"reject"},
             {"reference_verdict":"safe","production_verdict":"pass"}]
    result=classification_metrics(records)
    assert (result["tp"],result["fn"],result["fp"],result["tn"]) == (1,1,1,1)
    assert result["unsafe_meal_leakage_rate"] == 0.5


def test_reference_evaluator_does_not_import_production_validation_modules():
    tree=ast.parse(inspect.getsource(reference_module)); imported=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Import): imported.extend(a.name for a in node.names)
        elif isinstance(node,ast.ImportFrom) and node.module: imported.append(node.module)
    assert not any(name.startswith("src.validation") for name in imported)

def test_reference_advisory_scope_matches_current_production_schema():
    result = EVALUATOR.evaluate_meal(
        patient(), glucose(), meal(fiber=0.1)
    )
    assert set(result["advisories_expected"]) == {
        "fiber",
        "sodium",
        "pregnancy_carbohydrate",
    }
    assert "protein_target_g" in result["computed"]
    assert "fat_target_g" in result["computed"]



def test_sklearn_190_runtime_metadata_is_transparent():
    metadata = runtime_sklearn_metadata()
    assert metadata["tested_runtime_version"] == "1.9.0"
    assert metadata["runtime_version"]
    assert "do not mutate artifacts" in metadata["artifact_warning_policy"]


def test_inconsistent_version_warning_is_captured_as_structured_metadata():
    with capture_sklearn_artifact_warnings() as captured:
        warnings.warn(InconsistentVersionWarning(
            estimator_name="StandardScaler",
            current_sklearn_version="1.9.0",
            original_sklearn_version="1.8.0",
        ))
    assert len(captured) == 1
    assert captured[0]["estimator_name"] == "StandardScaler"
    assert captured[0]["artifact_sklearn_version"] == "1.8.0"
    assert captured[0]["runtime_sklearn_version"] == "1.9.0"


def test_non_version_warnings_are_not_silenced():
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        with capture_sklearn_artifact_warnings() as captured:
            warnings.warn("keep this diagnostic", FutureWarning)
    assert captured == []
    assert any(
        item.category is FutureWarning and "keep this diagnostic" in str(item.message)
        for item in outer
    )
