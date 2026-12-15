"""Automated regression tests for the July 2026 safety-rule update.

Coverage:
- Hypoglycemia short-circuit at current_glucose <= 70.
- High/elevated/standard glucose regime boundaries.
- Non-pregnant main-meal carbohydrate ceilings: 30/45/60 g.
- Pregnant main-meal energy ratios: 35%/40%/45%.
- Snack carbohydrate ceilings: 25 g non-pregnant, 30 g pregnant.
- Pregnancy daily carbohydrate advisory: at least 175 g/day.
- Fiber is advisory-only and never causes rejection.
- The validated requested meal type overrides the meal type echoed by the LLM.

Run from the project root:
    python -m pytest tests/test_updated_safety_rules.py -v
"""

from __future__ import annotations

import pytest

from src.generation.meal_schema import Meal, MealComponent, NutritionProfile
from src.validation.safety_retry import _candidate_verdicts_to_dict
from src.input.patient_profile import PatientProfile
from src.validation.glucose_aware import classify_regime
from src.validation.gate_runner import run_safety_and_limits
from src.validation.limit_sheet import calculate_limits
from src.validation.safety_config import load_safety_config
from src.validation.verdicts import GlucoseContext, Verdict


CFG = load_safety_config()
DAILY_CALORIES = 2000.0


def make_patient(*, pregnant: bool = False, meal_type: str = "lunch") -> PatientProfile:
    return PatientProfile(
        patient_id="TEST-PATIENT",
        age=35,
        gender="female" if pregnant else "male",
        weight=75,
        height=170,
        diabetes_duration=5,
        smoking_years=0,
        conditions=["pregnancy"] if pregnant else [],
        allergies=[],
        cgm_readings=[100.0] * 20,
        requested_meal_type=meal_type,
        physical_activity_level="sedentary",
    )


def make_meal(
    *,
    carbs: float,
    fiber: float = 10.0,
    saturated_fat: float = 0.0,
    meal_type: str = "lunch",
) -> Meal:
    return Meal(
        meal_id="A",
        meal_name="Automated test meal",
        meal_description="Safe meal used only for automated testing.",
        meal_type=meal_type,
        components=[
            MealComponent(
                name="grilled chicken with vegetables",
                quantity="1 serving",
                grams=300.0,
                calories=400,
                carbs=carbs,
                protein=15,
                fat=10,
                fiber=fiber,
                sodium=300,
                gi_value=40.0,
            )
        ],
        nutrition=NutritionProfile(
            total_calories=400,
            total_carbs=carbs,
            total_protein=15,
            total_fat=10,
            total_fiber=fiber,
            total_sodium=300,
            total_saturated_fat=saturated_fat,
            total_added_sugar=0,
        ),
        explanation="Automated safety-rule test.",
    )


def glucose_context(
    *,
    current: float,
    p30: float | None = None,
    p60: float | None = None,
    p90: float | None = None,
) -> GlucoseContext:
    return GlucoseContext(
        current=current,
        predicted_30=current if p30 is None else p30,
        predicted_60=current if p60 is None else p60,
        predicted_90=current if p90 is None else p90,
        trend="stable",
    )


def run_one(
    *,
    patient: PatientProfile,
    meal: Meal,
    glucose: GlucoseContext,
):
    return run_safety_and_limits(
        patient=patient,
        meals=[meal],
        glucose=glucose,
        daily_calories=DAILY_CALORIES,
        config=CFG,
    )


# ---------------------------------------------------------------------------
# 1) Hypoglycemia boundary: 3 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("current", "expected_hypo"),
    [
        (69.0, True),
        (70.0, True),
        (71.0, False),
    ],
)
def test_hypoglycemia_boundary(current: float, expected_hypo: bool) -> None:
    result = run_one(
        patient=make_patient(),
        meal=make_meal(carbs=20),
        glucose=glucose_context(current=current, p30=100, p60=100, p90=100),
    )

    assert result.hypo is expected_hypo
    if expected_hypo:
        assert result.verdicts == []
        assert result.survivors == []
        assert result.instruction is not None
        assert "15 g" in result.instruction
        assert "15 minutes" in result.instruction
    else:
        assert len(result.verdicts) == 1


# ---------------------------------------------------------------------------
# 2) Glucose regime boundaries: 9 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("glucose", "expected_regime"),
    [
        (glucose_context(current=139, p30=159, p60=159, p90=159), "standard"),
        (glucose_context(current=140, p30=100, p60=100, p90=100), "elevated"),
        (glucose_context(current=179, p30=100, p60=100, p90=100), "elevated"),
        (glucose_context(current=179.5, p30=100, p60=100, p90=100), "elevated"),
        (glucose_context(current=180, p30=100, p60=100, p90=100), "high"),
        (glucose_context(current=100, p30=160, p60=100, p90=100), "elevated"),
        (glucose_context(current=100, p30=179, p60=100, p90=100), "elevated"),
        (glucose_context(current=100, p30=179.5, p60=100, p90=100), "elevated"),
        (glucose_context(current=100, p30=180, p60=100, p90=100), "high"),
    ],
)
def test_glucose_regime_boundaries(
    glucose: GlucoseContext,
    expected_regime: str,
) -> None:
    assert classify_regime(glucose, CFG.glucose_aware) == expected_regime


# ---------------------------------------------------------------------------
# 3) Non-pregnant main-meal limits: 6 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("glucose", "carbs", "expected_verdict", "expected_limit"),
    [
        (glucose_context(current=180), 30.00, Verdict.PASS, 30.0),
        (glucose_context(current=180), 30.01, Verdict.REJECT, 30.0),
        (glucose_context(current=150), 45.00, Verdict.PASS, 45.0),
        (glucose_context(current=150), 45.01, Verdict.REJECT, 45.0),
        (glucose_context(current=100), 60.00, Verdict.PASS, 60.0),
        (glucose_context(current=100), 60.01, Verdict.REJECT, 60.0),
    ],
)
def test_nonpregnant_main_meal_carb_limits(
    glucose: GlucoseContext,
    carbs: float,
    expected_verdict: Verdict,
    expected_limit: float,
) -> None:
    result = run_one(
        patient=make_patient(pregnant=False, meal_type="lunch"),
        meal=make_meal(carbs=carbs, meal_type="lunch"),
        glucose=glucose,
    )
    candidate = result.verdicts[0]

    assert candidate.verdict == expected_verdict
    if expected_verdict == Verdict.REJECT:
        carb_violations = [v for v in candidate.violations if v.rule == "carb_ceiling"]
        assert len(carb_violations) == 1
        assert carb_violations[0].limit == pytest.approx(expected_limit)
        assert result.survivors == []
    else:
        assert all(v.rule != "carb_ceiling" for v in candidate.violations)
        assert len(result.survivors) == 1


# ---------------------------------------------------------------------------
# 4) Pregnant main-meal ratios: 6 cases
# At 2000 kcal and lunch share 20%:
# high 35% -> 35 g, elevated 40% -> 40 g, standard 45% -> 45 g.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("glucose", "carbs", "expected_verdict", "expected_limit"),
    [
        (glucose_context(current=180), 35.00, Verdict.PASS, 35.0),
        (glucose_context(current=180), 35.01, Verdict.REJECT, 35.0),
        (glucose_context(current=150), 40.00, Verdict.PASS, 40.0),
        (glucose_context(current=150), 40.01, Verdict.REJECT, 40.0),
        (glucose_context(current=100), 45.00, Verdict.PASS, 45.0),
        (glucose_context(current=100), 45.01, Verdict.REJECT, 45.0),
    ],
)
def test_pregnant_main_meal_energy_ratios(
    glucose: GlucoseContext,
    carbs: float,
    expected_verdict: Verdict,
    expected_limit: float,
) -> None:
    result = run_one(
        patient=make_patient(pregnant=True, meal_type="lunch"),
        meal=make_meal(carbs=carbs, meal_type="lunch"),
        glucose=glucose,
    )
    candidate = result.verdicts[0]

    assert candidate.verdict == expected_verdict
    assert candidate.pregnancy_carb_advisory == (
        "You need at least 175 g carbohydrate per day during pregnancy. "
        f"This meal provides {carbs:g} g carbohydrate."
    )

    if expected_verdict == Verdict.REJECT:
        carb_violations = [v for v in candidate.violations if v.rule == "carb_ceiling"]
        assert len(carb_violations) == 1
        assert carb_violations[0].limit == pytest.approx(expected_limit)
        assert result.survivors == []
    else:
        assert all(v.rule != "carb_ceiling" for v in candidate.violations)
        assert len(result.survivors) == 1


# ---------------------------------------------------------------------------
# 5) Snack limits across low/high glucose: 8 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("pregnant", "current", "carbs", "expected_verdict", "expected_limit"),
    [
        (False, 100, 25.00, Verdict.PASS, 25.0),
        (False, 100, 25.01, Verdict.REJECT, 25.0),
        (False, 200, 25.00, Verdict.PASS, 25.0),
        (False, 200, 25.01, Verdict.REJECT, 25.0),
        (True, 100, 30.00, Verdict.PASS, 30.0),
        (True, 100, 30.01, Verdict.REJECT, 30.0),
        (True, 200, 30.00, Verdict.PASS, 30.0),
        (True, 200, 30.01, Verdict.REJECT, 30.0),
    ],
)
def test_snack_carb_limits_do_not_change_by_glucose_regime(
    pregnant: bool,
    current: float,
    carbs: float,
    expected_verdict: Verdict,
    expected_limit: float,
) -> None:
    result = run_one(
        patient=make_patient(pregnant=pregnant, meal_type="snack"),
        meal=make_meal(carbs=carbs, meal_type="snack"),
        glucose=glucose_context(current=current),
    )
    candidate = result.verdicts[0]

    assert candidate.verdict == expected_verdict
    if expected_verdict == Verdict.REJECT:
        violations = [v for v in candidate.violations if v.rule == "snack_carb_ceiling"]
        assert len(violations) == 1
        assert violations[0].limit == pytest.approx(expected_limit)
    else:
        assert all(v.rule != "snack_carb_ceiling" for v in candidate.violations)


# ---------------------------------------------------------------------------
# 6) Pregnancy daily-carbohydrate advisory: 2 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("pregnant", "expected_advisory"),
    [
        (
            True,
            "You need at least 175 g carbohydrate per day during pregnancy. "
            "This meal provides 20 g carbohydrate.",
        ),
        (False, None),
    ],
)
def test_pregnancy_daily_carbohydrate_advisory(
    pregnant: bool,
    expected_advisory: str | None,
) -> None:
    result = run_one(
        patient=make_patient(pregnant=pregnant, meal_type="lunch"),
        meal=make_meal(carbs=20, meal_type="lunch"),
        glucose=glucose_context(current=100),
    )
    assert result.verdicts[0].pregnancy_carb_advisory == expected_advisory


# ---------------------------------------------------------------------------
# 7) Fiber is advisory-only: 3 cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("fiber_offset", "expects_advisory"),
    [
        (-0.01, True),
        (0.00, False),
        (2.00, False),
    ],
)
def test_fiber_is_advisory_only(
    fiber_offset: float,
    expects_advisory: bool,
) -> None:
    patient = make_patient(pregnant=False, meal_type="lunch")
    limits = calculate_limits(patient, "lunch", DAILY_CALORIES, CFG.limit_sheet)
    fiber = limits.min_fiber + fiber_offset

    result = run_one(
        patient=patient,
        meal=make_meal(carbs=20, fiber=fiber, meal_type="lunch"),
        glucose=glucose_context(current=100),
    )
    candidate = result.verdicts[0]

    assert candidate.verdict == Verdict.PASS
    assert len(result.survivors) == 1
    assert all(v.nutrient != "fiber" for v in candidate.violations)
    assert (candidate.fiber_advisory is not None) is expects_advisory
    if expects_advisory:
        assert candidate.fiber_advisory.startswith("You need at least")
        assert "this meal provides" in candidate.fiber_advisory


# ---------------------------------------------------------------------------
# 8) Validated requested meal type overrides LLM-echoed meal type: 1 case
# ---------------------------------------------------------------------------

def test_requested_meal_type_overrides_meal_echo() -> None:
    # The patient requested a snack, but the generated object incorrectly says lunch.
    # The snack ceiling (25 g), not the main-meal ceiling, must be applied.
    result = run_one(
        patient=make_patient(pregnant=False, meal_type="snack"),
        meal=make_meal(carbs=26, meal_type="lunch"),
        glucose=glucose_context(current=100),
    )
    candidate = result.verdicts[0]

    assert candidate.verdict == Verdict.REJECT
    assert any(v.rule == "snack_carb_ceiling" and v.limit == 25 for v in candidate.violations)
    assert all(v.rule != "carb_ceiling" for v in candidate.violations)


# ---------------------------------------------------------------------------
# 9) Pregnancy advisory survives JSON serialization: 1 case
# ---------------------------------------------------------------------------

def test_pregnancy_advisory_is_serialized_to_json_payload() -> None:
    result = run_one(
        patient=make_patient(pregnant=True, meal_type="lunch"),
        meal=make_meal(carbs=20, meal_type="lunch"),
        glucose=glucose_context(current=100),
    )

    payload = _candidate_verdicts_to_dict(result)

    assert payload[0]["pregnancy_carb_advisory"] == (
        "You need at least 175 g carbohydrate per day during pregnancy. "
        "This meal provides 20 g carbohydrate."
    )
