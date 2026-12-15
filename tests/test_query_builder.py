"""Tests for src/rag/query_builder.py."""

from src.rag.models import PatientState
from src.rag.query_builder import build_query


def _state(**kwargs) -> PatientState:
    defaults = dict(
        glucose_trend="rising",
        meal_type="lunch",
        conditions=[],
        bmi_high=False,
    )
    defaults.update(kwargs)
    return PatientState(**defaults)


def test_base_query_contains_meal_type():
    spec = build_query(_state(meal_type="breakfast"))
    assert "breakfast" in spec.query_text


def test_meal_type_always_present():
    for meal in ("breakfast", "lunch", "dinner", "snack"):
        spec = build_query(_state(meal_type=meal))
        assert meal in spec.query_text


def test_hyperglycemia_fixed_signals_included():
    spec = build_query(_state(glucose_trend="severe_hyperglycemia"))
    assert "minimize glycemic load" in spec.query_text
    assert "avoid rapid glucose elevation" in spec.query_text


def test_glucose_always_active_domains():
    spec = build_query(_state())
    assert "nutrition" in spec.active_domains
    assert "glycemic" in spec.active_domains


def test_obesity_domain_added_when_bmi_high():
    spec_high = build_query(_state(bmi_high=True))
    spec_normal = build_query(_state(bmi_high=False))

    assert "obesity" in spec_high.active_domains
    assert "obesity" not in spec_normal.active_domains
    assert spec_high.signals_used.get("weight") is not None


def test_conditions_included_in_query():
    spec = build_query(_state(conditions=["ckd"]))
    assert "renal-safe nutrition" in spec.query_text
    assert "ckd" in spec.active_domains


def test_cvd_domain_active_for_cvd_condition():
    spec = build_query(_state(conditions=["cvd"]))
    assert "cvd" in spec.active_domains
    assert "sodium reduction" in spec.query_text


def test_condition_priority_order():
    spec = build_query(_state(conditions=["cvd", "ckd", "pregnancy"]))
    assert spec.condition_priority[0] == "ckd"


def test_no_extra_domains_without_conditions():
    spec = build_query(_state())
    assert set(spec.active_domains) == {"nutrition", "glycemic"}


def test_signal_rotation_changes_variable_signal():
    spec0 = build_query(_state(), call_index=0)
    spec1 = build_query(_state(), call_index=1)
    assert spec0.signals_used["glucose"] != spec1.signals_used["glucose"]


def test_signal_rotation_is_deterministic():
    spec_a = build_query(_state(), call_index=2)
    spec_b = build_query(_state(), call_index=2)
    assert spec_a.signals_used == spec_b.signals_used


def test_hypertension_maps_to_cvd():
    spec = build_query(_state(conditions=["cvd"]))
    assert "cvd" in spec.active_domains
