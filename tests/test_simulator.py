"""Deterministic tests for the Iteration 4 CarbMetSim wrapper.

Tests 1-12 must not invoke the subprocess. Only test_end_to_end_real_binary
does, and it is skipped when the compiled binary is absent.
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from src.generation.meal_schema import Meal, MealComponent, NutritionProfile
from src.input.patient_profile import PatientProfile
from src.validation import carbmetsim_inputs as cmi
from src.validation import simulator as sim
from src.validation.simulator import (
    SimulationResult,
    aggregate_seed_results,
    compute_incremental_auc,
    is_ranking_stable,
    log_comparison,
    parse_bgl_line,
)

CFG = sim.load_carbmetsim_config()


@pytest.mark.parametrize("platform_name", ["nt", "posix"])
def test_simulator_invocation_uses_platform_adapter(platform_name, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            "0:10:0 600 HumanBody:: BGL 100\n"
            "0:10:1 601 HumanBody:: BGL 120\n"
        ))

    monkeypatch.setattr(sim, "os", SimpleNamespace(name=platform_name))
    monkeypatch.setattr(sim.subprocess, "run", run)
    result = sim._run_one_seed(
        binary_wsl_path="/binary", wsl_distro="Ubuntu", foods_wsl_path="/foods",
        exercise_wsl_path="/exercise", params_wsl_path="/params", events_wsl_path="/events",
        seed="fixed", timeout_seconds=30, warmup_minutes=600,
        peak_search_window_minutes=1, iauc_window_minutes=1,
        baseline_return_tolerance_mgdl=10, observation_window=1,
    )
    assert commands[0][0] == ("wsl" if platform_name == "nt" else "/binary")
    assert commands[0][-2:] == ["fixed", "/dev/stdout"]
    assert result["seed"] == "fixed"
    assert result["area_under_curve"] == 10


def _component(**overrides) -> MealComponent:
    values = dict(
        name="Test component", quantity="100g", grams=100.0, calories=200.0,
        carbs=30.0, protein=10.0, fat=5.0, fiber=5.0, sodium=100.0, gi_value=50.0,
    )
    values.update(overrides)
    return MealComponent(**values)


def _meal(components: list[MealComponent], meal_name: str = "Test Meal") -> Meal:
    total_carbs = sum(c.carbs for c in components)
    total_protein = sum(c.protein for c in components)
    total_fat = sum(c.fat for c in components)
    total_fiber = sum(c.fiber for c in components)
    total_sodium = sum(c.sodium for c in components)
    total_calories = sum(c.calories for c in components)
    return Meal(
        meal_id="A",
        meal_name=meal_name,
        meal_description="Test meal used only for simulator unit tests.",
        meal_type="lunch",
        components=components,
        nutrition=NutritionProfile(
            total_calories=total_calories, total_carbs=total_carbs,
            total_protein=total_protein, total_fat=total_fat, total_fiber=total_fiber,
            total_sodium=total_sodium, total_saturated_fat=1.0, total_added_sugar=0.0,
        ),
        explanation="Simulator unit test meal.",
    )


def _patient(**overrides) -> PatientProfile:
    values = dict(
        patient_id="SIM-TEST", age=52, gender="male", weight=90.0, height=175.0,
        diabetes_duration=7, smoking_years=0, conditions=[], allergies=[],
        cgm_readings=[140.0] * 20, requested_meal_type="lunch",
        physical_activity_level="active",
    )
    values.update(overrides)
    return PatientProfile(**values)


# 1. test_rag_sag_split_conserves_carb
@pytest.mark.parametrize(
    "carbs,fiber,gi_value",
    [(30.0, 5.0, 40.0), (60.0, 0.0, 85.0), (10.0, 2.0, 0.0), (45.0, 10.0, 110.0)],
)
def test_rag_sag_split_conserves_carb(carbs, fiber, gi_value):
    meal = _meal([_component(carbs=carbs, fiber=fiber, gi_value=gi_value, grams=200.0)])
    row, _ = cmi.build_foods_content(meal, CFG)
    _, _, _, rag, sag, _, _ = row.split()
    assert abs((float(rag) + float(sag)) - max(carbs - fiber, 0.0)) < 1e-6


# 2. test_rag_fraction_anchors
@pytest.mark.parametrize("gi_value,expected", [(40.0, 0.30), (62.0, 0.54), (85.0, 0.80)])
def test_rag_fraction_anchors(gi_value, expected):
    assert abs(cmi.compute_rag_fraction(gi_value, CFG) - expected) <= 0.01


# 3. test_rag_fraction_clamped
def test_rag_fraction_clamped():
    assert cmi.compute_rag_fraction(0.0, CFG) == CFG["rag_sag_mapping"]["f_rag_min"]
    assert cmi.compute_rag_fraction(110.0, CFG) == CFG["rag_sag_mapping"]["f_rag_max"]


# 4. test_zero_carb_component
def test_zero_carb_component():
    meal = _meal([_component(carbs=0.0, fiber=0.0, protein=20.0, fat=8.0, grams=150.0)])
    row, _ = cmi.build_foods_content(meal, CFG)
    _, _, _, rag, sag, protein, fat = row.split()
    assert float(rag) == 0.0
    assert float(sag) == 0.0
    assert float(protein) == 20.0
    assert float(fat) == 8.0


# 5. test_fiber_exceeds_carbs_clamped
def test_fiber_exceeds_carbs_clamped():
    meal = _meal([_component(carbs=10.0, fiber=25.0, grams=100.0)])
    row, _ = cmi.build_foods_content(meal, CFG)
    _, _, _, rag, sag, _, _ = row.split()
    assert float(rag) >= 0.0
    assert float(sag) >= 0.0


# 6. test_age_guard
@pytest.mark.parametrize("age", [19, 80])
def test_age_guard(age, monkeypatch):
    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess must not be invoked when the age guard fires")

    monkeypatch.setattr(subprocess, "run", _fail_if_called)

    patient = _patient(age=age)
    with pytest.raises(cmi.SimulatorInputError, match="20-79"):
        cmi.compute_param_overrides(patient, CFG)
    assert not called


# 7. test_foodsfile_description_has_no_spaces
def test_foodsfile_description_has_no_spaces():
    meal = _meal([_component()], meal_name="Grilled Chicken & Rice Bowl!")
    row, _ = cmi.build_foods_content(meal, CFG)
    description = row.split()[1]
    assert " " not in description


# 8. test_events_grams_is_integer
def test_events_grams_is_integer():
    meal = _meal([_component(grams=123.6, carbs=30.0, fiber=5.0)])
    foods_row, total_grams = cmi.build_foods_content(meal, CFG)
    events_content = cmi.build_events_content(total_grams, CFG)
    serving_size = int(foods_row.split()[2])
    fire_line = events_content.splitlines()[0]
    howmuch = fire_line.split()[-1]
    assert isinstance(total_grams, int)
    assert howmuch == str(serving_size)
    assert int(howmuch) == serving_size


# 9. test_parse_bgl_line
def test_parse_bgl_line():
    assert parse_bgl_line("0:10:4 604  HumanBody:: BGL 215.485") == (604, 215.485)


def test_parse_bgl_line_ignores_non_bgl_lines():
    assert parse_bgl_line("0:0:0 0  Liver:: Glycolysis 24.896") is None


# 10. test_iauc_clips_below_baseline
def test_iauc_clips_below_baseline():
    baseline = 200.0
    # Dips 20 mg/dL under baseline for the whole window - should contribute 0, not negative.
    bgl = {t: baseline - 20.0 for t in range(0, 121)}
    assert compute_incremental_auc(bgl, baseline, window_minutes=120) == 0.0


def test_iauc_positive_excursion():
    baseline = 200.0
    bgl = {t: baseline + 10.0 for t in range(0, 121)}
    # Constant +10 above baseline for 120 minutes -> trapezoid area = 10 * 120.
    assert abs(compute_incremental_auc(bgl, baseline, window_minutes=120) - 1200.0) < 1e-6


# 11. test_aggregation_shapes
def test_aggregation_shapes():
    per_seed = [
        {
            "peak_glucose": 250.0 + i, "time_to_peak": 60.0, "glucose_at_60min": 240.0,
            "glucose_at_120min": 220.0, "area_under_curve": 1000.0 + i * 10,
            "returns_to_baseline": i % 2 == 0, "baseline_glucose": 200.0,
            "wall_clock_seconds": 0.18,
        }
        for i in range(10)
    ]
    result = aggregate_seed_results(per_seed)
    assert result["peak_glucose"] == pytest.approx(254.5)
    assert result["area_under_curve"] == pytest.approx(1045.0)
    assert result["area_under_curve_sd"] > 0
    assert 0.0 <= result["returns_to_baseline_rate"] <= 1.0
    sim_result = SimulationResult(meal_id="A", seed_count=len(per_seed), **result)
    assert sim_result.seed_count == 10


# 12. test_ranking_stable_flag
def test_ranking_stable_flag_overlapping_distributions():
    top1 = SimulationResult(
        meal_id="A", seed_count=10, peak_glucose=250.0, peak_glucose_sd=5.0,
        time_to_peak=60.0, glucose_at_60min=240.0, glucose_at_60min_sd=5.0,
        glucose_at_120min=220.0, glucose_at_120min_sd=5.0,
        area_under_curve=1000.0, area_under_curve_sd=50.0,
        returns_to_baseline=False, returns_to_baseline_rate=0.0, baseline_glucose=200.0,
    )
    top2 = top1.model_copy(update={"meal_id": "B", "area_under_curve": 1020.0})
    assert is_ranking_stable(top1, top2) is False


def test_ranking_stable_flag_well_separated():
    top1 = SimulationResult(
        meal_id="A", seed_count=10, peak_glucose=250.0, peak_glucose_sd=5.0,
        time_to_peak=60.0, glucose_at_60min=240.0, glucose_at_60min_sd=5.0,
        glucose_at_120min=220.0, glucose_at_120min_sd=5.0,
        area_under_curve=1000.0, area_under_curve_sd=10.0,
        returns_to_baseline=False, returns_to_baseline_rate=0.0, baseline_glucose=200.0,
    )
    top2 = top1.model_copy(update={"meal_id": "B", "area_under_curve": 1400.0})
    assert is_ranking_stable(top1, top2) is True


def test_log_comparison_picks_lowest_auc_and_writes_all_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(sim, "_COMPARISON_LOG_FILE", tmp_path / "iter4_comparisons.jsonl")

    def _result(meal_id, auc):
        return SimulationResult(
            meal_id=meal_id, seed_count=10, peak_glucose=250.0, peak_glucose_sd=5.0,
            time_to_peak=60.0, glucose_at_60min=240.0, glucose_at_60min_sd=5.0,
            glucose_at_120min=220.0, glucose_at_120min_sd=5.0,
            area_under_curve=auc, area_under_curve_sd=10.0,
            returns_to_baseline=False, returns_to_baseline_rate=0.0, baseline_glucose=200.0,
        )

    patient = _patient()
    meals = [_meal([_component()], meal_name=f"Meal {mid}") for mid in "ABC"]
    for meal, mid in zip(meals, "ABC"):
        meal.meal_id = mid
    results = [_result("A", 1000.0), _result("B", 1400.0), _result("C", 900.0)]

    record = log_comparison(patient, meals, results)

    assert record["best_meal_id"] == "C"
    assert record["ranking_stable"] is True
    assert len(record["candidates"]) == 3

    logged = [json.loads(line) for line in (tmp_path / "iter4_comparisons.jsonl").read_text().splitlines()]
    assert len(logged) == 1
    assert logged[0]["patient_id"] == patient.patient_id


# 13. test_end_to_end_real_binary
_BINARY = sim._REPO_ROOT / CFG["simulator"]["binary_path"]


@pytest.mark.integration
@pytest.mark.skipif(not _BINARY.exists(), reason="carbmetsim binary not built")
def test_end_to_end_real_binary():
    validation_dir = _BINARY.parent / "conf_files_and_scripts" / "validation_meal_event"
    cmd = [
        sim._to_wsl_path(_BINARY),
        sim._to_wsl_path(validation_dir / "Food.txt"),
        sim._to_wsl_path(validation_dir / "Exercise.txt"),
        sim._to_wsl_path(validation_dir / "ParamsDiab.txt"),
        sim._to_wsl_path(validation_dir / "Events.txt"),
        "seed42", "/dev/stdout",
    ]
    if sim.os.name == "nt":
        cmd = ["wsl", "-d", CFG["simulator"]["wsl_distro"], "--", *cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    bgl_lines = [line for line in proc.stdout.splitlines() if "HumanBody:: BGL" in line]
    assert len(bgl_lines) == 1080
