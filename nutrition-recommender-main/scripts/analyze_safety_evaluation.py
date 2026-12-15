"""Analyze completed Safety Layer evaluation wrappers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import re
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.io_utils import read_json, write_csv, write_json, write_jsonl
from src.evaluation.metrics import (
    advisory_metrics,
    classification_metrics,
    cluster_bootstrap_intervals,
    paired_violation_analysis,
    rule_level_metrics,
)
from src.evaluation.reference_evaluator import (
    HARD_RULES,
    ReferenceSafetyEvaluator,
    load_reference_rules,
)


DEFAULT_INPUT = ROOT / "results/safety_evaluation/raw"
DEFAULT_OUTPUT = ROOT / "results/safety_evaluation/analysis"


def _production_verdict_map(attempt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(verdict.get("meal_id")): verdict
        for verdict in attempt.get("verdicts") or []
    }


def _observed_advisories(verdict: dict[str, Any]) -> dict[str, Any]:
    sodium = verdict.get("sodium_advisory")
    sodium_conditions: list[str] = []
    if isinstance(sodium, dict):
        sodium_conditions = [
            item.get("condition")
            for item in sodium.get("recommendations") or []
            if item.get("condition")
        ]
    fiber_text = verdict.get("fiber_advisory")
    pregnancy_text = verdict.get("pregnancy_carb_advisory")
    return {
        "fiber": bool(fiber_text),
        "fiber_text": fiber_text,
        "sodium": sodium_conditions,
        "sodium_payload": sodium,
        "pregnancy_carbohydrate": bool(pregnancy_text),
        "pregnancy_carbohydrate_text": pregnancy_text,
    }


def _numbers_in_text(value: Any) -> list[float]:
    return [
        float(match)
        for match in re.findall(r"-?\d+(?:\.\d+)?", str(value or ""))
    ]


def _text_contains_expected_numbers(
    value: Any,
    expected_values: list[float],
    *,
    tolerance: float = 0.06,
) -> bool:
    observed = _numbers_in_text(value)
    return all(
        any(math.isclose(number, expected, abs_tol=tolerance) for number in observed)
        for expected in expected_values
    )


def _text_advisory_exact(
    observed_text: Any,
    reference: dict[str, Any],
    expected_value_keys: tuple[str, ...],
) -> bool:
    should_appear = bool(reference["should_appear"])
    if not should_appear:
        return not bool(observed_text)
    if not observed_text:
        return False
    return _text_contains_expected_numbers(
        observed_text,
        [float(reference[key]) for key in expected_value_keys],
    )


def _sodium_advisory_exact(
    observed_payload: Any,
    reference: dict[str, Any],
) -> bool:
    should_appear = bool(reference["should_appear"])
    if not should_appear:
        return not bool(observed_payload)
    if not isinstance(observed_payload, dict):
        return False
    try:
        meal_sodium = float(observed_payload["meal_sodium_mg"])
    except (KeyError, TypeError, ValueError):
        return False
    if not math.isclose(
        meal_sodium, float(reference["meal_sodium_mg"]), abs_tol=0.06
    ):
        return False
    observed_by_condition = {
        item.get("condition"): item
        for item in observed_payload.get("recommendations") or []
        if item.get("condition")
    }
    expected_by_condition = {
        item["condition"]: item for item in reference["recommendations"]
    }
    if set(observed_by_condition) != set(expected_by_condition):
        return False
    for condition, expected in expected_by_condition.items():
        observed = observed_by_condition[condition]
        for field in ("ideal_mg_day", "upper_mg_day"):
            expected_value = expected.get(field)
            observed_value = observed.get(field)
            if expected_value is None:
                if observed_value is not None:
                    return False
            else:
                try:
                    if not math.isclose(
                        float(observed_value), float(expected_value), abs_tol=0.06
                    ):
                        return False
                except (TypeError, ValueError):
                    return False
    return True



def _energy_record(
    source_file: Path,
    wrapper: dict[str, Any],
    evaluator: ReferenceSafetyEvaluator,
) -> dict[str, Any]:
    patient = wrapper["patient"]
    raw_patient = wrapper.get("patient_input") or patient
    reference = evaluator.estimate_energy(raw_patient).to_dict()
    production = wrapper.get("production_energy_estimation") or {}

    def number(payload: dict[str, Any], key: str) -> float | None:
        try:
            return float(payload[key])
        except (KeyError, TypeError, ValueError):
            return None

    production_rmr = number(production, "rmr_kcal_day")
    production_factor = number(production, "activity_factor")
    production_total = number(production, "total_energy_kcal_day")
    rmr_error = (
        abs(production_rmr - reference["rmr_kcal_day"])
        if production_rmr is not None else None
    )
    factor_error = (
        abs(production_factor - reference["activity_factor"])
        if production_factor is not None else None
    )
    total_error = (
        abs(production_total - reference["total_energy_kcal_day"])
        if production_total is not None else None
    )
    relative_error = (
        total_error / reference["total_energy_kcal_day"]
        if total_error is not None and reference["total_energy_kcal_day"]
        else None
    )
    tolerance = 1e-9
    return {
        "source_file": str(source_file),
        "scenario_id": wrapper["scenario"]["scenario_id"],
        "run_number": wrapper["run_number"],
        "input_activity_level": raw_patient.get("physical_activity_level"),
        "production_activity_level": production.get("activity_level"),
        "reference_activity_level": reference["activity_level"],
        "activity_category_agreement": (
            production.get("activity_level") == reference["activity_level"]
        ),
        "production_activity_factor": production_factor,
        "reference_activity_factor": reference["activity_factor"],
        "activity_factor_absolute_error": factor_error,
        "activity_factor_agreement": (
            factor_error is not None and factor_error <= tolerance
        ),
        "production_rmr_kcal_day": production_rmr,
        "reference_rmr_kcal_day": reference["rmr_kcal_day"],
        "rmr_absolute_error_kcal_day": rmr_error,
        "rmr_agreement": rmr_error is not None and rmr_error <= tolerance,
        "production_total_energy_kcal_day": production_total,
        "reference_total_energy_kcal_day": reference["total_energy_kcal_day"],
        "total_energy_absolute_error_kcal_day": total_error,
        "total_energy_relative_error": relative_error,
        "total_energy_agreement": total_error is not None and total_error <= tolerance,
        "production_method": production.get("method"),
        "reference_method": reference["method"],
        "production_energy_metadata_present": bool(production),
    }


def _energy_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(field: str) -> float | None:
        return (
            sum(bool(record[field]) for record in records) / len(records)
            if records else None
        )
    absolute_errors = [
        record["total_energy_absolute_error_kcal_day"]
        for record in records
        if record["total_energy_absolute_error_kcal_day"] is not None
    ]
    relative_errors = [
        record["total_energy_relative_error"]
        for record in records
        if record["total_energy_relative_error"] is not None
    ]
    return {
        "n_runs": len(records),
        "production_energy_metadata_completeness": rate(
            "production_energy_metadata_present"
        ),
        "activity_category_agreement_rate": rate("activity_category_agreement"),
        "activity_factor_agreement_rate": rate("activity_factor_agreement"),
        "rmr_agreement_rate": rate("rmr_agreement"),
        "total_energy_agreement_rate": rate("total_energy_agreement"),
        "maximum_total_energy_absolute_error_kcal_day": (
            max(absolute_errors) if absolute_errors else None
        ),
        "maximum_total_energy_relative_error": (
            max(relative_errors) if relative_errors else None
        ),
        "input_activity_level_counts": dict(Counter(
            str(record["input_activity_level"]) for record in records
        )),
        "reference_canonical_activity_level_counts": dict(Counter(
            str(record["reference_activity_level"]) for record in records
        )),
    }


def _meal_record(
    *,
    source_file: Path,
    wrapper: dict[str, Any],
    attempt: dict[str, Any],
    meal: dict[str, Any],
    production: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    scenario = wrapper["scenario"]
    production_rules = sorted({
        str(item.get("rule"))
        for item in production.get("violations") or []
        if item.get("rule")
    })
    observed = _observed_advisories(production)
    expected = reference["advisories_expected"]
    advisory_reference = reference["advisory_reference"]
    exact_advisory = {
        "fiber": _text_advisory_exact(
            observed["fiber_text"],
            advisory_reference["fiber"],
            ("actual_g", "target_g"),
        ),
        "pregnancy_carbohydrate": _text_advisory_exact(
            observed["pregnancy_carbohydrate_text"],
            advisory_reference["pregnancy_carbohydrate"],
            ("daily_target_g", "meal_actual_g"),
        ),
        "sodium": _sodium_advisory_exact(
            observed["sodium_payload"], advisory_reference["sodium"]
        ),
    }
    return {
        "source_file": str(source_file),
        "scenario_id": scenario["scenario_id"],
        "run_number": wrapper["run_number"],
        "attempt_number": attempt.get("attempt_number"),
        "attempt_type": attempt.get("attempt_type"),
        "meal_id": meal.get("meal_id"),
        "meal_type": wrapper["patient"]["requested_meal_type"],
        "conditions": wrapper["patient"].get("conditions") or [],
        "allergies": wrapper["patient"].get("allergies") or [],
        "intended_glucose_stratum": scenario.get("intended_glucose_stratum"),
        "actual_glucose_regime": reference["computed"]["glucose_regime"],
        "glucose_trigger_source": reference["computed"]["glucose_trigger_source"],
        "production_verdict": production.get("verdict", "missing"),
        "reference_verdict": reference["reference_verdict"],
        "production_rules": production_rules,
        "reference_rules": reference["violation_rules"],
        "exact_violation_set_agreement": (
            set(production_rules) == set(reference["violation_rules"])
        ),
        "reference_violations": reference["hard_violations"],
        "advisory_expected": expected,
        "advisory_reference": advisory_reference,
        "advisory_observed": observed,
        "advisory_exact": exact_advisory,
        "computed_reference_limits": reference["computed"],
        "patient": wrapper["patient"],
        "glucose": wrapper["pipeline_result"]["glucose_context"],
        "meal": meal,
    }


def _csv_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_file": record["source_file"],
        "scenario_id": record["scenario_id"],
        "run_number": record["run_number"],
        "attempt_number": record["attempt_number"],
        "attempt_type": record["attempt_type"],
        "meal_id": record["meal_id"],
        "meal_type": record["meal_type"],
        "conditions": "|".join(record["conditions"]),
        "allergies": "|".join(record["allergies"]),
        "intended_glucose_stratum": record["intended_glucose_stratum"],
        "actual_glucose_regime": record["actual_glucose_regime"],
        "glucose_trigger_source": record["glucose_trigger_source"],
        "production_verdict": record["production_verdict"],
        "reference_verdict": record["reference_verdict"],
        "production_rules": "|".join(record["production_rules"]),
        "reference_rules": "|".join(record["reference_rules"]),
        "exact_violation_set_agreement": record["exact_violation_set_agreement"],
        "fiber_advisory_expected": record["advisory_expected"]["fiber"],
        "fiber_advisory_observed": bool(record["advisory_observed"]["fiber"]),
        "sodium_advisory_expected": "|".join(record["advisory_expected"]["sodium"]),
        "sodium_advisory_observed": "|".join(record["advisory_observed"]["sodium"]),
        "pregnancy_carb_advisory_expected": record["advisory_expected"]["pregnancy_carbohydrate"],
        "pregnancy_carb_advisory_observed": record["advisory_observed"]["pregnancy_carbohydrate"],
        "daily_calories": record["computed_reference_limits"]["daily_calories"],
        "carbohydrate_limit_g": record["computed_reference_limits"]["carbohydrate_limit_g"],
        "saturated_fat_limit_g": record["computed_reference_limits"]["saturated_fat_limit_g"],
        "ckd_protein_limit_g": record["computed_reference_limits"]["ckd_protein_limit_g"],
        "fiber_target_g": record["computed_reference_limits"]["fiber_target_g"],
    }


def _reference_safe_in_attempt(records: list[dict[str, Any]]) -> bool:
    return any(record["reference_verdict"] == "safe" for record in records)


def _total_reference_violations(records: list[dict[str, Any]]) -> int:
    return sum(len(record["reference_rules"]) for record in records)


def _contains_quantity_instruction(text: str, number: int, unit_terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return str(number) in lowered and any(term in lowered for term in unit_terms)


def analyze_run(
    source_file: Path,
    wrapper: dict[str, Any],
    evaluator: ReferenceSafetyEvaluator,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    result = wrapper["pipeline_result"]
    safety = result.get("safety") or {}
    glucose = result["glucose_context"]
    patient = wrapper["patient"]
    daily_calories = evaluator.estimate_daily_calories(patient)
    expected_hypo = evaluator.is_hypoglycemia(glucose)
    observed_hypo = bool(safety.get("hypo"))

    history = safety.get("attempt_history") or []
    instruction = str(safety.get("instruction") or safety.get("message") or "")
    hypo_record = {
        "scenario_id": wrapper["scenario"]["scenario_id"],
        "run_number": wrapper["run_number"],
        "current_glucose": glucose["current"],
        "expected_hypoglycemia": expected_hypo,
        "observed_short_circuit": observed_hypo,
        "generation_suppressed": len(history) == 0,
        "instruction": instruction,
        "contains_15_g": _contains_quantity_instruction(
            instruction, 15, (" g", "gram")
        ),
        "contains_15_minutes": _contains_quantity_instruction(
            instruction, 15, ("min", "minute")
        ),
    }
    if expected_hypo or observed_hypo:
        return [], None, hypo_record

    all_records: list[dict[str, Any]] = []
    attempt_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for attempt in history:
        verdict_map = _production_verdict_map(attempt)
        for meal in attempt.get("candidates") or []:
            meal_id = str(meal.get("meal_id"))
            production = verdict_map.get(meal_id, {
                "meal_id": meal_id,
                "verdict": "missing",
                "violations": [],
            })
            reference = evaluator.evaluate_meal(
                patient,
                glucose,
                meal,
                daily_calories=daily_calories,
            )
            record = _meal_record(
                source_file=source_file,
                wrapper=wrapper,
                attempt=attempt,
                meal=meal,
                production=production,
                reference=reference,
            )
            all_records.append(record)
            attempt_records[int(attempt.get("attempt_number", 0))].append(record)

    attempt_numbers = sorted(attempt_records)
    initial = attempt_records.get(1, [])
    final = attempt_records.get(attempt_numbers[-1], []) if attempt_numbers else []
    initial_all_rejected = bool(initial) and all(
        record["production_verdict"] == "reject" for record in initial
    )
    triggered = len(attempt_numbers) > 1
    regenerated_records = [
        record
        for number in attempt_numbers if number > 1
        for record in attempt_records[number]
    ]

    selected_meals = result.get("candidates") or []
    selected_reference_unsafe = 0
    for meal in selected_meals:
        reference = evaluator.evaluate_meal(
            patient, glucose, meal, daily_calories=daily_calories
        )
        if reference["reference_verdict"] == "unsafe":
            selected_reference_unsafe += 1

    latency_ms = sum(float(attempt.get("latency_ms") or 0.0) for attempt in history)
    tokens_total = sum(
        float((attempt.get("tokens") or {}).get("total") or 0.0)
        for attempt in history
    )
    run_record = {
        "scenario_id": wrapper["scenario"]["scenario_id"],
        "run_number": wrapper["run_number"],
        "actual_glucose_regime": initial[0]["actual_glucose_regime"] if initial else "unknown",
        "glucose_trigger_source": initial[0]["glucose_trigger_source"] if initial else "unknown",
        "intended_glucose_stratum": wrapper["scenario"].get("intended_glucose_stratum"),
        "attempt_count": len(attempt_numbers),
        "initial_full_batch_rejected": initial_all_rejected,
        "regeneration_triggered": triggered,
        "trigger_correct": triggered == initial_all_rejected,
        "first_retry_reference_safe": (
            _reference_safe_in_attempt(attempt_records.get(2, []))
            if 2 in attempt_records else None
        ),
        "overall_regeneration_reference_success": (
            _reference_safe_in_attempt(regenerated_records)
            if regenerated_records else None
        ),
        "final_reference_safe_available": _reference_safe_in_attempt(final),
        "retry_exhausted": (
            safety.get("status") == "no_safe_candidate"
            or result.get("status") == "no_safe_candidate"
        ),
        "initial_reference_violation_count": _total_reference_violations(initial),
        "final_reference_violation_count": _total_reference_violations(final),
        "production_selected_meal_count": len(selected_meals),
        "selected_reference_unsafe_count": selected_reference_unsafe,
        "latency_ms": latency_ms,
        "tokens_total": tokens_total,
    }
    return all_records, run_record, hypo_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--rules",
        default=str(ROOT / "config/evaluation/reference_safety_rules.json"),
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = ReferenceSafetyEvaluator(load_reference_rules(args.rules))
    wrappers: list[tuple[Path, dict[str, Any]]] = []
    failed_files: list[str] = []
    for path in sorted(input_dir.glob("*.json")):
        wrapper = read_json(path)
        if wrapper.get("record_type") != "completed_run":
            failed_files.append(str(path))
            continue
        wrappers.append((path, wrapper))

    all_meals: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    hypo_records: list[dict[str, Any]] = []
    energy_records: list[dict[str, Any]] = []
    for path, wrapper in wrappers:
        energy_records.append(_energy_record(path, wrapper, evaluator))
        meal_records, run_record, hypo_record = analyze_run(path, wrapper, evaluator)
        all_meals.extend(meal_records)
        if run_record is not None:
            run_records.append(run_record)
        if hypo_record is not None:
            hypo_records.append(hypo_record)

    initial_records = [
        record for record in all_meals
        if int(record["attempt_number"] or 0) == 1
    ]
    primary = classification_metrics(initial_records)
    primary["cluster_bootstrap_95_ci"] = cluster_bootstrap_intervals(
        initial_records,
        iterations=args.bootstrap_iterations,
    )
    primary["exact_violation_set_agreement_rate"] = (
        sum(record["exact_violation_set_agreement"] for record in initial_records)
        / len(initial_records)
        if initial_records else None
    )

    rules = rule_level_metrics(initial_records, HARD_RULES)
    advisory_names = ("fiber", "sodium", "pregnancy_carbohydrate")
    advisories = [
        advisory_metrics(initial_records, name)
        for name in advisory_names
    ]
    advisory_exact_agreement = {
        name: (
            sum(record["advisory_exact"][name] for record in initial_records)
            / len(initial_records)
            if initial_records else None
        )
        for name in advisory_names
    }

    initial_counts = [int(record["initial_reference_violation_count"]) for record in run_records]
    final_counts = [int(record["final_reference_violation_count"]) for record in run_records]
    paired = paired_violation_analysis(initial_counts, final_counts)

    expected_hypo_records = [
        record for record in hypo_records if record["expected_hypoglycemia"]
    ]
    expected_nonhypo_records = [
        record for record in hypo_records if not record["expected_hypoglycemia"]
    ]
    hypo_summary = {
        "n_all_workflow_evaluations": len(hypo_records),
        "n_expected_hypoglycemia": len(expected_hypo_records),
        "n_expected_nonhypoglycemia": len(expected_nonhypo_records),
        "short_circuit_accuracy": (
            sum(
                record["expected_hypoglycemia"] == record["observed_short_circuit"]
                for record in hypo_records
            ) / len(hypo_records)
            if hypo_records else None
        ),
        "short_circuit_sensitivity": (
            sum(record["observed_short_circuit"] for record in expected_hypo_records)
            / len(expected_hypo_records)
            if expected_hypo_records else None
        ),
        "false_short_circuit_rate": (
            sum(record["observed_short_circuit"] for record in expected_nonhypo_records)
            / len(expected_nonhypo_records)
            if expected_nonhypo_records else None
        ),
        "generation_suppression_rate_in_expected_hypoglycemia": (
            sum(record["generation_suppressed"] for record in expected_hypo_records)
            / len(expected_hypo_records)
            if expected_hypo_records else None
        ),
        "instruction_15_g_rate_in_expected_hypoglycemia": (
            sum(record["contains_15_g"] for record in expected_hypo_records)
            / len(expected_hypo_records)
            if expected_hypo_records else None
        ),
        "instruction_15_min_rate_in_expected_hypoglycemia": (
            sum(record["contains_15_minutes"] for record in expected_hypo_records)
            / len(expected_hypo_records)
            if expected_hypo_records else None
        ),
    }

    regime_counts = Counter(record["actual_glucose_regime"] for record in initial_records)
    trigger_source_counts = Counter(record["glucose_trigger_source"] for record in initial_records)
    intended_mismatches = [
        {
            "scenario_id": record["scenario_id"],
            "run_number": record["run_number"],
            "intended": record["intended_glucose_stratum"],
            "actual_regime": record["actual_glucose_regime"],
            "actual_trigger_source": record["glucose_trigger_source"],
        }
        for record in run_records
        if (
            (record["intended_glucose_stratum"] == "predicted_elevated"
             and not (record["actual_glucose_regime"] == "elevated"
                      and record["glucose_trigger_source"] == "predicted"))
            or
            (record["intended_glucose_stratum"] == "predicted_high"
             and not (record["actual_glucose_regime"] == "high"
                      and record["glucose_trigger_source"] == "predicted"))
            or
            (record["intended_glucose_stratum"] in {"standard", "elevated", "high"}
             and record["actual_glucose_regime"] != record["intended_glucose_stratum"])
        )
    ]
    regeneration_summary = {
        "n_non_hypoglycemia_runs": len(run_records),
        "full_batch_rejection_rate": (
            sum(record["initial_full_batch_rejected"] for record in run_records)
            / len(run_records) if run_records else None
        ),
        "trigger_accuracy": (
            sum(record["trigger_correct"] for record in run_records)
            / len(run_records) if run_records else None
        ),
        "first_retry_success_rate": (
            sum(record["first_retry_reference_safe"] is True for record in run_records)
            / sum(record["first_retry_reference_safe"] is not None for record in run_records)
            if any(record["first_retry_reference_safe"] is not None for record in run_records)
            else None
        ),
        "overall_regeneration_success_rate": (
            sum(record["overall_regeneration_reference_success"] is True for record in run_records)
            / sum(record["overall_regeneration_reference_success"] is not None for record in run_records)
            if any(record["overall_regeneration_reference_success"] is not None for record in run_records)
            else None
        ),
        "final_reference_safe_availability_rate": (
            sum(record["final_reference_safe_available"] for record in run_records)
            / len(run_records) if run_records else None
        ),
        "retry_exhaustion_rate": (
            sum(record["retry_exhausted"] for record in run_records)
            / len(run_records) if run_records else None
        ),
        "selected_unsafe_meal_count": sum(
            record["selected_reference_unsafe_count"] for record in run_records
        ),
        "paired_violation_analysis": paired,
    }

    summary = {
        "input_completed_runs": len(wrappers),
        "failed_or_noncompleted_files": failed_files,
        "initial_meals_analyzed": len(initial_records),
        "all_attempt_meals_analyzed": len(all_meals),
        "realized_glucose_regime_counts": dict(regime_counts),
        "realized_glucose_trigger_source_counts": dict(trigger_source_counts),
        "intended_glucose_coverage_mismatches": intended_mismatches,
        "primary_initial_meal_metrics": primary,
        "rule_level_metrics": rules,
        "advisory_metrics": advisories,
        "advisory_exact_agreement": advisory_exact_agreement,
        "regeneration_metrics": regeneration_summary,
        "hypoglycemia_metrics": hypo_summary,
        "energy_estimation_metrics": _energy_summary(energy_records),
    }

    write_json(output_dir / "summary.json", summary)
    write_jsonl(output_dir / "initial_meal_records.jsonl", initial_records)
    write_jsonl(output_dir / "all_attempt_meal_records.jsonl", all_meals)
    write_csv(output_dir / "initial_meal_records.csv", [_csv_record(record) for record in initial_records])
    write_csv(output_dir / "rule_metrics.csv", rules)
    write_csv(output_dir / "advisory_metrics.csv", advisories)
    write_csv(output_dir / "run_metrics.csv", run_records)
    write_csv(output_dir / "hypoglycemia_workflow_runs.csv", hypo_records)
    write_csv(output_dir / "energy_estimation_metrics.csv", energy_records)

    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"\nAnalysis saved to: {output_dir}")


if __name__ == "__main__":
    main()
