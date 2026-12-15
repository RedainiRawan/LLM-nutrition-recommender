"""Sensitivity analysis using the saved initial meals and alternative rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.io_utils import read_json, write_csv, write_json
from src.evaluation.metrics import classification_metrics
from src.evaluation.reference_evaluator import (
    ReferenceSafetyEvaluator,
    copy_with_rule_changes,
    load_reference_rules,
)


DEFAULT_INPUT = ROOT / "results/safety_evaluation/raw"
DEFAULT_OUTPUT = ROOT / "results/safety_evaluation/sensitivity"


def build_variants(base: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nonpreg = base["carbohydrate"]["non_pregnant_main_meal_g"]
    preg = base["carbohydrate"]["pregnancy_energy_ratio"]
    snack = base["carbohydrate"]["snack_g"]
    return {
        "baseline": base,
        "nonpreg_minus_5g": copy_with_rule_changes(base, {
            "carbohydrate.non_pregnant_main_meal_g.standard": nonpreg["standard"] - 5,
            "carbohydrate.non_pregnant_main_meal_g.elevated": nonpreg["elevated"] - 5,
            "carbohydrate.non_pregnant_main_meal_g.high": nonpreg["high"] - 5,
        }),
        "nonpreg_plus_5g": copy_with_rule_changes(base, {
            "carbohydrate.non_pregnant_main_meal_g.standard": nonpreg["standard"] + 5,
            "carbohydrate.non_pregnant_main_meal_g.elevated": nonpreg["elevated"] + 5,
            "carbohydrate.non_pregnant_main_meal_g.high": nonpreg["high"] + 5,
        }),
        "pregnancy_minus_5pp": copy_with_rule_changes(base, {
            "carbohydrate.pregnancy_energy_ratio.standard": preg["standard"] - 0.05,
            "carbohydrate.pregnancy_energy_ratio.elevated": preg["elevated"] - 0.05,
            "carbohydrate.pregnancy_energy_ratio.high": preg["high"] - 0.05,
        }),
        "pregnancy_plus_5pp": copy_with_rule_changes(base, {
            "carbohydrate.pregnancy_energy_ratio.standard": preg["standard"] + 0.05,
            "carbohydrate.pregnancy_energy_ratio.elevated": preg["elevated"] + 0.05,
            "carbohydrate.pregnancy_energy_ratio.high": preg["high"] + 0.05,
        }),
        "snack_minus_5g": copy_with_rule_changes(base, {
            "carbohydrate.snack_g.non_pregnant": snack["non_pregnant"] - 5,
            "carbohydrate.snack_g.pregnant": snack["pregnant"] - 5,
        }),
        "snack_plus_5g": copy_with_rule_changes(base, {
            "carbohydrate.snack_g.non_pregnant": snack["non_pregnant"] + 5,
            "carbohydrate.snack_g.pregnant": snack["pregnant"] + 5,
        }),
        "predicted_elevated_155": copy_with_rule_changes(base, {
            "glucose_regimes.elevated.max_ge_mg_dl": 155.0,
        }),
        "predicted_elevated_165": copy_with_rule_changes(base, {
            "glucose_regimes.elevated.max_ge_mg_dl": 165.0,
        }),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--rules",
        default=str(ROOT / "config/evaluation/reference_safety_rules.json"),
    )
    args = parser.parse_args()

    wrappers: list[dict[str, Any]] = []
    for path in sorted(Path(args.input).glob("*.json")):
        wrapper = read_json(path)
        if wrapper.get("record_type") == "completed_run":
            wrappers.append(wrapper)

    base_rules = load_reference_rules(args.rules)
    results: list[dict[str, Any]] = []
    for name, rule_set in build_variants(base_rules).items():
        evaluator = ReferenceSafetyEvaluator(rule_set)
        records: list[dict[str, str]] = []
        for wrapper in wrappers:
            result = wrapper["pipeline_result"]
            safety = result.get("safety") or {}
            if safety.get("hypo"):
                continue
            history = safety.get("attempt_history") or []
            if not history:
                continue
            attempt = history[0]
            production = {
                str(item.get("meal_id")): item
                for item in attempt.get("verdicts") or []
            }
            patient = wrapper["patient"]
            glucose = result["glucose_context"]
            daily = evaluator.estimate_daily_calories(patient)
            for meal in attempt.get("candidates") or []:
                reference = evaluator.evaluate_meal(
                    patient, glucose, meal, daily_calories=daily
                )
                prod = production.get(str(meal.get("meal_id")), {})
                records.append({
                    "reference_verdict": reference["reference_verdict"],
                    "production_verdict": prod.get("verdict", "missing"),
                })
        metrics = classification_metrics(records)
        results.append({"variant": name, **metrics})

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "sensitivity_summary.json", results)
    write_csv(output / "sensitivity_summary.csv", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
