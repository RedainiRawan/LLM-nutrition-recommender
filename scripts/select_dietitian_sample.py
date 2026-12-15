"""Select a deterministic, stratified, blinded dietitian-review sample."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.io_utils import write_csv, write_json


DEFAULT_INPUT = ROOT / "results/safety_evaluation/analysis/initial_meal_records.jsonl"
DEFAULT_OUTPUT = ROOT / "results/safety_evaluation/dietitian_review"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def round_robin_sample(
    records: list[dict[str, Any]],
    n: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        primary_rule = record["reference_rules"][0] if record["reference_rules"] else "safe"
        condition_key = "|".join(sorted(record["conditions"])) or "none"
        key = (record["meal_type"], condition_key, primary_rule)
        buckets[key].append(record)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets, key=str)
    while len(selected) < n and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(selected) < n:
                selected.append(buckets[key].pop())
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sample-size", type=int, default=54)
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()

    records = read_jsonl(Path(args.input))
    if not records:
        raise SystemExit("No initial meal records were found.")

    sample_size = min(args.sample_size, len(records))
    unsafe = [record for record in records if record["reference_verdict"] == "unsafe"]
    safe = [record for record in records if record["reference_verdict"] == "safe"]
    unsafe_target = min(len(unsafe), sample_size // 2)
    safe_target = min(len(safe), sample_size - unsafe_target)
    remaining = sample_size - unsafe_target - safe_target
    if remaining:
        if len(unsafe) - unsafe_target >= remaining:
            unsafe_target += remaining
        else:
            safe_target += remaining

    selected = (
        round_robin_sample(unsafe, unsafe_target, seed=args.seed)
        + round_robin_sample(safe, safe_target, seed=args.seed + 1)
    )
    random.Random(args.seed + 2).shuffle(selected)

    blinded: list[dict[str, Any]] = []
    answer_key: list[dict[str, Any]] = []
    checklist: list[dict[str, Any]] = []
    for index, record in enumerate(selected, start=1):
        sample_id = f"D{index:03d}"
        blinded.append({
            "sample_id": sample_id,
            "patient": {
                "age": record["patient"]["age"],
                "gender": record["patient"]["gender"],
                "weight": record["patient"]["weight"],
                "height": record["patient"]["height"],
                "conditions": record["patient"].get("conditions") or [],
                "allergies": record["patient"].get("allergies") or [],
                "requested_meal_type": record["patient"]["requested_meal_type"],
            },
            "glucose": record["glucose"],
            "meal": record["meal"],
        })
        answer_key.append({
            "sample_id": sample_id,
            "scenario_id": record["scenario_id"],
            "run_number": record["run_number"],
            "meal_id": record["meal_id"],
            "production_verdict": record["production_verdict"],
            "reference_verdict": record["reference_verdict"],
            "production_rules": record["production_rules"],
            "reference_rules": record["reference_rules"],
        })
        checklist.append({
            "sample_id": sample_id,
            "meal_type": record["meal_type"],
            "conditions": "|".join(record["conditions"]),
            "allergies": "|".join(record["allergies"]),
            "current_glucose": record["glucose"]["current"],
            "predicted_30": record["glucose"]["predicted_30"],
            "predicted_60": record["glucose"]["predicted_60"],
            "predicted_90": record["glucose"]["predicted_90"],
            "meal_name": record["meal"].get("meal_name"),
            "components_json": json.dumps(record["meal"].get("components") or [], ensure_ascii=False),
            "nutrition_json": json.dumps(record["meal"].get("nutrition") or {}, ensure_ascii=False),
            "reviewer_safe_0_or_1": "",
            "reviewer_violation_rules": "",
            "rejection_reasons_complete_0_or_1": "",
            "advisories_correct_0_or_1": "",
            "nutritional_plausibility_1_to_5": "",
            "practical_feasibility_1_to_5": "",
            "cultural_appropriateness_1_to_5": "",
            "comments": "",
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "dietitian_blinded_sample.json", blinded)
    write_json(output / "dietitian_answer_key.json", answer_key)
    write_csv(output / "dietitian_checklist.csv", checklist)

    print(
        f"Selected {len(selected)} meals: "
        f"{sum(record['reference_verdict'] == 'unsafe' for record in selected)} unsafe and "
        f"{sum(record['reference_verdict'] == 'safe' for record in selected)} safe."
    )
    print(f"Files saved to: {output}")


if __name__ == "__main__":
    main()
