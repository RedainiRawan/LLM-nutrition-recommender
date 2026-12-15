"""CLI entry point: generate 3 LLM meal candidates, then run each through CarbMetSim.

Ties Iteration 1 (LLM meal generation) to Iteration 4 (glucose simulation) so
you can see the actual link end to end: calls the OpenAI API (real cost), then
runs simulate_glucose_impact() for every candidate regardless of limit-sheet
status, and prints a comparison table.

Run from the project root (nutrition-recommender/):
    python scripts/simulate_candidates.py
    python scripts/simulate_candidates.py --patient path/to/patient.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile
from src.pipeline import recommend_meal_iter1
from src.validation.simulator import log_comparison, simulate_glucose_impact

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_SAMPLE_PATIENT = PatientProfile(
    patient_id="P001",
    age=52,
    gender="male",
    weight=90.0,
    height=175.0,
    diabetes_duration=7,
    smoking_years=0,
    conditions=["hypertension"],
    cgm_readings=[140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                  142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
    requested_meal_type="lunch",
    physical_activity_level="active",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate meal candidates via the LLM, then simulate each with CarbMetSim."
    )
    parser.add_argument(
        "--patient",
        metavar="JSON_PATH",
        help="Path to a patient JSON file. Uses the built-in sample patient if omitted.",
    )
    args = parser.parse_args()

    if args.patient:
        with open(args.patient) as f:
            patient = PatientProfile(**json.load(f))
    else:
        patient = _SAMPLE_PATIENT

    print(f"Generating 3 meal candidates for patient {patient.patient_id}...")
    result = recommend_meal_iter1(patient)
    candidates = [Meal(**c) for c in result["candidates"]]

    print(f"\n{'Meal':<6}{'Name':<45}{'Baseline':>10}{'Peak':>14}{'iAUC':>16}{'t_peak':>8}")
    print("-" * 99)

    sim_results = []
    for meal in candidates:
        sim = simulate_glucose_impact(patient, meal)
        sim_results.append(sim)
        name = meal.meal_name[:43]
        print(
            f"{meal.meal_id:<6}{name:<45}{sim.baseline_glucose:>10.1f}"
            f"{sim.peak_glucose:>8.1f}+-{sim.peak_glucose_sd:<4.1f}"
            f"{sim.area_under_curve:>10.1f}+-{sim.area_under_curve_sd:<4.1f}"
            f"{sim.time_to_peak:>8.0f}"
        )

    comparison = log_comparison(patient, candidates, sim_results)
    print(f"\nLowest glucose impact: meal {comparison['best_meal_id']}")
    print(f"Ranking stable: {comparison['ranking_stable']}")
    print("\nPer-simulation details: logs/iter4_runs.jsonl")
    print("Comparison summary:      logs/iter4_comparisons.jsonl")


if __name__ == "__main__":
    main()
