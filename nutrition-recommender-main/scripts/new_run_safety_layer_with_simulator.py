"""Run the complete pipeline: generation, safety layer, and CarbMetSim simulation.

Extends scripts/new_run_safety_layer.py with an extra stage: after the safety
layer evaluates the three LLM-generated candidates, only the candidates with a
PASS verdict are sent to CarbMetSim for postprandial glucose simulation.
Rejected candidates are shown with their rejection reasons but are never
simulated (simulating a meal that will never be recommended wastes compute).

Run from nutrition-recommender/:

    python scripts/new_run_safety_layer_with_simulator.py \
        --iteration 2 \
        --patient data/sample_patient.json

Optional full JSON output:

    python scripts/new_run_safety_layer_with_simulator.py \
        --iteration 2 \
        --patient data/sample_patient.json \
        --show-raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.new_run_safety_layer import (
    build_glucose_context,
    generate_iter1,
    generate_iter2,
    pretty_json,
    print_attempt_history,
    print_energy,
    print_final_summary,
    print_glucose_context,
    print_patient_profile,
    print_retrieval,
    print_section,
    print_subsection,
    save_full_result,
    _SAMPLE_PATIENT,
)
from src.generation.meal_schema import Meal
from src.input.energy import estimate_energy
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config
from src.validation.simulator import log_comparison, simulate_glucose_impact


def print_metadata(result: dict) -> None:
    """Same content as new_run_safety_layer.print_metadata, renumbered to 8

    (section 7 is CarbMetSim simulation in this extended script).
    """
    metadata = result.get("metadata", {})
    print_section("8. TOTAL GENERATION METADATA")
    print(f"Iteration           : {result.get('iteration', 'n/a')}")
    print(f"Model               : {metadata.get('model', 'n/a')}")
    print(f"Total latency       : {metadata.get('latency_ms', 'n/a')} ms")
    print(f"Total tokens        : {metadata.get('tokens_total', 'n/a')}")
    print(f"Generation attempts : {metadata.get('generation_attempts', 'n/a')}")
    print(f"Run ID              : {result.get('run_id', 'n/a')}")


def print_simulation(patient: PatientProfile, passed_meals: list[Meal]) -> dict | None:
    """Simulate every PASS candidate with CarbMetSim; return the comparison record.

    Returns None when no candidate passed the safety layer (nothing to simulate).
    """
    print_section("7. CARBMETSIM SIMULATION (PASS candidates only)")

    if not passed_meals:
        print(
            "No candidate received a PASS verdict from the safety layer — "
            "simulation skipped. Rejected meals are never sent to CarbMetSim."
        )
        return None

    print(f"Candidates sent to simulation: {[meal.meal_id for meal in passed_meals]}")
    print("(Rejected candidates, if any, are excluded — see section 5 for their reasons.)\n")

    sim_results = []
    for meal in passed_meals:
        print_subsection(f"SIMULATING MEAL {meal.meal_id}: {meal.meal_name}")
        print("Running 10 seeds through CarbMetSim...")
        result = simulate_glucose_impact(patient, meal)
        sim_results.append(result)
        print(f"  Baseline glucose   : {result.baseline_glucose:.1f} mg/dL")
        print(f"  Peak glucose       : {result.peak_glucose:.1f} +/- {result.peak_glucose_sd:.1f} mg/dL")
        print(f"  Time to peak       : {result.time_to_peak:.0f} min")
        print(f"  Glucose at 60 min  : {result.glucose_at_60min:.1f} +/- {result.glucose_at_60min_sd:.1f} mg/dL")
        print(f"  Glucose at 120 min : {result.glucose_at_120min:.1f} +/- {result.glucose_at_120min_sd:.1f} mg/dL")
        print(f"  Incremental AUC    : {result.area_under_curve:.1f} +/- {result.area_under_curve_sd:.1f} mg/dL*min")
        print(f"  Returns to baseline: {result.returns_to_baseline} (rate={result.returns_to_baseline_rate:.0%})")

    comparison = log_comparison(patient, passed_meals, sim_results)

    print_subsection("SIMULATION COMPARISON")
    ranked = sorted(sim_results, key=lambda r: r.area_under_curve)
    for rank, result in enumerate(ranked, start=1):
        print(f"  {rank}. Meal {result.meal_id}: iAUC={result.area_under_curve:.1f} +/- {result.area_under_curve_sd:.1f}")

    print(f"\nLowest simulated glucose impact: Meal {comparison['best_meal_id']}")
    print(f"Ranking stable                 : {comparison['ranking_stable']}")
    print("\nPer-simulation details logged to logs/iter4_runs.jsonl")
    print("This comparison logged to      logs/iter4_comparisons.jsonl")

    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run LLM meal generation, deterministic safety checks, and CarbMetSim "
            "simulation of every PASS candidate, in one pipeline."
        )
    )
    parser.add_argument(
        "--patient",
        metavar="JSON_PATH",
        help="Path to patient JSON. Uses the built-in sample when omitted.",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        choices=[1, 2],
        default=1,
        help="1 = LLM only, 2 = LLM + RAG. Default: 1.",
    )
    parser.add_argument(
        "--max-regenerations",
        type=int,
        default=2,
        help="Maximum automatic regeneration batches after the original batch. Default: 2.",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Print the complete result JSON, including prompts and raw LLM outputs.",
    )
    args = parser.parse_args()

    if args.max_regenerations < 0:
        parser.error("--max-regenerations must be zero or greater.")

    if args.patient:
        patient_path = Path(args.patient)
        if not patient_path.exists():
            raise FileNotFoundError(f"Patient file not found: {patient_path}")
        with patient_path.open("r", encoding="utf-8") as file:
            patient = PatientProfile(**json.load(file))
    else:
        patient = _SAMPLE_PATIENT

    print_section("PIPELINE START")
    print(f"Iteration          : {args.iteration}")
    print(f"Mode               : {'LLM only' if args.iteration == 1 else 'LLM + RAG'}")
    print(f"Patient ID         : {patient.patient_id}")
    print(f"Maximum retries    : {args.max_regenerations}")
    print("Automatic behavior : regenerate only when all three candidates are rejected")
    print("Simulation policy  : only limit-sheet PASS candidates are sent to CarbMetSim")

    print_patient_profile(patient)

    print_section("GENERATION")
    print(f"Generating candidates — iteration {args.iteration}, patient {patient.patient_id}")
    print("Calling OpenAI...")

    result = (
        generate_iter1(patient, args.max_regenerations)
        if args.iteration == 1
        else generate_iter2(patient, args.max_regenerations)
    )

    if "glucose_context" not in result:
        raise KeyError("Pipeline output is missing glucose_context.")

    glucose = build_glucose_context(result)
    config = load_safety_config()
    energy_estimate = estimate_energy(patient, config.energy)
    result["energy_estimation"] = energy_estimate.as_dict()

    print_retrieval(result, args.iteration)
    print_glucose_context(glucose)
    print_energy(energy_estimate)
    print_attempt_history(result)
    print_final_summary(result)

    passed_meals = [Meal(**candidate) for candidate in result.get("candidates", [])]
    comparison = print_simulation(patient, passed_meals)
    if comparison is not None:
        result["simulation_comparison"] = comparison

    print_metadata(result)

    output_path = save_full_result(result, patient, args.iteration)
    print_section("9. SAVED FULL RUN DATA")
    print(f"Full result saved to: {output_path}")
    print(
        "The saved JSON contains the original candidates, every regenerated batch, "
        "full safety verdicts, prompts, raw LLM outputs, tokens, latency, and (when "
        "any candidate passed) the CarbMetSim comparison summary."
    )

    if args.show_raw:
        print_section("FULL RAW PIPELINE JSON")
        pretty_json(result)

    print_section("PIPELINE COMPLETED")
    print(
        "Generation, retrieval, safety evaluation, conditional regeneration, "
        "CarbMetSim simulation of PASS candidates, and result preservation completed."
    )


if __name__ == "__main__":
    main()
