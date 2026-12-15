"""Run the complete meal-recommendation pipeline with automatic safety recovery.

Supported modes:
- Iteration 1: LLM only
- Iteration 2: LLM + RAG

One command performs generation, deterministic safety evaluation, and automatic
regeneration only when all three candidates are rejected. Every generation
attempt is retained in the returned payload and saved to a JSON file.

Run from nutrition-recommender/:

    python scripts/new_run_safety_layer.py \
        --iteration 2 \
        --patient data/sample_patient.json

Optional full JSON output:

    python scripts/new_run_safety_layer.py \
        --iteration 2 \
        --patient data/sample_patient.json \
        --show-raw
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.meal_schema import Meal
from src.input.energy import EnergyEstimate, estimate_energy
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config
from src.validation.verdicts import GlucoseContext


SEP = "=" * 80
SMALL_SEP = "-" * 80


_SAMPLE_PATIENT = PatientProfile(
    patient_id="P001",
    age=52,
    gender="male",
    weight=90.0,
    height=175.0,
    diabetes_duration=7,
    smoking_years=0,
    conditions=["hypertension"],
    allergies=[],
    cgm_readings=[
        140, 142, 145, 148, 150,
        148, 146, 145, 144, 143,
        142, 141, 140, 140, 139,
        138, 137, 136, 135, 145,
    ],
    requested_meal_type="lunch",
    physical_activity_level="active",
)


def print_section(title: str) -> None:
    print(f"\n{SEP}")
    print(title)
    print(SEP)


def print_subsection(title: str) -> None:
    print(f"\n{SMALL_SEP}")
    print(title)
    print(SMALL_SEP)


def model_to_dict(value: Any) -> Any:
    from src.evaluation.io_utils import model_to_dict as serialize

    return serialize(value)


def pretty_json(value: Any) -> None:
    print(
        json.dumps(
            model_to_dict(value),
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


def generate_iter1(
    patient: PatientProfile,
    max_regenerations: int,
) -> dict:
    from src.pipeline import recommend_meal_iter1_safe

    return recommend_meal_iter1_safe(
        patient,
        max_regenerations=max_regenerations,
    )


def generate_iter2(
    patient: PatientProfile,
    max_regenerations: int,
) -> dict:
    from src.config import load_settings
    from src.rag.vector_store import initialize_resources
    from src.rag.recommend import recommend_meal_iter2_safe

    settings = load_settings()
    safety = load_safety_config()
    resources = {"collection": None, "embedder": None, "reranker": None}
    if not (safety.policy.hypo_short_circuits
            and patient.current_glucose <= safety.glucose_aware.hypo_threshold):
        print_section("RAG COMPONENT INITIALIZATION")
        print(f"Embedding model : {settings['embedding']['model_name']}")
        print(f"Reranker        : {settings['reranker']['model']}")
        print(f"Vector store    : {settings['vector_store']['persist_dir']}")
        resources = initialize_resources(settings)
    return recommend_meal_iter2_safe(
        patient, **resources, max_regenerations=max_regenerations,
    )


def print_patient_profile(patient: PatientProfile) -> None:
    print_section("1. PATIENT PROFILE")
    print(f"Patient ID        : {patient.patient_id}")
    print(f"Age               : {patient.age}")
    print(f"Gender            : {patient.gender}")
    print(f"Weight            : {patient.weight} kg")
    print(f"Height            : {patient.height} cm")

    bmi = getattr(patient, "bmi", None)
    if bmi is not None:
        print(f"BMI               : {bmi:.2f}")

    print(
        f"Diabetes duration : "
        f"{getattr(patient, 'diabetes_duration', 'n/a')} years"
    )
    print(f"Smoking years     : {getattr(patient, 'smoking_years', 'n/a')}")
    print(
        f"Activity level    : "
        f"{getattr(patient, 'physical_activity_level', 'n/a')}"
    )
    print(f"Conditions        : {patient.conditions}")
    print(f"Allergies         : {getattr(patient, 'allergies', [])}")
    print(f"Requested meal    : {patient.requested_meal_type}")

    readings = patient.cgm_readings
    print_subsection("CGM READINGS")
    print(f"Number of readings: {len(readings)}")

    for index, reading in enumerate(readings):
        relative = index - len(readings) + 1
        label = "t-0" if relative == 0 else f"t{relative}"
        print(f"  {index + 1:02d}. {label:>4} = {float(reading):.2f} mg/dL")

    print(f"\nOldest reading : {float(readings[0]):.2f} mg/dL")
    print(f"Latest reading : {float(readings[-1]):.2f} mg/dL")
    print(f"Minimum        : {min(readings):.2f} mg/dL")
    print(f"Maximum        : {max(readings):.2f} mg/dL")
    print(
        f"Net change     : "
        f"{float(readings[-1]) - float(readings[0]):+.2f} mg/dL"
    )


def print_retrieval(result: dict, iteration: int) -> None:
    print_section("2. RAG RETRIEVAL")

    if iteration == 1:
        print("RAG was not used because this is Iteration 1.")
        return

    retrieval = result.get("retrieval") or {}
    print(f"Query   : {retrieval.get('query_text', 'Not returned')}")
    print(f"Domains : {retrieval.get('active_domains', [])}")
    print(f"Signals : {retrieval.get('signals_used', {})}")

    chunks = retrieval.get("chunks", [])
    print_subsection("RETRIEVED CHUNKS")

    if not chunks:
        print("No retrieved chunks were returned.")
        return

    print(f"Number of chunks: {len(chunks)}")
    for rank, chunk in enumerate(chunks, start=1):
        print(
            f"  {rank}. domain={chunk.get('domain', 'unknown')}"
            f" | score={chunk.get('rerank_score', 'n/a')}"
            f" | recommendation_id={chunk.get('recommendation_id') or 'prose'}"
            f" | chunk_id={chunk.get('chunk_id', 'unknown')}"
        )


def build_glucose_context(result: dict) -> GlucoseContext:
    raw = result["glucose_context"]
    return GlucoseContext(
        current=raw["current"],
        predicted_30=raw["predicted_30"],
        predicted_60=raw["predicted_60"],
        predicted_90=raw["predicted_90"],
        trend=raw["trend"],
    )


def print_glucose_context(glucose: GlucoseContext) -> None:
    print_section("3. GLUCOSE CONTEXT")
    print(f"Current glucose     : {glucose.current:.2f} mg/dL")
    print(f"Predicted at 30 min : {glucose.predicted_30:.2f} mg/dL")
    print(f"Predicted at 60 min : {glucose.predicted_60:.2f} mg/dL")
    print(f"Predicted at 90 min : {glucose.predicted_90:.2f} mg/dL")
    print(f"Maximum glucose     : {glucose.max_glucose:.2f} mg/dL")
    print(f"Trend               : {glucose.trend}")


def print_energy(estimate: EnergyEstimate) -> None:
    print_section("4. DAILY ENERGY ESTIMATION")
    print("Method              : Mifflin-St Jeor RMR × activity factor")
    print(f"Estimated RMR       : {estimate.rmr_kcal_day:.2f} kcal/day")
    print(f"Activity category   : {estimate.activity_level}")
    print(f"Activity factor     : {estimate.activity_factor:.2f}")
    print(f"Estimated total need: {estimate.total_energy_kcal_day:.2f} kcal/day")


def print_one_meal(meal: Meal) -> None:
    nutrition = meal.nutrition
    print_subsection(f"MEAL {meal.meal_id}: {meal.meal_name}")
    print(f"Description: {meal.meal_description}")
    print(f"Meal type  : {meal.meal_type}")
    print("\nComponents:")

    for number, component in enumerate(meal.components, start=1):
        print(f"  {number}. {component.name} — {component.quantity}")
        print(
            f"     Calories={component.calories} kcal"
            f" | Carbs={component.carbs} g"
            f" | Protein={component.protein} g"
            f" | Fat={component.fat} g"
            f" | Fiber={component.fiber} g"
            f" | Sodium={component.sodium} mg"
            f" | GI={component.gi_category}"
        )

    print("\nNutrition totals:")
    print(f"  Calories      : {nutrition.total_calories} kcal")
    print(f"  Carbohydrates : {nutrition.total_carbs} g")
    print(f"  Protein       : {nutrition.total_protein} g")
    print(f"  Fat           : {nutrition.total_fat} g")
    print(f"  Fiber         : {nutrition.total_fiber} g")
    print(f"  Sodium        : {nutrition.total_sodium} mg")
    print(f"  Saturated fat : {nutrition.total_saturated_fat} g")
    print(f"  Added sugar   : {nutrition.total_added_sugar} g")
    print(f"\nExplanation:\n  {meal.explanation}")


def print_attempt_verdicts(attempt: dict, meals: list[Meal]) -> None:
    verdicts = attempt.get("verdicts", [])
    names = {meal.meal_id: meal.meal_name for meal in meals}

    print_subsection("SAFETY AND LIMIT-SHEET VERDICTS")

    for candidate in verdicts:
        meal_id = candidate.get("meal_id", "?")
        status = str(candidate.get("verdict", "unknown")).upper()
        print(f"\nMeal {meal_id}: {names.get(meal_id, 'Unknown meal')} -> {status}")

        violations = candidate.get("violations", [])
        if not violations:
            print("  No safety or limit-sheet violations.")
        else:
            for violation in violations:
                detail_parts = []
                if violation.get("nutrient"):
                    detail_parts.append(f"nutrient={violation['nutrient']}")
                if violation.get("actual") is not None:
                    detail_parts.append(f"actual={violation['actual']}")
                if violation.get("limit") is not None:
                    detail_parts.append(f"limit={violation['limit']}")
                details = f" ({', '.join(detail_parts)})" if detail_parts else ""
                print(
                    f"  - [{violation.get('gate')}/{violation.get('rule')}] "
                    f"{violation.get('message')}{details}"
                )

        advisory = candidate.get("sodium_advisory")
        if advisory:
            print(f"  Sodium advisory: {advisory.get('meal_sodium_mg')} mg this meal")
            for recommendation in advisory.get("recommendations", []):
                ideal = recommendation.get("ideal_mg_day")
                ideal_text = f", ideal={ideal} mg/day" if ideal is not None else ""
                print(
                    f"    * {recommendation.get('condition')}: "
                    f"upper={recommendation.get('upper_mg_day')} mg/day{ideal_text}"
                )

        fiber_advisory = candidate.get("fiber_advisory")
        if fiber_advisory:
            print(f"  Fiber advisory: {fiber_advisory}")

        protein_advisory = candidate.get("protein_advisory")
        if protein_advisory:
            print(f"  Protein advisory: {protein_advisory}")

        fat_advisory = candidate.get("fat_advisory")
        if fat_advisory:
            print(f"  Fat advisory: {fat_advisory}")

        pregnancy_carb_advisory = candidate.get("pregnancy_carb_advisory")
        if pregnancy_carb_advisory:
            print(f"  Pregnancy carbohydrate advisory: {pregnancy_carb_advisory}")

    survivor_ids = attempt.get("survivor_ids", [])
    print(f"\nSurvivors in this attempt: {survivor_ids}")


def print_attempt_history(result: dict) -> None:
    safety = result.get("safety") or {}
    history = safety.get("attempt_history", [])

    print_section("5. GENERATION ATTEMPT HISTORY")

    if safety.get("hypo"):
        print("HYPOGLYCEMIA SHORT-CIRCUIT")
        print(safety.get("instruction") or safety.get("message"))
        return

    if not history:
        print("No generation attempts were returned.")
        return

    for index, attempt in enumerate(history):
        number = attempt.get("attempt_number", index + 1)
        attempt_type = attempt.get("attempt_type", "generation")
        label = "ORIGINAL CANDIDATES" if number == 1 else "REGENERATED CANDIDATES"

        print_section(f"ATTEMPT {number} — {label}")
        print(f"Attempt type : {attempt_type}")
        print(f"Model        : {attempt.get('model', 'n/a')}")
        print(f"Latency      : {attempt.get('latency_ms', 'n/a')} ms")
        print(f"Tokens       : {attempt.get('tokens', {})}")

        meals = [Meal(**candidate) for candidate in attempt.get("candidates", [])]
        print(f"Candidates   : {len(meals)}")

        for meal in meals:
            print_one_meal(meal)

        print_attempt_verdicts(attempt, meals)

        survivor_ids = attempt.get("survivor_ids", [])
        is_last_attempt = index == len(history) - 1

        if not survivor_ids and not is_last_attempt:
            print_subsection("AUTOMATIC SAFETY REGENERATION")
            print(
                "All three candidates were rejected. "
                "A new batch was generated automatically using the rejection reasons."
            )
        elif survivor_ids:
            print_subsection("ATTEMPT OUTCOME")
            print(
                "At least one candidate passed. "
                "No further regeneration was required."
            )


def print_final_summary(result: dict) -> None:
    safety = result.get("safety") or {}
    selected = [Meal(**candidate) for candidate in result.get("candidates", [])]

    print_section("6. FINAL RESULT")
    print(f"Status              : {result.get('status', safety.get('status', 'n/a'))}")
    print(f"Generation attempts : {safety.get('generation_attempts', 0)}")
    print(f"Safe candidates     : {len(selected)}")
    print(f"Selected meal IDs   : {safety.get('selected_meal_ids', [])}")

    if safety.get("message"):
        print(f"Message             : {safety['message']}")

    if selected:
        print("\nFinal safe meal candidates:")
        for meal in selected:
            print(
                f"  - Meal {meal.meal_id}: {meal.meal_name}"
                f" | carbs={meal.nutrition.total_carbs} g"
                f" | protein={meal.nutrition.total_protein} g"
                f" | fiber={meal.nutrition.total_fiber} g"
                f" | sodium={meal.nutrition.total_sodium} mg"
            )
    elif not safety.get("hypo"):
        print("\nNo candidate satisfied every mandatory safety requirement.")


def print_metadata(result: dict) -> None:
    metadata = result.get("metadata", {})
    print_section("7. TOTAL GENERATION METADATA")
    print(f"Iteration           : {result.get('iteration', 'n/a')}")
    print(f"Model               : {metadata.get('model', 'n/a')}")
    print(f"Total latency       : {metadata.get('latency_ms', 'n/a')} ms")
    print(f"Total tokens        : {metadata.get('tokens_total', 'n/a')}")
    print(f"Generation attempts : {metadata.get('generation_attempts', 'n/a')}")
    print(f"Run ID              : {result.get('run_id', 'n/a')}")


def save_full_result(
    result: dict,
    patient: PatientProfile,
    iteration: int,
) -> Path:
    output_dir = Path("results") / "safety_runs"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_patient_id = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in patient.patient_id
    )
    output_path = output_dir / (
        f"{safe_patient_id}_iteration{iteration}_{timestamp}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            model_to_dict(result),
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run LLM meal generation with deterministic safety checks and "
            "automatic regeneration only when all three candidates are rejected."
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
        help=(
            "Maximum automatic regeneration batches after the original batch. "
            "Default: 2."
        ),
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
    print(
        "Automatic behavior : regenerate only when all three candidates "
        "are rejected"
    )

    print_patient_profile(patient)

    print_section("GENERATION")
    print(
        f"Generating candidates — iteration {args.iteration}, "
        f"patient {patient.patient_id}"
    )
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
    print_metadata(result)

    output_path = save_full_result(result, patient, args.iteration)
    print_section("8. SAVED FULL RUN DATA")
    print(f"Full result saved to: {output_path}")
    print(
        "The saved JSON contains the original candidates, every regenerated "
        "batch, full verdicts, prompts, raw LLM outputs, tokens, and latency."
    )

    if args.show_raw:
        print_section("FULL RAW PIPELINE JSON")
        pretty_json(result)

    print_section("PIPELINE COMPLETED")
    print(
        "Generation, retrieval, safety evaluation, conditional regeneration, "
        "and result preservation completed."
    )


if __name__ == "__main__":
    main()
