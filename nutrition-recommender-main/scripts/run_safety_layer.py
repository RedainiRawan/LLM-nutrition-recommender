"""
Run the Layer-1 safety/limit-sheet gate against REAL LLM-generated candidates
(Iteration 1: LLM-only, or Iteration 2: LLM+RAG) — not synthetic fixtures.

Steps: generate 3 candidates via the requested iteration -> rebuild them as
Meal objects -> estimate daily calories (Mifflin-St Jeor) -> run every gate
(glucose-aware carbs, pregnancy/CKD/sodium-advisory, fiber/sat-fat) -> print
each candidate's verdict, violations, and sodium advisory.

Run from nutrition-recommender/:
    python scripts/run_safety_layer.py
    python scripts/run_safety_layer.py --iteration 2
    python scripts/run_safety_layer.py --patient path\\to\\p.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile
from src.input.energy import estimate_daily_calories
from src.generation.meal_schema import Meal
from src.validation.verdicts import GlucoseContext
from src.validation.safety_config import load_safety_config
from src.validation.gate_runner import run_safety_and_limits


SEP = "=" * 65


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
        140,
        142,
        145,
        148,
        150,
        148,
        146,
        145,
        144,
        143,
        142,
        141,
        140,
        140,
        139,
        138,
        137,
        136,
        135,
        145,
    ],
    requested_meal_type="lunch",
    physical_activity_level="moderately_active",
)


def _generate_iter1(patient: PatientProfile) -> dict:
    from src.pipeline import recommend_meal_iter1

    return recommend_meal_iter1(patient)


def _generate_iter2(patient: PatientProfile) -> dict:
    from src.rag.embedder import Embedder
    from src.rag.reranker import Reranker
    from src.rag.vector_store import get_collection
    from src.pipeline import recommend_meal_iter2

    print("Loading RAG components... (BGE models download on first run only)")

    emb = Embedder()
    rer = Reranker()
    col = get_collection()

    return recommend_meal_iter2(
        patient,
        collection=col,
        embedder=emb,
        reranker=rer,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate real LLM candidates and run them through "
            "the Layer-1 safety gate."
        )
    )

    parser.add_argument(
        "--patient",
        metavar="JSON_PATH",
        help=(
            "Path to a patient JSON file. Uses built-in sample "
            "patient if omitted."
        ),
    )

    parser.add_argument(
        "--iteration",
        type=int,
        choices=[1, 2],
        default=1,
        help="1 = LLM only, 2 = LLM + RAG (default: 1)",
    )

    args = parser.parse_args()

    if args.patient:
        with open(args.patient, encoding="utf-8") as file:
            patient = PatientProfile(**json.load(file))
    else:
        patient = _SAMPLE_PATIENT

    print(f"\n{SEP}")
    print(
        f"Generating candidates — iteration {args.iteration}, "
        f"patient {patient.patient_id}"
    )
    print("Calling OpenAI... (10-30 seconds)")
    print(SEP)

    if args.iteration == 1:
        result = _generate_iter1(patient)
    else:
        result = _generate_iter2(patient)

    meals = [
        Meal(**candidate)
        for candidate in result["candidates"]
    ]

    g = result["glucose_context"]

    glucose = GlucoseContext(
        current=g["current"],
        predicted_30=g["predicted_30"],
        predicted_60=g["predicted_60"],
        predicted_90=g["predicted_90"],
        trend=g["trend"],
    )

    config = load_safety_config()

    daily_calories = estimate_daily_calories(
        patient,
        config.energy,
    )

    safety_result = run_safety_and_limits(
        patient,
        meals,
        glucose,
        daily_calories,
        config,
    )

    print(f"\n{SEP}")
    print("GLUCOSE CONTEXT")
    print(SEP)

    print(
        f"  Current: {glucose.current} mg/dL"
        f"  |  Max (incl. predicted): {glucose.max_glucose} mg/dL"
        f"  |  Trend: {glucose.trend}"
    )

    if safety_result.hypo:
        print(f"\n{SEP}")
        print("HYPO SHORT-CIRCUIT")
        print(SEP)
        print(f"  {safety_result.instruction}")
        return

    print(f"\n{SEP}")
    print(
        "SAFETY LAYER VERDICTS  "
        f"(daily_calories={daily_calories:.0f} kcal, "
        f"meal={patient.requested_meal_type})"
    )
    print(SEP)

    for meal, cv in zip(
        meals,
        safety_result.verdicts,
    ):
        print(
            f"\n  Meal {cv.meal_id}: "
            f"{meal.meal_name}  ->  "
            f"{cv.verdict.value.upper()}"
        )

        if cv.violations:
            for violation in cv.violations:
                if violation.nutrient:
                    detail = (
                        f" ({violation.nutrient}: "
                        f"actual={violation.actual}, "
                        f"limit={violation.limit})"
                    )
                else:
                    detail = ""

                print(
                    f"    - [{violation.gate}/{violation.rule}] "
                    f"{violation.message}{detail}"
                )
        else:
            print("    (no violations)")

        if cv.sodium_advisory:
            print(
                f"    Sodium advisory: "
                f"{cv.sodium_advisory.meal_sodium_mg}mg this meal"
            )

            for recommendation in cv.sodium_advisory.recommendations:
                if recommendation.ideal_mg_day is not None:
                    ideal = (
                        f"{recommendation.ideal_mg_day}"
                        f"mg/day ideal, "
                    )
                else:
                    ideal = ""

                print(
                    f"      * {recommendation.condition}: "
                    f"{ideal}"
                    f"{recommendation.upper_mg_day}"
                    f"mg/day upper limit"
                )

    survivor_ids = [
        meal.meal_id
        for meal in safety_result.survivors
    ]

    print(f"\n{SEP}")
    print(f"SURVIVORS: {survivor_ids}")
    print(SEP)


if __name__ == "__main__":
    main()
