"""
Full Iteration 2 pipeline (RAG + LLM) for the sample patient (P001).

Runs retrieve → format guidelines → build prompt → GPT → 3 meals.
Appends one record to logs/iter2_runs.jsonl.

Run from nutrition-recommender/:
    python scripts/run_recommend_iter2.py

Run with a custom patient JSON file:
    python scripts/run_recommend_iter2.py --patient path/to/patient.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile
from src.rag.vector_store import initialize_resources
from src.pipeline import recommend_meal_iter2

# ── Same sample patient as Iteration 1 ──────────────────────────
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
    cgm_readings=[140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                  142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
    requested_meal_type="lunch",
)

SEP = "=" * 65


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Iteration 2 (LLM + RAG) for a patient.")
    parser.add_argument(
        "--patient",
        metavar="JSON_PATH",
        help="Path to a patient JSON file. Uses built-in sample patient (P001) if omitted.",
    )
    args = parser.parse_args()

    if args.patient:
        with open(args.patient) as f:
            patient = PatientProfile(**json.load(f))
    else:
        patient = _SAMPLE_PATIENT

    print(f"\n{SEP}")
    print("Loading RAG components… (BGE models download on first run only)")
    print(SEP)

    resources = initialize_resources()

    print(f"\n{SEP}")
    print(f"Running Iteration 2 pipeline for patient: {patient.patient_id}")
    print(SEP)
    print("  Steps: validate → LSTM glucose → retrieve (RAG) → prompt → GPT → parse")
    print("  Calling OpenAI… (10-30 seconds)\n")

    result = recommend_meal_iter2(patient, **resources)

    # ── Retrieval summary ────────────────────────────────────────
    print(f"\n{SEP}")
    print("RETRIEVAL RESULTS")
    print(SEP)
    print(f"  Query     : {result['retrieval']['query_text']}")
    print(f"  Domains   : {result['retrieval']['active_domains']}")
    print(f"  Signals   : {result['retrieval']['signals_used']}")
    print(f"\n  {'RANK':<5} {'SCORE':>7}  {'DOMAIN':<15} {'REC ID'}")
    print(f"  {'-'*4:<5} {'-'*7:>7}  {'-'*15:<15} {'-'*20}")
    for i, c in enumerate(result["retrieval"]["chunks"], 1):
        rec_id = c["recommendation_id"] or "prose"
        score  = f"{c['rerank_score']:+.3f}" if c["rerank_score"] is not None else "  n/a"
        print(f"  {i:<5} {score:>7}  {c['domain']:<15} {rec_id}")

    # ── Glucose context ──────────────────────────────────────────
    g = result["glucose_context"]
    print(f"\n{SEP}")
    print("GLUCOSE CONTEXT")
    print(SEP)
    print(f"  Current  : {g['current']} mg/dL")
    print(f"  t+30 min : {g['predicted_30']:.1f} mg/dL")
    print(f"  t+60 min : {g['predicted_60']:.1f} mg/dL")
    print(f"  t+90 min : {g['predicted_90']:.1f} mg/dL")
    print(f"  Trend    : {g['trend']}")

    # ── Meal candidates ──────────────────────────────────────────
    print(f"\n{SEP}")
    print("MEAL CANDIDATES (Iteration 2 — LLM + RAG)")
    print(SEP)
    for meal in result["candidates"]:
        n = meal["nutrition"]
        print(f"\n  Meal {meal['meal_id']}: {meal['meal_name']}")
        print(f"  {meal['meal_description']}")
        print(f"  Calories : {n['total_calories']} kcal")
        print(f"  Carbs    : {n['total_carbs']} g")
        print(f"  Protein  : {n['total_protein']} g")
        print(f"  Fat      : {n['total_fat']} g")
        print(f"  Fiber    : {n['total_fiber']} g")
        print(f"  Sodium   : {n['total_sodium']} mg")
        print(f"  Why      : {meal['explanation'][:200]}…")

    # ── Metadata ─────────────────────────────────────────────────
    m = result["metadata"]
    print(f"\n{SEP}")
    print("METADATA")
    print(SEP)
    print(f"  Model    : {m['model']}")
    print(f"  Latency  : {m['latency_ms']} ms")
    print(f"  Tokens   : {m['tokens_total']}")
    print(f"  Run ID   : {result['run_id']}")
    print(f"  Log      : logs/iter2_runs.jsonl\n")

    # ── Full JSON (optional) ──────────────────────────────────────
    import json as _json
    print(f"{SEP}")
    print("FULL JSON OUTPUT")
    print(SEP)
    print(_json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
