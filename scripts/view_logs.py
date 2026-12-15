"""
View and compare iteration logs in a readable format.

Usage (from nutrition-recommender/):
    python scripts/view_logs.py              # show latest record from each log
    python scripts/view_logs.py --iter 1     # all iter1 records
    python scripts/view_logs.py --iter 2     # all iter2 records
    python scripts/view_logs.py --compare    # side-by-side latest iter1 vs iter2
"""

import json
import argparse
import textwrap
from pathlib import Path
from datetime import datetime

SEP  = "=" * 65
SEP2 = "-" * 45

# ── helpers ──────────────────────────────────────────────────────

def load_log(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").strip().splitlines() if l.strip()]


def fmt_ts(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


def print_meal(meal: dict, indent: str = "  "):
    n = meal.get("nutrition", {})
    print(f"{indent}Meal {meal.get('meal_id','?')}: {meal.get('meal_name','')}")
    print(f"{indent}  {meal.get('meal_description','')[:100]}")
    print(f"{indent}  Calories: {n.get('total_calories',0):.0f} kcal  "
          f"Carbs: {n.get('total_carbs',0):.0f}g  "
          f"Protein: {n.get('total_protein',0):.0f}g  "
          f"Sodium: {n.get('total_sodium',0):.0f}mg  "
          f"Fiber: {n.get('total_fiber',0):.0f}g")
    expl = meal.get("explanation", "")
    if expl:
        wrapped = textwrap.fill(expl[:200], width=60,
                                initial_indent=f"{indent}  Why: ",
                                subsequent_indent=f"{indent}       ")
        print(wrapped)


# ── iter1 record ─────────────────────────────────────────────────

def show_iter1(rec: dict):
    inp = rec.get("input", {})
    gp  = rec.get("glucose_prediction", {})
    ts  = rec.get("timestamp", "")

    print(f"\n{SEP}")
    print(f"ITERATION 1 — LLM only (no RAG)")
    print(f"  Logged  : {ts}")
    print(f"  Patient : {rec.get('patient_id','?')}  age={inp.get('age')}  "
          f"gender={inp.get('gender')}  bmi={inp.get('bmi')}")
    print(f"  Conditions: {inp.get('conditions') or 'none'}")
    print(f"  Glucose : {inp.get('current_glucose')} mg/dL  |  "
          f"Trend: {gp.get('trend')}  |  "
          f"t+30: {gp.get('glucose_30min',0):.1f}  "
          f"t+60: {gp.get('glucose_60min',0):.1f}  "
          f"t+90: {gp.get('glucose_90min',0):.1f}")
    print(f"  Meal requested: {inp.get('requested_meal_type')}")
    print(f"  Model   : {rec.get('model')}  |  "
          f"Latency: {rec.get('latency_ms',0):.0f} ms  |  "
          f"Tokens: {rec.get('tokens',{}).get('total',0)}")

    print(f"\n  PROMPT SENT TO LLM ({len(rec.get('prompt',''))} chars):")
    for line in rec.get("prompt", "").split("\n")[:30]:
        print(f"    {line}")
    print("    … (truncated)")

    print(f"\n  GUIDELINES IN PROMPT: (none — iter1 sends empty list)")

    meals = rec.get("parsed_meals", [])
    print(f"\n  LLM RESPONSE — {len(meals)} candidate meals:")
    for m in meals:
        print(f"  {SEP2}")
        print_meal(m)

    errors = rec.get("errors", [])
    if errors:
        print(f"\n  ERRORS: {errors}")


# ── iter2 record ─────────────────────────────────────────────────

def show_iter2(rec: dict):
    ps  = rec.get("patient_state", {})
    gp  = rec.get("glucose_prediction", {})

    print(f"\n{SEP}")
    print(f"ITERATION 2 — LLM + RAG")
    print(f"  Logged    : {fmt_ts(rec.get('ts',''))}")
    print(f"  Run ID    : {rec.get('run_id','?')}")
    print(f"  Patient   : {rec.get('patient_id','?')}  "
          f"call_index={rec.get('call_index',0)}")
    print(f"  State     : trend={ps.get('glucose_trend')}  "
          f"meal={ps.get('meal_type')}  "
          f"conditions={ps.get('conditions')}  "
          f"bmi_high={ps.get('bmi_high')}")
    print(f"  Glucose   : t+30={gp.get('glucose_30min',0):.1f}  "
          f"t+60={gp.get('glucose_60min',0):.1f}  "
          f"t+90={gp.get('glucose_90min',0):.1f}")
    print(f"  Model     : {rec.get('model')}  |  "
          f"Latency: {rec.get('latency_ms',0):.0f} ms  |  "
          f"Tokens: {rec.get('tokens',{}).get('total',0)}")

    print(f"\n  QUERY BUILT FROM PATIENT STATE:")
    print(textwrap.fill(rec.get("query_text", ""), width=60,
                        initial_indent="    ", subsequent_indent="    "))
    print(f"  Active domains : {rec.get('active_domains')}")
    print(f"  Signals used   : {rec.get('signals_used')}")

    chunks = rec.get("retrieved", [])
    print(f"\n  RETRIEVED CHUNKS ({len(chunks)} injected as guidelines):")
    for i, c in enumerate(chunks, 1):
        score = c.get("rerank_score")
        score_str = f"{score:+.3f}" if score is not None else " n/a "
        rec_id = c.get("recommendation_id") or "prose"
        grade  = c.get("grade") or ""
        grade_str = f", Grade {grade}" if grade else ""
        print(f"    {i}. [{score_str}] domain={c.get('domain'):12s}  "
              f"{rec_id}{grade_str}")

    print(f"\n  PROMPT SENT TO LLM ({len(rec.get('prompt',''))} chars):")
    for line in rec.get("prompt", "").split("\n")[:35]:
        print(f"    {line}")
    print("    … (truncated)")

    meals = rec.get("meals", [])
    print(f"\n  LLM RESPONSE — {len(meals)} candidate meals:")
    for m in meals:
        print(f"  {SEP2}")
        print_meal(m)


# ── compare ──────────────────────────────────────────────────────

def compare_latest(iter1_recs, iter2_recs):
    print(f"\n{SEP}")
    print("COMPARISON — latest iter1 vs latest iter2 (same meal type)")
    print(SEP)

    if not iter1_recs or not iter2_recs:
        print("  Not enough records to compare.")
        return

    r1 = iter1_recs[-1]
    r2 = iter2_recs[-1]

    inp = r1.get("input", {})
    ps  = r2.get("patient_state", {})

    print(f"\n  Iter1 patient  : {r1.get('patient_id')}  meal={inp.get('requested_meal_type')}")
    print(f"  Iter2 patient  : {r2.get('patient_id')}  meal={ps.get('meal_type')}")
    print(f"  Iter2 retrieved: {len(r2.get('retrieved',[]))} guideline chunks")
    print(f"  Iter2 domains  : {r2.get('active_domains')}")

    meals1 = r1.get("parsed_meals", [])
    meals2 = r2.get("meals", [])
    print(f"\n  {'ITER1 (no guidelines)':^40}  {'ITER2 (with RAG guidelines)':^40}")
    print(f"  {'-'*40}  {'-'*40}")

    for m1, m2 in zip(meals1, meals2):
        n1 = m1.get("nutrition", {})
        n2 = m2.get("nutrition", {})
        print(f"\n  Meal {m1.get('meal_id','?')}: {m1.get('meal_name','')[:35]:35s}  "
              f"Meal {m2.get('meal_id','?')}: {m2.get('meal_name','')[:35]}")
        print(f"  Protein : {n1.get('total_protein',0):5.0f}g                                   "
              f"Protein : {n2.get('total_protein',0):5.0f}g")
        print(f"  Sodium  : {n1.get('total_sodium',0):5.0f}mg                                  "
              f"Sodium  : {n2.get('total_sodium',0):5.0f}mg")
        print(f"  Calories: {n1.get('total_calories',0):5.0f} kcal                             "
              f"Calories: {n2.get('total_calories',0):5.0f} kcal")


# ── entry point ──────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", type=int, choices=[1, 2],
                        help="Show all records from this iteration only")
    parser.add_argument("--compare", action="store_true",
                        help="Side-by-side comparison of latest iter1 vs iter2")
    args = parser.parse_args()

    iter1 = load_log("logs/iter1_runs.jsonl")
    iter2 = load_log("logs/iter2_runs.jsonl")

    print(f"\nLog summary:")
    print(f"  logs/iter1_runs.jsonl  —  {len(iter1)} record(s)")
    print(f"  logs/iter2_runs.jsonl  —  {len(iter2)} record(s)")

    if args.compare:
        compare_latest(iter1, iter2)

    elif args.iter == 1:
        for rec in iter1:
            show_iter1(rec)

    elif args.iter == 2:
        for rec in iter2:
            show_iter2(rec)

    else:
        # default: latest from each
        if iter1:
            print(f"\n--- Latest iter1 record ---")
            show_iter1(iter1[-1])
        if iter2:
            print(f"\n--- Latest iter2 record ---")
            show_iter2(iter2[-1])
