"""
RAG retrieval only — no LLM call, no API cost.

Shows which clinical guideline chunks the retrieval pipeline selects
for the sample patient (P001), using the full patient flow:
    PatientProfile → validate → LSTM glucose → PatientState → query → embed → Chroma → rerank

Run from nutrition-recommender/:
    python scripts/run_retrieve_only.py
"""

import sys
from pathlib import Path

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252), which
# can't encode the arrows this script prints — force UTF-8 output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile
from src.input import input_validator
from src.glucose import glucose_predictor
from src.rag.recommend import _to_patient_state
from src.rag.query_builder import build_query
from src.rag.vector_store import get_collection
from src.rag.embedder import Embedder
from src.rag.reranker import Reranker
from src.rag.retrieve import retrieve

# ── Same sample patient as Iteration 1 ──────────────────────────
patient = PatientProfile(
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

# ── Step 1: validate + glucose prediction ───────────────────────
print(f"\n{SEP}")
print("STEP 1 — Validate patient + predict glucose trend")
print(SEP)

validated    = input_validator.validate(patient)
glucose_pred = glucose_predictor.predict(validated)
state        = _to_patient_state(validated, glucose_pred)

print(f"  glucose_trend  : {state.glucose_trend}")
print(f"  meal_type      : {state.meal_type}")
print(f"  conditions     : {state.conditions}")
print(f"  bmi_high       : {state.bmi_high}")
print(f"  current glucose: {validated.current_glucose} mg/dL")
print(f"  predicted t+30 : {glucose_pred.glucose_30min:.1f} mg/dL")
print(f"  predicted t+60 : {glucose_pred.glucose_60min:.1f} mg/dL")
print(f"  predicted t+90 : {glucose_pred.glucose_90min:.1f} mg/dL")

# ── Step 2: build retrieval query ───────────────────────────────
print(f"\n{SEP}")
print("STEP 2 — Build retrieval query (signals.yaml → QuerySpec)")
print(SEP)

spec = build_query(state, call_index=0)

print(f"  active_domains    : {spec.active_domains}")
print(f"  signals_used      : {spec.signals_used}")
print(f"  query_text        :")
print(f"    {spec.query_text}")

# ── Step 3/4: domain-quota retrieval + rerank ───────────────────
# Goes through the same retrieve() orchestrator recommend_meal_iter2() uses:
# each specific domain (ckd/pregnancy/cvd/hypertension/obesity) is queried
# separately with its own reserved slice so it can't be crowded out by the
# much larger nutrition/glycemic pool, then reranked, then the safety floor
# guarantees every active specific domain appears in the final top-5.
print(f"\n{SEP}")
print("STEP 3/4 — Domain-quota retrieval + rerank (BAAI/bge-reranker-v2-m3)")
print(SEP)
print("  Loading embedder + reranker… (downloads on first run only)")

emb = Embedder()
rer = Reranker()
col = get_collection()

ranked = retrieve(state, col, emb, rer, call_index=0, log=False)

from collections import Counter
domain_counts = Counter(c.domain for c in ranked)
print(f"  active_domains       : {spec.active_domains}")
print(f"  top-5 domain counts  : {dict(domain_counts)}")

print(f"\n  Top-5 chunks selected for the prompt:\n")
print(f"  {'RANK':<5} {'SCORE':>7}  {'DOMAIN':<15} {'REC ID / TYPE':<20}  PREVIEW")
print(f"  {'-'*4:<5} {'-'*7:>7}  {'-'*15:<15} {'-'*20:<20}  {'-'*40}")
for i, c in enumerate(ranked, 1):
    rec_id   = c.metadata.get("recommendation_id") or "prose"
    grade    = c.metadata.get("grade") or ""
    grade_str = f"  Grade {grade}" if grade else ""
    preview  = c.text[:60].replace("\n", " ")
    print(f"  {i:<5} {c.rerank_score:>+7.3f}  {c.domain:<15} {rec_id:<20}  {preview}…")
    if grade_str:
        print(f"  {'':5} {'':7}  {'':15} {grade_str}")

# ── Step 5: format what will go into the prompt ─────────────────
print(f"\n{SEP}")
print("STEP 5 — Formatted guideline strings (injected into prompt)")
print(SEP)

from src.rag.prompt_builder import format_guidelines
guidelines = format_guidelines(ranked)

for i, g in enumerate(guidelines, 1):
    print(f"\n  [{i}] {g}")

print(f"\n{SEP}")
print("RETRIEVAL COMPLETE — no LLM was called")
print(SEP)
print(f"  Patient   : {validated.patient_id}  ({validated.age}y {validated.gender}, {validated.conditions})")
print(f"  Domains   : {spec.active_domains}")
print(f"  Reranked to top-{len(ranked)}: {dict(domain_counts)}")
print(f"  Run python scripts/run_recommend_iter2.py to generate meals with these guidelines.\n")
