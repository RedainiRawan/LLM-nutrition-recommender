"""
End-to-end RAG demo — shows every step from patient state to LLM answer.

Run from nutrition-recommender/:
    python scripts/demo_rag.py

Steps shown:
  1. Build query  (PatientState -> QuerySpec via signals.yaml)
  2. Embed query  (BGE-base -> 768-dim vector)
  3. Vector search (Chroma hard-filter on active domains -> 20 candidates)
  4. Rerank       (bge-reranker-v2-m3 cross-encoder -> top-5)
  5. Format context (RetrievedChunks -> attributed strings)
  6. Build prompt  (same template as iter1, guidelines injected)
  7. Call LLM      (OpenAI, reads .env for key)
  8. Parse result  (3 candidate Meal objects)
"""

import sys, textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEP  = "=" * 65
SEP2 = "-" * 65

# ── Patient to test ─────────────────────────────────────────────
from src.input.patient_profile import PatientProfile

PATIENT = PatientProfile(
    patient_id    = "demo-001",
    age           = 58,
    gender        = "male",
    weight        = 92.0,
    height        = 172.0,
    diabetes_duration = 8,
    smoking_years = 0,
    conditions    = ["chronic_kidney_disease"],
    allergies     = [],
    cgm_readings  = [180, 182, 184, 186, 188, 187, 186, 185, 184, 183,
                     182, 181, 181, 182, 183, 184, 185, 185, 185, 185],
    requested_meal_type = "lunch",
)

# ────────────────────────────────────────────────────────────────
# STEP 1 — Build query from patient state
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 1 — Build query (signals.yaml -> QuerySpec)")
print(SEP)

from src.input import input_validator
from src.glucose import glucose_predictor
from src.rag.models import PatientState
from src.rag.recommend import _to_patient_state
from src.rag.query_builder import build_query

validated    = input_validator.validate(PATIENT)
glucose_pred = glucose_predictor.predict(validated)
state        = _to_patient_state(validated, glucose_pred)
spec         = build_query(state, call_index=0)

print(f"  glucose_trend    : {state.glucose_trend}")
print(f"  meal_type        : {state.meal_type}")
print(f"  conditions       : {state.conditions}")
print(f"  bmi_high         : {state.bmi_high}")
print(f"\n  active_domains   : {spec.active_domains}")
print(f"  condition_priority: {spec.condition_priority}")
print(f"  signals_used     : {spec.signals_used}")
print(f"\n  QUERY TEXT:")
print(textwrap.fill(spec.query_text, width=60, initial_indent="    ", subsequent_indent="    "))

# ────────────────────────────────────────────────────────────────
# STEP 2 — Embed the query
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 2 — Embed query (BAAI/bge-base-en-v1.5, 768-dim)")
print(SEP)
print("  Loading embedder… (downloads model on first run)")

from src.rag.embedder import Embedder, BGE_QUERY_INSTRUCTION
emb = Embedder()
from src.rag.embed_query import embed_query
vector = embed_query(spec.query_text, emb)

print(f"  Embedding dim : {len(vector)}")
print(f"  First 8 values: {[round(v, 4) for v in vector[:8]]}")
print(f"  L2 norm       : {sum(x**2 for x in vector)**0.5:.4f}  (should be ~1.0 — cosine-normalized)")

# ────────────────────────────────────────────────────────────────
# STEP 3/4 — Domain-quota retrieval + rerank
# ────────────────────────────────────────────────────────────────
# Goes through the same retrieve() orchestrator recommend_meal_iter2() uses:
# each specific domain (ckd/pregnancy/cvd/hypertension/obesity) is queried
# separately with its own reserved slice so it can't be crowded out by the
# much larger nutrition/glycemic pool, then reranked, then the safety floor
# guarantees every active specific domain appears in the final top-5.
print(f"\n{SEP}")
print("STEP 3/4 — Domain-quota retrieval + rerank (BAAI/bge-reranker-v2-m3)")
print(SEP)
print(f"  active_domains: {spec.active_domains}")
print("  Loading reranker… (downloads model on first run)")

from src.rag.vector_store import get_collection
from src.rag.reranker import Reranker
from src.rag.retrieve import retrieve

col = get_collection()
rer = Reranker()
ranked = retrieve(state, col, emb, rer, call_index=0, log=False)

from collections import Counter
dom_counts = Counter(c.domain for c in ranked)
print(f"\n  Top-{len(ranked)} domain counts: {dict(dom_counts)}")

print(f"\n  Top-5 after reranking:")
for i, c in enumerate(ranked):
    ckd_flag = " <-- CKD safety floor" if c.domain == "ckd" else ""
    rec = c.metadata.get("recommendation_id") or "prose"
    print(f"    {i+1}. score={c.rerank_score:+.3f}  domain={c.domain:12s}  {rec}{ckd_flag}")
    print(f"       {c.text[:90]}…")

# ────────────────────────────────────────────────────────────────
# STEP 5 — Format context (chunks -> attributed strings)
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 5 — Format RAG context (attributed guideline strings)")
print(SEP)

from src.rag.prompt_builder import format_guidelines
guidelines = format_guidelines(ranked)

print(f"  {len(guidelines)} guideline strings injected into the prompt:\n")
for i, g in enumerate(guidelines, 1):
    print(f"  [{i}] {g[:120]}…")

# ────────────────────────────────────────────────────────────────
# STEP 6 — Build prompt
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 6 — Build prompt (same template as iter1 + guidelines)")
print(SEP)

from src.generation.prompt_builder import build_prompt
prompt = build_prompt(validated, glucose_pred, guidelines=guidelines)

lines = prompt.split("\n")
print(f"  Total prompt length : {len(prompt)} chars / {len(lines)} lines")
print(f"\n  --- PROMPT PREVIEW (first 50 lines) ---")
for line in lines[:50]:
    print(f"  {line}")
print(f"  … ({len(lines) - 50} more lines)")

# ────────────────────────────────────────────────────────────────
# STEP 7 — Call LLM
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 7 — Call LLM (OpenAI, key from .env)")
print(SEP)
print("  Sending prompt… (may take 10-30 seconds)")

from src.generation.meal_generator import generate_meals
result = generate_meals(prompt)

print(f"  Model    : {result.model}")
print(f"  Tokens   : {result.tokens}")
print(f"  Latency  : {result.latency_ms:.0f} ms")

# ────────────────────────────────────────────────────────────────
# STEP 8 — Parse and display result
# ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("STEP 8 — Parsed meal recommendations")
print(SEP)

for meal in result.meals:
    print(f"\n  Meal {meal.meal_id}: {meal.meal_name}")
    print(f"  {meal.meal_description}")
    n = meal.nutrition
    print(f"  Nutrition: {n.total_calories:.0f} kcal | "
          f"carbs {n.total_carbs:.0f}g | "
          f"protein {n.total_protein:.0f}g | "
          f"sodium {n.total_sodium:.0f}mg")
    print(f"  Why: {meal.explanation[:160]}…")

print(f"\n{SEP}")
print("DONE — full RAG pipeline completed")
print(SEP)
print(f"\n  Retrieval:  domain-quota retrieval -> {len(ranked)} reranked {dict(dom_counts)}")
print(f"  Guidelines: {len(guidelines)} chunks injected into prompt")
print(f"  Output:     {len(result.meals)} candidate meals")
print(f"  Log:        logs/iter2_runs.jsonl (consolidated record)\n")
