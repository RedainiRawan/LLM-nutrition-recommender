"""Smoke test for the iteration-2 LLM+RAG recommendation pipeline.

Run from the project root (nutrition-recommender/):
    python scripts/smoke_recommend.py

Expect: a valid 3-meal JSON object; logs/iter2_runs.jsonl gains one record
with a non-empty 'retrieved' list including a ckd chunk; meals should show
renal caution (lower protein / sodium) versus what iter1 produces alone.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.embedder import Embedder
from src.rag.reranker import Reranker
from src.rag.vector_store import get_collection
from src.pipeline import recommend_meal_iter2
from src.input.patient_profile import PatientProfile

emb = Embedder()
rer = Reranker()
col = get_collection()

patient = PatientProfile(
    patient_id="smoke-iter2-001",
    age=58,
    gender="male",
    weight=92.0,
    height=172.0,
    diabetes_duration=8,
    smoking_years=0,
    conditions=["chronic_kidney_disease"],
    allergies=[],
    cgm_readings=[180, 182, 184, 186, 188, 187, 186, 185, 184, 183,
                  182, 181, 181, 182, 183, 184, 185, 185, 185, 185],
    requested_meal_type="lunch",
)

result = recommend_meal_iter2(patient, collection=col, embedder=emb, reranker=rer)

print(f"Iteration:  {result['iteration']}")
print(f"Run ID:     {result['run_id']}")
print(f"Trend:      {result['glucose_context']['trend']}")
print(f"Domains:    {result['retrieval']['active_domains']}")
print(f"Retrieved:  {len(result['retrieval']['chunks'])} chunks")
for c in result["retrieval"]["chunks"]:
    print(f"  [{c['rerank_score']:.3f}] {c['domain']:12s} {c['recommendation_id'] or 'prose'}")

print("\n--- Meal A ---")
meal_a = result["candidates"][0]
print(f"Name: {meal_a['meal_name']}")
print(f"Protein: {meal_a['nutrition']['total_protein']}g  Sodium: {meal_a['nutrition']['total_sodium']}mg")
print(f"Explanation: {meal_a['explanation'][:200]}")
