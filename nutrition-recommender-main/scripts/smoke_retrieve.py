"""Smoke test for the iteration-2 retrieval pipeline.

Run from the project root:
    python scripts/smoke_retrieve.py

Expect: 5 chunks; domains only from {nutrition, glycemic, weight, ckd};
at least one ckd chunk (safety floor); rerank scores descending.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.embedder import Embedder
from src.rag.reranker import Reranker
from src.rag.vector_store import get_collection
from src.rag.retrieve import retrieve
from src.rag.models import PatientState

emb = Embedder()
rer = Reranker()
col = get_collection()

state = PatientState(
    glucose_trend="rising",
    meal_type="lunch",
    conditions=["ckd"],
    bmi_high=True,
)

chunks = retrieve(state, col, emb, rer, call_index=0)
for chunk in chunks:
    rec_id = chunk.metadata.get("recommendation_id") or "prose"
    print(f"[{chunk.rerank_score:.3f}] {chunk.domain:9s} {rec_id} | {chunk.text[:80]}")
