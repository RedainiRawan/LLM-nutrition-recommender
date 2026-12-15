"""Cross-encoder reranker using BAAI/bge-reranker-v2-m3."""

from __future__ import annotations
from src.rag.models import RetrievedChunk
from src.config import load_settings


class Reranker:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name or load_settings()["reranker"]["model"])

    def rerank(
        self,
        query_text: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query_text, c.text) for c in candidates])
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s)
        return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
