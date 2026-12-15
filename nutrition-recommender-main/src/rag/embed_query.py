"""Embed a query string using the BGE instruction-prepend convention."""

from src.rag.embedder import Embedder, BGE_QUERY_INSTRUCTION


def embed_query(query_text: str, embedder: Embedder) -> list[float]:
    vec = embedder.encode([BGE_QUERY_INSTRUCTION + query_text], show_progress=False)
    return vec[0].tolist()
