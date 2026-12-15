"""Generate dense vector embeddings using sentence-transformers (BGE model)."""

from __future__ import annotations
import numpy as np
from src.config import load_settings

# Prepend to QUERY text only — not to passages — per BGE retrieval guidance.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str | None = None, normalize: bool | None = None,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer

        settings = load_settings()["embedding"]
        self.model = SentenceTransformer(model_name or settings["model_name"], device=device)
        self.normalize = settings["normalize"] if normalize is None else normalize
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], batch_size: int = 64,
               show_progress: bool = True) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )


# Tag fields folded into the embedded passage so it carries the same domain/
# condition/signal context the query side already encodes (see query_builder.py).
_TAG_FIELDS = (
    "condition_tags", "nutrition_tags", "glucose_tags",
    "meal_type_tags", "fixed_signals", "variable_signals",
)


def build_embedding_text(chunk: dict) -> str:
    """Compose the string that gets embedded (domain/tags + title context + text)."""
    head = " — ".join(p for p in (chunk.get("document_title"),
                                  chunk.get("section_title")) if p)

    tag_values: list[str] = []
    domain = chunk.get("domain")
    if domain:
        tag_values.append(domain)
    for field in _TAG_FIELDS:
        tag_values.extend(chunk.get(field) or [])
    tags = ", ".join(tag_values)

    parts = [p for p in (tags, head, chunk["text"]) if p]
    return "\n".join(parts)
