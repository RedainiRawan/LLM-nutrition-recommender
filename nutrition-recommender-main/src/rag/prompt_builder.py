"""Format retrieved chunks into attributed guideline strings for the prompt."""

from src.rag.models import RetrievedChunk


def format_guidelines(chunks: list[RetrievedChunk]) -> list[str]:
    """Convert RetrievedChunks into attributed strings ready for build_prompt().

    Format: "[Organization — Document Title — Rec R1.1, Grade A] <chunk text>"
    Falls back to section_title when there is no recommendation_id.
    """
    out = []
    for c in chunks:
        m = c.metadata
        src = " — ".join(p for p in (m.get("organization"), m.get("document_title")) if p)
        if m.get("recommendation_id"):
            grade = f", Grade {m['grade']}" if m.get("grade") else ""
            tag = f"{src} — Rec {m['recommendation_id']}{grade}"
        else:
            tag = f"{src} — {m.get('section_title', '')}".rstrip(" —")
        out.append(f"[{tag}] {c.text}")
    return out
