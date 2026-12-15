"""Smoke test: query the built index and print the top-5 pregnancy results."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.rag.embedder import Embedder, BGE_QUERY_INSTRUCTION
from src.rag.vector_store import get_collection


def main() -> None:
    cfg = load_settings()
    emb_cfg = cfg["embedding"]
    vs_cfg = cfg["vector_store"]

    emb = Embedder(emb_cfg["model_name"])
    col = get_collection(vs_cfg["persist_dir"], vs_cfg["collection_name"])

    query = BGE_QUERY_INSTRUCTION + "meal guidance for a pregnant patient with high blood glucose"
    res = col.query(
        query_embeddings=emb.encode([query], show_progress=False).tolist(),
        n_results=5,
        where={"domain": "pregnancy"},
    )

    print(f"\n--- Smoke query: top 5 pregnancy results ---")
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        label = meta.get("recommendation_id") or meta.get("chunk_type", "?")
        print(f"[{dist:.3f}] {label} | {doc[:100]}")


if __name__ == "__main__":
    main()
