"""Build the ChromaDB vector index from JSONL chunk files."""

import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings, project_path
from src.rag.chunk_loader import load_chunks
from src.rag.embedder import Embedder
from src.rag.vector_store import build_index

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("build_index")


def main() -> None:
    cfg = load_settings()
    emb_cfg = cfg["embedding"]
    vs_cfg = cfg["vector_store"]

    chunks = load_chunks(project_path(cfg["chunks"]["dir"]))
    log.info("Loaded %d chunks", len(chunks))
    log.info("By domain: %s", dict(Counter(c["domain"] for c in chunks)))
    log.info(
        "By chunk_type: %s",
        dict(Counter(c["chunk_type"] for c in chunks)),
    )

    embedder = Embedder(emb_cfg["model_name"], normalize=emb_cfg["normalize"])
    t0 = time.time()
    col = build_index(
        chunks,
        embedder,
        persist_dir=vs_cfg["persist_dir"],
        collection_name=vs_cfg["collection_name"],
        rebuild=True,
        batch_size=emb_cfg["batch_size"],
    )
    dur = round(time.time() - t0, 1)

    assert col.count() == len(chunks), (
        f"Index count {col.count()} != chunk count {len(chunks)}"
    )

    rec = {
        "model": emb_cfg["model_name"],
        "dim": embedder.dim,
        "collection": vs_cfg["collection_name"],
        "n_chunks": len(chunks),
        "by_domain": dict(Counter(c["domain"] for c in chunks)),
        "duration_s": dur,
        "ts": time.time(),
    }
    project_path("logs").mkdir(exist_ok=True)
    with open(project_path("logs/index_build.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info(
        "Indexed %d chunks in %ss -> collection '%s'",
        len(chunks),
        dur,
        vs_cfg["collection_name"],
    )


if __name__ == "__main__":
    main()
