"""ChromaDB vector store: build index and retrieve by cosine similarity."""

from __future__ import annotations
import json
from typing import TYPE_CHECKING
from src.rag.embedder import Embedder, build_embedding_text
from src.config import load_settings, project_path

if TYPE_CHECKING:
    import chromadb


def initialize_resources(settings: dict | None = None) -> dict:
    """Initialize one shared embedding/reranking/index bundle per workflow."""
    from src.rag.reranker import Reranker

    settings = settings or load_settings()
    embedding = settings["embedding"]
    store = settings["vector_store"]
    return {
        "embedder": Embedder(embedding["model_name"], normalize=embedding["normalize"]),
        "reranker": Reranker(settings["reranker"]["model"]),
        "collection": get_collection(store["persist_dir"], store["collection_name"]),
    }

# List fields are JSON-serialized so they survive in Chroma metadata.
# They are NOT usable in a Chroma `where` clause — filter on scalar fields instead.
LIST_FIELDS = (
    "meal_type_tags", "glucose_tags", "condition_tags",
    "nutrition_tags", "fixed_signals", "variable_signals",
)


def sanitize_metadata(chunk: dict) -> dict:
    meta: dict = {}
    for k, v in chunk.items():
        if k == "text":
            continue                          # stored separately as the document
        if v is None:
            continue                          # Chroma rejects null — drop the key
        if isinstance(v, list):
            meta[k] = json.dumps(v, ensure_ascii=False)   # "[]" if empty
        elif isinstance(v, (str, int, float, bool)):
            meta[k] = v
        # silently skip any other unsupported type
    return meta


def build_index(
    chunks: list[dict],
    embedder: Embedder,
    persist_dir: str,
    collection_name: str,
    rebuild: bool = False,
    batch_size: int = 64,
) -> "chromadb.Collection":
    import chromadb

    client = chromadb.PersistentClient(path=str(project_path(persist_dir)))

    if rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    col = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    embed_inputs = [build_embedding_text(c) for c in chunks]
    embeddings = embedder.encode(embed_inputs, batch_size=batch_size)

    B = 256
    for i in range(0, len(chunks), B):
        sl = slice(i, i + B)
        col.upsert(
            ids=[c["chunk_id"] for c in chunks[sl]],
            embeddings=embeddings[sl].tolist(),
            documents=[c["text"] for c in chunks[sl]],
            metadatas=[sanitize_metadata(c) for c in chunks[sl]],
        )
    return col


def get_collection(persist_dir: str | None = None,
                   collection_name: str | None = None) -> "chromadb.Collection":
    import chromadb

    settings = load_settings()["vector_store"]
    client = chromadb.PersistentClient(path=str(project_path(
        persist_dir if persist_dir is not None else settings["persist_dir"]
    )))
    return client.get_collection(collection_name or settings["collection_name"])


def query(
    collection: "chromadb.Collection",
    query_vector: list[float],
    active_domains: list[str],
    n_results: int = 20,
) -> list:
    """Query the collection with a hard domain filter and return RetrievedChunk list."""
    from src.rag.models import RetrievedChunk

    res = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        where={"domain": {"$in": active_domains}},
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append(RetrievedChunk(
            chunk_id=meta["chunk_id"],
            text=doc,
            domain=meta["domain"],
            distance=float(dist),
            metadata=meta,
        ))
    return out
