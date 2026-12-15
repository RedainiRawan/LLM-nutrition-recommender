"""
Test the vector store and retrieval pipeline at three levels:

  Level 1 — Chroma store inspection (no model needed, runs instantly)
  Level 2 — Full retrieval: embed → hard-filter query → reranker (downloads BGE on first run)
  Level 3 — Signal rotation: show that call_index shifts the retrieved set

Usage (from nutrition-recommender/):
    python scripts/test_vector_store.py          # all levels
    python scripts/test_vector_store.py --level 1  # Chroma only, fastest
"""

import sys
import argparse
from pathlib import Path

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252), which
# can't encode the arrows/checkmarks this script prints — force UTF-8 output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ──────────────────────────────────────────────────────────────
# LEVEL 1: inspect Chroma without loading any ML model
# ──────────────────────────────────────────────────────────────
def level1_inspect():
    import chromadb
    from collections import Counter

    print("\n" + "="*60)
    print("LEVEL 1 — Vector store inspection (no model needed)")
    print("="*60)

    client = chromadb.PersistentClient(path="data/vector_store")
    col = client.get_collection("guidelines")

    all_data = col.get(include=["metadatas", "embeddings"])
    domains = [m["domain"] for m in all_data["metadatas"]]
    counts = Counter(domains)

    print(f"\nCollection : guidelines")
    print(f"Total chunks : {col.count()}")
    print(f"Embedding dim: {len(all_data['embeddings'][0])}")
    print(f"\nDomain breakdown:")
    for domain, n in sorted(counts.items(), key=lambda x: -x[1]):
        bar = "#" * (n // 5)
        print(f"  {domain:22s} {n:4d}  {bar}")

    # Show a sample chunk from each domain
    print(f"\nSample chunks (one per domain):")
    seen = set()
    for meta, doc in zip(all_data["metadatas"], col.get(include=["documents"])["documents"]):
        d = meta["domain"]
        if d in seen:
            continue
        seen.add(d)
        rec = meta.get("recommendation_id") or meta.get("section_title", "")[:30]
        print(f"\n  [{d}] {rec}")
        print(f"  {doc[:120]}...")

    print("\n[OK] Level 1 passed")


# ──────────────────────────────────────────────────────────────
# LEVEL 2: full retrieval pipeline (embed → filter → rerank)
# ──────────────────────────────────────────────────────────────
def level2_retrieval():
    from src.rag.embedder import Embedder
    from src.rag.reranker import Reranker
    from src.rag.vector_store import get_collection
    from src.rag.retrieve import retrieve
    from src.rag.models import PatientState

    print("\n" + "="*60)
    print("LEVEL 2 — Full retrieval: embed → hard-filter → rerank")
    print("  (downloading BAAI/bge-base-en-v1.5 if not cached…)")
    print("="*60)

    emb = Embedder()
    print(f"  Embedder loaded  (dim={emb.dim})")

    print("  (downloading BAAI/bge-reranker-v2-m3 if not cached…)")
    rer = Reranker()
    print(f"  Reranker loaded")

    col = get_collection()

    # Test case: rising glucose, BMI high, CKD
    state = PatientState(
        glucose_trend="rising",
        meal_type="lunch",
        conditions=["ckd"],
        bmi_high=True,
    )

    print(f"\nPatient state:")
    print(f"  glucose_trend : {state.glucose_trend}")
    print(f"  meal_type     : {state.meal_type}")
    print(f"  conditions    : {state.conditions}")
    print(f"  bmi_high      : {state.bmi_high}")

    chunks = retrieve(state, col, emb, rer, call_index=0, log=False)

    print(f"\nExpected active domains : [ckd, glycemic, nutrition, obesity]")
    actual_domains = sorted(set(c.domain for c in chunks))
    print(f"Actual domains retrieved: {actual_domains}")

    print(f"\nTop-{len(chunks)} chunks (by rerank score):")
    prev_score = float("inf")
    scores_descending = True
    for i, c in enumerate(chunks):
        score = c.rerank_score or 0.0
        if score > prev_score:
            scores_descending = False
        prev_score = score
        rec = c.metadata.get("recommendation_id") or "prose"
        print(f"  {i+1}. [{score:+.3f}] domain={c.domain:12s}  id={rec}")
        print(f"       {c.text[:100]}...")

    print(f"\nChecks:")
    print(f"  [OK] Rerank scores descending : {scores_descending}")
    ckd_present = any(c.domain == "ckd" for c in chunks)
    print(f"  {'[OK]' if ckd_present else '[FAIL]'} CKD chunk in top-k (safety floor) : {ckd_present}")
    out_of_domain = [c.domain for c in chunks if c.domain not in {"ckd", "glycemic", "nutrition", "obesity"}]
    print(f"  {'[OK]' if not out_of_domain else '[FAIL]'} No out-of-domain chunks : {not out_of_domain} {out_of_domain}")

    print("\n[OK] Level 2 passed" if scores_descending and ckd_present and not out_of_domain
          else "\n[FAIL] Level 2 — one or more checks failed")
    return emb, rer, col


# ──────────────────────────────────────────────────────────────
# LEVEL 3: call_index rotation — same state, different signals
# ──────────────────────────────────────────────────────────────
def level3_rotation(emb, rer, col):
    from src.rag.retrieve import retrieve
    from src.rag.query_builder import build_query
    from src.rag.models import PatientState

    print("\n" + "="*60)
    print("LEVEL 3 — Signal rotation across call_index 0 / 1 / 2")
    print("="*60)

    state = PatientState(glucose_trend="rising", meal_type="lunch",
                         conditions=["ckd"], bmi_high=True)

    prev_ids = None
    for idx in range(3):
        spec = build_query(state, call_index=idx)
        chunks = retrieve(state, col, emb, rer, call_index=idx, log=False)
        ids = [c.chunk_id for c in chunks]
        changed = ids != prev_ids
        print(f"\n  call_index={idx}  glucose_signal='{spec.signals_used['glucose']}'")
        print(f"  chunk ids  : {ids}")
        print(f"  set changed vs previous: {changed if prev_ids is not None else 'n/a (first)'}")
        prev_ids = ids

    print("\n[OK] Level 3 done")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=0,
                        help="Run only this level (default: all)")
    args = parser.parse_args()

    if args.level == 0 or args.level == 1:
        level1_inspect()

    if args.level == 0 or args.level >= 2:
        emb, rer, col = level2_retrieval()

    if args.level == 0 or args.level == 3:
        if args.level == 3:
            from src.rag.embedder import Embedder
            from src.rag.reranker import Reranker
            from src.rag.vector_store import get_collection
            emb = Embedder()
            rer = Reranker()
            col = get_collection()
        level3_rotation(emb, rer, col)
