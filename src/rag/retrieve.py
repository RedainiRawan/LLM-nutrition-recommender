"""Orchestrates the full retrieval flow: query → embed → vector search → rerank → safety floor → log."""

from __future__ import annotations
import json
import logging
import time
from pathlib import Path

from src.rag.models import PatientState, RetrievedChunk
from src.rag.query_builder import build_query, _CFG
from src.rag.embed_query import embed_query
from src.rag.vector_store import query as vs_query

logger = logging.getLogger(__name__)

# Layer 1 ("glucose") domains are always active and vastly outnumber the
# clinical-condition domains in the corpus (e.g. nutrition=235 vs ckd=17,
# hypertension=5 chunks). Pooling every active domain into one ANN query lets
# these general domains crowd out condition-specific chunks before reranking
# even runs. Domains outside this set get their own reserved retrieval slice
# below so a thin condition domain is never starved by a large general one.
_GENERAL_DOMAINS = frozenset(_CFG["layer_domains"]["glucose"])

# Minimum candidates reserved per active specific domain in the 20-item pool.
_SPECIFIC_DOMAIN_FLOOR = 3

# Priority order used both to size reserved quotas fairly and to decide which
# domains keep their top-k safety-floor guarantee if slots run out.
_DOMAIN_PRIORITY = _CFG["condition_priority"]


def _priority_sorted(domains: list[str]) -> list[str]:
    order = {d: i for i, d in enumerate(_DOMAIN_PRIORITY)}
    return sorted(domains, key=lambda d: order.get(d, len(order)))


def retrieve(
    state: PatientState,
    collection,
    embedder,
    reranker,
    call_index: int = 0,
    n_candidates: int = 20,
    top_k: int = 5,
    safety_floor: bool = True,
    specific_domain_floor: int = _SPECIFIC_DOMAIN_FLOOR,
    log: bool = True,
    log_path: str = "logs/iter2_runs.jsonl",
) -> list[RetrievedChunk]:
    spec = build_query(state, call_index)
    vec = embed_query(spec.query_text, embedder)

    specific_domains = _priority_sorted(
        [d for d in spec.active_domains if d not in _GENERAL_DOMAINS]
    )
    general_domains = [d for d in spec.active_domains if d in _GENERAL_DOMAINS]

    # DOMAIN-QUOTA RETRIEVAL: query each specific (condition/obesity) domain
    # separately so its chunks can't be outweighed by the much larger general
    # pool, then fill whatever budget remains from the general domains.
    candidates: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    def _add(chunks: list[RetrievedChunk]) -> int:
        added = 0
        for c in chunks:
            if c.chunk_id in seen_ids:
                logger.warning("Duplicate chunk_id across domain queries: %s", c.chunk_id)
                continue
            seen_ids.add(c.chunk_id)
            candidates.append(c)
            added += 1
        return added

    reserved_n = min(
        specific_domain_floor,
        max(1, n_candidates // (len(specific_domains) + 1)),
    ) if specific_domains else 0

    reserved_total = 0
    for dom in specific_domains:
        reserved_total += _add(vs_query(collection, vec, [dom], n_results=reserved_n))

    remaining = max(n_candidates - reserved_total, 0)
    if general_domains and remaining:
        _add(vs_query(collection, vec, general_domains, n_results=remaining))

    ranked = reranker.rerank(spec.query_text, candidates, top_k=top_k)

    # CLINICAL SAFETY FLOOR: every active specific domain (ckd, pregnancy,
    # cvd, hypertension, obesity) must appear at least once in the final
    # top-k, not just the single highest-priority one. Protect slots already
    # satisfying a specific domain so a later swap can't evict an earlier one.
    if safety_floor and specific_domains:
        protected_domains = {c.domain for c in ranked} & set(specific_domains)
        for dom in specific_domains:
            if dom in protected_domains:
                continue
            pool = [c for c in candidates if c.domain == dom]
            if not pool:
                continue
            best = max(pool, key=lambda c: c.rerank_score)

            unprotected_idxs = [
                i for i, c in enumerate(ranked) if c.domain not in protected_domains
            ]
            if not unprotected_idxs:
                break  # top_k too small to guarantee every active domain
            worst_idx = min(unprotected_idxs, key=lambda i: ranked[i].rerank_score)
            ranked[worst_idx] = best
            protected_domains.add(dom)

    if log:
        _log(log_path, state, spec, candidates, ranked, call_index)
    return ranked


def _log(path, state, spec, candidates, ranked, call_index):
    rec = {
        "ts": time.time(),
        "iteration": 2,
        "call_index": call_index,
        "patient_state": state.model_dump(),
        "query_text": spec.query_text,
        "active_domains": spec.active_domains,
        "signals_used": spec.signals_used,
        "n_candidates": len(candidates),
        "candidate_ids": [c.chunk_id for c in candidates],
        "topk": [
            {
                "chunk_id": c.chunk_id,
                "domain": c.domain,
                "distance": round(c.distance, 4),
                "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
            }
            for c in ranked
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
