"""
Automated comparison of generic pooled RAG and the proposed condition-aware RAG.

The evaluation uses stored domains and metadata tags only. It does not call GPT
and does not generate meals.

Run from the project root:

    python scripts/evaluate_retrieval_tags.py \
        --cases-dir data/retrieval_eval_cases \
        --output-dir results/retrieval_tag_eval

Outputs:
- retrieved_chunks.csv
- case_metrics.csv
- summary_metrics.csv
- coverage_by_context.csv
- automated_report.md
- spot_check_sample.csv

This is a technical metadata-alignment evaluation, not clinical validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

# Allow this script to import the project's src package when executed as:
# python scripts/evaluate_retrieval_tags.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.input.patient_profile import PatientProfile
from src.rag.embedder import Embedder
from src.rag.embed_query import embed_query
from src.rag.models import PatientState, RetrievedChunk
from src.rag.query_builder import build_query, _CFG
from src.rag.reranker import Reranker
from src.rag.retrieve import retrieve
from src.rag.vector_store import get_collection
from src.rag.vector_store import query as vs_query


_SETTINGS = load_settings()
DEFAULT_EMBEDDER = _SETTINGS["embedding"]["model_name"]
DEFAULT_RERANKER = _SETTINGS["reranker"]["model"]
DEFAULT_PERSIST_DIR = _SETTINGS["vector_store"]["persist_dir"]
DEFAULT_COLLECTION = _SETTINGS["vector_store"]["collection_name"]

GENERAL_DOMAINS = frozenset(_CFG["layer_domains"]["glucose"])


def _all_configured_domains() -> list[str]:
    domains: set[str] = set()
    for values in _CFG["layer_domains"].values():
        domains.update(values)
    return sorted(domains)


ALL_CONFIGURED_DOMAINS = _all_configured_domains()


_CONDITION_ALIASES: dict[str, str | None] = {
    "ckd": "ckd",
    "chronic_kidney_disease": "ckd",
    "chronic kidney disease": "ckd",
    "kidney_disease": "ckd",
    "kidney disease": "ckd",
    "cvd": "cvd",
    "cardiovascular_disease": "cvd",
    "cardiovascular disease": "cvd",
    "hypertension": "cvd",
    "high_blood_pressure": "cvd",
    "high blood pressure": "cvd",
    "pregnancy": "pregnancy",
    "pregnant": "pregnancy",
    "obesity": None,
}


def _normalize(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _family(value: Any) -> str:
    value = _normalize(value)

    if any(token in value for token in ("ckd", "kidney", "renal")):
        return "ckd"
    if any(token in value for token in (
        "cvd", "cardio", "heart", "hypertension", "blood_pressure"
    )):
        return "cvd"
    if any(token in value for token in ("pregnan", "maternal", "gestation")):
        return "pregnancy"
    if any(token in value for token in (
        "obesity", "overweight", "weight_management", "weight_reduction"
    )):
        return "weight"
    if any(token in value for token in (
        "nutrition", "glycemic", "glucose", "diabetes", "type2"
    )):
        return "general"
    return value


def _parse_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, tuple):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return [str(item) for item in loaded]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in text.split(",") if part.strip()]
    return [str(value)]


def _patient_bmi(patient: PatientProfile) -> float:
    bmi = getattr(patient, "bmi", None)
    if bmi is not None:
        return float(bmi)
    return float(patient.weight) / ((float(patient.height) / 100.0) ** 2)


def _to_patient_state(patient: PatientProfile, glucose_trend: str) -> PatientState:
    mapped: set[str] = set()

    for condition in patient.conditions:
        key = _normalize(condition)
        mapped_condition = _CONDITION_ALIASES.get(key)
        if mapped_condition:
            mapped.add(mapped_condition)

    return PatientState(
        glucose_trend=glucose_trend,
        meal_type=patient.requested_meal_type,
        conditions=sorted(mapped),
        bmi_high=_patient_bmi(patient) >= 30.0,
    )


def _required_concepts(state: PatientState) -> list[str]:
    concepts = list(state.conditions)
    if state.bmi_high:
        concepts.append("weight")
    return sorted(set(concepts))


def _generic_query(meal_type: str) -> str:
    return (
        "Evidence-based nutrition guidance for type 2 diabetes "
        f"for a {meal_type} meal."
    )


def retrieve_generic_baseline(
    state: PatientState,
    collection,
    embedder: Embedder,
    reranker: Reranker,
    n_candidates: int,
    top_k: int,
) -> tuple[str, list[str], list[RetrievedChunk]]:
    query_text = _generic_query(state.meal_type)
    vector = embed_query(query_text, embedder)

    candidates = vs_query(
        collection,
        vector,
        ALL_CONFIGURED_DOMAINS,
        n_results=n_candidates,
    )

    ranked = reranker.rerank(query_text, candidates, top_k=top_k)
    return query_text, ALL_CONFIGURED_DOMAINS, ranked


def retrieve_proposed(
    state: PatientState,
    collection,
    embedder: Embedder,
    reranker: Reranker,
    n_candidates: int,
    top_k: int,
) -> tuple[str, list[str], list[RetrievedChunk]]:
    spec = build_query(state, call_index=0)

    ranked = retrieve(
        state,
        collection,
        embedder,
        reranker,
        call_index=0,
        n_candidates=n_candidates,
        top_k=top_k,
        safety_floor=True,
        log=False,
    )

    return spec.query_text, spec.active_domains, ranked


def _metadata_values(chunk: RetrievedChunk) -> dict[str, list[str]]:
    metadata = chunk.metadata or {}
    return {
        "condition_tags": _parse_list(metadata.get("condition_tags")),
        "nutrition_tags": _parse_list(metadata.get("nutrition_tags")),
        "glucose_tags": _parse_list(metadata.get("glucose_tags")),
        "meal_type_tags": _parse_list(metadata.get("meal_type_tags")),
        "fixed_signals": _parse_list(metadata.get("fixed_signals")),
        "variable_signals": _parse_list(metadata.get("variable_signals")),
    }


def _chunk_families(chunk: RetrievedChunk) -> set[str]:
    tags = _metadata_values(chunk)
    values: list[str] = [chunk.domain]
    values.extend(tags["condition_tags"])
    values.extend(tags["nutrition_tags"])
    values.extend(tags["fixed_signals"])
    values.extend(tags["variable_signals"])
    return {_family(value) for value in values if str(value).strip()}


def _matched_concepts(
    chunk: RetrievedChunk,
    required_concepts: Iterable[str],
) -> list[str]:
    families = _chunk_families(chunk)
    matches = [
        concept for concept in required_concepts
        if _family(concept) in families
    ]
    return sorted(set(matches))


def _is_general_guidance(chunk: RetrievedChunk) -> bool:
    if chunk.domain in GENERAL_DOMAINS:
        return True

    metadata = chunk.metadata or {}
    condition_tags = {
        _normalize(v) for v in _parse_list(metadata.get("condition_tags"))
    }
    return bool(condition_tags & {
        "type2_diabetes", "type_2_diabetes", "diabetes",
        "no_additional_condition",
    })


def _meal_tag_match(chunk: RetrievedChunk, meal_type: str) -> bool:
    tags = {
        _normalize(v) for v in _parse_list(
            (chunk.metadata or {}).get("meal_type_tags")
        )
    }
    return _normalize(meal_type) in tags or "any" in tags


def _glucose_tag_match(chunk: RetrievedChunk, glucose_trend: str) -> bool:
    tags = {
        _normalize(v) for v in _parse_list(
            (chunk.metadata or {}).get("glucose_tags")
        )
    }
    return _normalize(glucose_trend) in tags or "not_specific" in tags


def _automatic_relevance(
    chunk: RetrievedChunk,
    required_concepts: list[str],
) -> tuple[int, list[str], bool]:
    """
    2 = domain/tags directly match an active clinical concept
    1 = general diabetes/glycemic nutrition guidance
    0 = neither
    """
    matches = _matched_concepts(chunk, required_concepts)
    general = _is_general_guidance(chunk)

    if matches:
        return 2, matches, general
    if general:
        return 1, [], True
    return 0, [], False


def _duplicate_recommendation_rate(chunks: list[RetrievedChunk]) -> float:
    ids = [
        str(c.metadata.get("recommendation_id")).strip()
        for c in chunks
        if c.metadata.get("recommendation_id")
    ]
    if not chunks:
        return 0.0
    counts = Counter(ids)
    duplicate_excess = sum(max(count - 1, 0) for count in counts.values())
    return duplicate_excess / len(chunks)


def _dcg(relevances: list[int]) -> float:
    return sum(
        ((2 ** rel) - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances, start=1)
    )


def _ndcg(relevances: list[int], pooled_relevances: list[int], k: int) -> float:
    dcg = _dcg(relevances[:k])
    ideal = sorted(pooled_relevances, reverse=True)[:k]
    idcg = _dcg(ideal)
    return dcg / idcg if idcg > 0 else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _bootstrap_difference_ci(
    baseline: list[float],
    proposed: list[float],
    n_boot: int = 5000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    if len(baseline) != len(proposed):
        raise ValueError("Paired lists must have equal length.")
    if not baseline:
        return 0.0, 0.0, 0.0

    diffs = [p - b for b, p in zip(baseline, proposed)]
    observed = _mean(diffs)
    rng = random.Random(seed)
    boot = []
    n = len(diffs)

    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot.append(_mean(sample))

    boot.sort()
    low = boot[int(0.025 * (n_boot - 1))]
    high = boot[int(0.975 * (n_boot - 1))]
    return observed, low, high


def _exact_mcnemar_p(baseline: list[int], proposed: list[int]) -> float:
    b = sum(1 for x, y in zip(baseline, proposed) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(baseline, proposed) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0

    smaller = min(b, c)
    tail = sum(math.comb(n, i) for i in range(smaller + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _load_cases(cases_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(cases_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No JSON cases found in {cases_dir}")

    cases = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))

        if "patient" in payload:
            patient_payload = payload["patient"]
            case_id = payload.get("case_id", path.stem)
            case_group = payload.get("case_group", "unspecified")
            trend = payload["glucose_trend"]
        else:
            patient_payload = payload
            case_id = payload.get("patient_id", path.stem)
            case_group = "unspecified"
            trend = payload.get("glucose_trend")
            if trend is None:
                raise ValueError(
                    f"{path.name}: include glucose_trend or use the nested "
                    "{'patient': ..., 'glucose_trend': ...} format."
                )

        cases.append({
            "case_id": case_id,
            "case_group": case_group,
            "glucose_trend": trend,
            "patient": PatientProfile(**patient_payload),
            "source_file": path.name,
        })

    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare generic pooled RAG with condition-aware RAG "
            "using stored metadata tags."
        )
    )
    parser.add_argument("--cases-dir", default="data/retrieval_eval_cases")
    parser.add_argument("--output-dir", default="results/retrieval_tag_eval")
    parser.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    parser.add_argument("--reranker", default=DEFAULT_RERANKER)
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--spot-check-size", type=int, default=30)
    args = parser.parse_args()

    cases_dir = Path(args.cases_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models and vector store...")
    embedder = Embedder(args.embedder)
    reranker = Reranker(args.reranker)
    collection = get_collection(args.persist_dir, args.collection)
    cases = _load_cases(cases_dir)

    retrieved_rows: list[dict[str, Any]] = []
    case_records: list[dict[str, Any]] = []

    for index, case in enumerate(cases, start=1):
        patient: PatientProfile = case["patient"]
        state = _to_patient_state(patient, case["glucose_trend"])
        required = _required_concepts(state)

        print(
            f"[{index:02d}/{len(cases):02d}] {case['case_id']} "
            f"| group={case['case_group']} | required={required or ['none']}"
        )

        methods = {}

        b_query, b_domains, b_chunks = retrieve_generic_baseline(
            state,
            collection,
            embedder,
            reranker,
            n_candidates=args.n_candidates,
            top_k=args.top_k,
        )
        methods["baseline_generic_pooled"] = {
            "query": b_query,
            "domains": b_domains,
            "chunks": b_chunks,
        }

        p_query, p_domains, p_chunks = retrieve_proposed(
            state,
            collection,
            embedder,
            reranker,
            n_candidates=args.n_candidates,
            top_k=args.top_k,
        )
        methods["proposed_condition_aware"] = {
            "query": p_query,
            "domains": p_domains,
            "chunks": p_chunks,
        }

        pooled_scores: list[int] = []
        seen_pool_ids: set[str] = set()

        for method_data in methods.values():
            for chunk in method_data["chunks"]:
                if chunk.chunk_id in seen_pool_ids:
                    continue
                score, _, _ = _automatic_relevance(chunk, required)
                pooled_scores.append(score)
                seen_pool_ids.add(chunk.chunk_id)

        for method_name, method_data in methods.items():
            chunks: list[RetrievedChunk] = method_data["chunks"]
            relevances: list[int] = []
            represented: set[str] = set()
            general_present = False
            meal_matches = 0
            glucose_matches = 0

            for rank, chunk in enumerate(chunks, start=1):
                score, matches, is_general = _automatic_relevance(
                    chunk,
                    required,
                )
                relevances.append(score)
                represented.update(matches)
                general_present = general_present or is_general
                meal_matches += int(_meal_tag_match(chunk, state.meal_type))
                glucose_matches += int(
                    _glucose_tag_match(chunk, state.glucose_trend)
                )

                metadata = chunk.metadata or {}
                parsed = _metadata_values(chunk)

                retrieved_rows.append({
                    "case_id": case["case_id"],
                    "case_group": case["case_group"],
                    "patient_id": patient.patient_id,
                    "method": method_name,
                    "rank": rank,
                    "meal_type": state.meal_type,
                    "glucose_trend": state.glucose_trend,
                    "patient_conditions": "|".join(patient.conditions),
                    "bmi": round(_patient_bmi(patient), 2),
                    "required_concepts": "|".join(required),
                    "query_text": method_data["query"],
                    "active_domains": "|".join(method_data["domains"]),
                    "chunk_id": chunk.chunk_id,
                    "domain": chunk.domain,
                    "recommendation_id": metadata.get("recommendation_id", ""),
                    "organization": metadata.get("organization", ""),
                    "document_title": metadata.get("document_title", ""),
                    "section_title": metadata.get("section_title", ""),
                    "page_number": (
                        metadata.get("page_number")
                        or metadata.get("page")
                        or ""
                    ),
                    "condition_tags": "|".join(parsed["condition_tags"]),
                    "nutrition_tags": "|".join(parsed["nutrition_tags"]),
                    "glucose_tags": "|".join(parsed["glucose_tags"]),
                    "meal_type_tags": "|".join(parsed["meal_type_tags"]),
                    "automatic_relevance": score,
                    "matched_concepts": "|".join(matches),
                    "general_guidance": int(is_general),
                    "meal_tag_match": int(
                        _meal_tag_match(chunk, state.meal_type)
                    ),
                    "glucose_tag_match": int(
                        _glucose_tag_match(chunk, state.glucose_trend)
                    ),
                    "vector_distance": round(chunk.distance, 6),
                    "rerank_score": (
                        round(chunk.rerank_score, 6)
                        if chunk.rerank_score is not None
                        else ""
                    ),
                    "chunk_text": chunk.text,
                })

            if required:
                condition_coverage: float | str = (
                    len(represented) / len(required)
                )
                full_coverage: int | str = int(
                    set(required).issubset(represented)
                )
            else:
                condition_coverage = ""
                full_coverage = ""

            case_records.append({
                "case_id": case["case_id"],
                "case_group": case["case_group"],
                "patient_id": patient.patient_id,
                "method": method_name,
                "required_concepts": "|".join(required),
                "represented_concepts": "|".join(sorted(represented)),
                "precision_at_5": (
                    sum(1 for rel in relevances if rel > 0) / len(relevances)
                    if relevances else 0.0
                ),
                "ndcg_at_5": _ndcg(
                    relevances,
                    pooled_scores,
                    args.top_k,
                ),
                "condition_coverage": condition_coverage,
                "full_coverage": full_coverage,
                "general_nutrition_retention": int(general_present),
                "meal_tag_match_rate": (
                    meal_matches / len(chunks) if chunks else 0.0
                ),
                "glucose_tag_match_rate": (
                    glucose_matches / len(chunks) if chunks else 0.0
                ),
                "repeated_recommendation_rate": (
                    _duplicate_recommendation_rate(chunks)
                ),
            })

    chunk_fields = [
        "case_id", "case_group", "patient_id", "method", "rank",
        "meal_type", "glucose_trend", "patient_conditions", "bmi",
        "required_concepts", "query_text", "active_domains", "chunk_id",
        "domain", "recommendation_id", "organization", "document_title",
        "section_title", "page_number", "condition_tags", "nutrition_tags",
        "glucose_tags", "meal_type_tags", "automatic_relevance",
        "matched_concepts", "general_guidance", "meal_tag_match",
        "glucose_tag_match", "vector_distance", "rerank_score", "chunk_text",
    ]

    case_fields = [
        "case_id", "case_group", "patient_id", "method",
        "required_concepts", "represented_concepts", "precision_at_5",
        "ndcg_at_5", "condition_coverage", "full_coverage",
        "general_nutrition_retention", "meal_tag_match_rate",
        "glucose_tag_match_rate", "repeated_recommendation_rate",
    ]

    _write_csv(
        output_dir / "retrieved_chunks.csv",
        retrieved_rows,
        chunk_fields,
    )
    _write_csv(
        output_dir / "case_metrics.csv",
        case_records,
        case_fields,
    )

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in case_records:
        by_method[row["method"]].append(row)

    baseline_rows = {
        row["case_id"]: row
        for row in by_method["baseline_generic_pooled"]
    }
    proposed_rows = {
        row["case_id"]: row
        for row in by_method["proposed_condition_aware"]
    }
    common_ids = sorted(set(baseline_rows) & set(proposed_rows))

    continuous_metrics = [
        "precision_at_5",
        "ndcg_at_5",
        "general_nutrition_retention",
        "meal_tag_match_rate",
        "glucose_tag_match_rate",
        "repeated_recommendation_rate",
    ]

    summary_rows: list[dict[str, Any]] = []

    for metric in continuous_metrics:
        b = [float(baseline_rows[c][metric]) for c in common_ids]
        p = [float(proposed_rows[c][metric]) for c in common_ids]
        diff, low, high = _bootstrap_difference_ci(b, p)

        row = {
            "metric": metric,
            "baseline_mean": round(_mean(b), 4),
            "proposed_mean": round(_mean(p), 4),
            "difference_proposed_minus_baseline": round(diff, 4),
            "bootstrap_95ci_low": round(low, 4),
            "bootstrap_95ci_high": round(high, 4),
            "mcnemar_p": "",
        }

        if metric == "general_nutrition_retention":
            row["mcnemar_p"] = round(
                _exact_mcnemar_p(
                    [int(x) for x in b],
                    [int(x) for x in p],
                ),
                6,
            )

        summary_rows.append(row)

    condition_ids = [
        case_id for case_id in common_ids
        if str(baseline_rows[case_id]["required_concepts"]).strip()
    ]

    for metric in ("condition_coverage", "full_coverage"):
        b = [float(baseline_rows[c][metric]) for c in condition_ids]
        p = [float(proposed_rows[c][metric]) for c in condition_ids]
        diff, low, high = _bootstrap_difference_ci(b, p)

        row = {
            "metric": metric,
            "baseline_mean": round(_mean(b), 4),
            "proposed_mean": round(_mean(p), 4),
            "difference_proposed_minus_baseline": round(diff, 4),
            "bootstrap_95ci_low": round(low, 4),
            "bootstrap_95ci_high": round(high, 4),
            "mcnemar_p": "",
        }

        if metric == "full_coverage":
            row["mcnemar_p"] = round(
                _exact_mcnemar_p(
                    [int(x) for x in b],
                    [int(x) for x in p],
                ),
                6,
            )

        summary_rows.append(row)

    summary_fields = [
        "metric", "baseline_mean", "proposed_mean",
        "difference_proposed_minus_baseline",
        "bootstrap_95ci_low", "bootstrap_95ci_high", "mcnemar_p",
    ]
    _write_csv(
        output_dir / "summary_metrics.csv",
        summary_rows,
        summary_fields,
    )

    coverage_rows = []
    groups = sorted({row["case_group"] for row in case_records})

    for group in groups:
        for method in (
            "baseline_generic_pooled",
            "proposed_condition_aware",
        ):
            rows = [
                row for row in by_method[method]
                if row["case_group"] == group
                and str(row["required_concepts"]).strip()
            ]
            if not rows:
                continue
            coverage_rows.append({
                "case_group": group,
                "method": method,
                "number_of_cases": len(rows),
                "mean_condition_coverage": round(
                    _mean([float(row["condition_coverage"]) for row in rows]),
                    4,
                ),
                "full_coverage_rate": round(
                    _mean([float(row["full_coverage"]) for row in rows]),
                    4,
                ),
                "mean_precision_at_5": round(
                    _mean([float(row["precision_at_5"]) for row in rows]),
                    4,
                ),
            })

    _write_csv(
        output_dir / "coverage_by_context.csv",
        coverage_rows,
        [
            "case_group", "method", "number_of_cases",
            "mean_condition_coverage", "full_coverage_rate",
            "mean_precision_at_5",
        ],
    )

    rng = random.Random(2026)
    sample_size = min(args.spot_check_size, len(retrieved_rows))
    sample_rows = [dict(row) for row in rng.sample(retrieved_rows, sample_size)]
    for number, row in enumerate(sample_rows, start=1):
        row["audit_id"] = f"AUDIT-{number:03d}"

    _write_csv(
        output_dir / "spot_check_sample.csv",
        sample_rows,
        ["audit_id"] + chunk_fields,
    )

    summary_lookup = {row["metric"]: row for row in summary_rows}

    def pct(metric: str, field: str) -> str:
        return f"{float(summary_lookup[metric][field]) * 100:.1f}%"

    report = f"""# Automated Tag-Based Retrieval Evaluation

## Design

- Cases: {len(cases)}
- Methods: generic pooled baseline and proposed condition-aware RAG
- Candidate pool: {args.n_candidates}
- Final passages: top-{args.top_k}
- Embedding model: {args.embedder}
- Reranker: {args.reranker}
- GPT calls: none
- Scoring source: stored domains and metadata tags

## Overall results

| Metric | Baseline | Proposed | Difference |
|---|---:|---:|---:|
| Precision@5 | {pct('precision_at_5', 'baseline_mean')} | {pct('precision_at_5', 'proposed_mean')} | {float(summary_lookup['precision_at_5']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| nDCG@5 | {float(summary_lookup['ndcg_at_5']['baseline_mean']):.3f} | {float(summary_lookup['ndcg_at_5']['proposed_mean']):.3f} | {float(summary_lookup['ndcg_at_5']['difference_proposed_minus_baseline']):+.3f} |
| Mean condition coverage | {pct('condition_coverage', 'baseline_mean')} | {pct('condition_coverage', 'proposed_mean')} | {float(summary_lookup['condition_coverage']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| Full-coverage rate | {pct('full_coverage', 'baseline_mean')} | {pct('full_coverage', 'proposed_mean')} | {float(summary_lookup['full_coverage']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| General nutrition retention | {pct('general_nutrition_retention', 'baseline_mean')} | {pct('general_nutrition_retention', 'proposed_mean')} | {float(summary_lookup['general_nutrition_retention']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| Meal-tag match rate | {pct('meal_tag_match_rate', 'baseline_mean')} | {pct('meal_tag_match_rate', 'proposed_mean')} | {float(summary_lookup['meal_tag_match_rate']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| Glucose-tag match rate | {pct('glucose_tag_match_rate', 'baseline_mean')} | {pct('glucose_tag_match_rate', 'proposed_mean')} | {float(summary_lookup['glucose_tag_match_rate']['difference_proposed_minus_baseline']) * 100:+.1f} pp |
| Repeated recommendation rate | {pct('repeated_recommendation_rate', 'baseline_mean')} | {pct('repeated_recommendation_rate', 'proposed_mean')} | {float(summary_lookup['repeated_recommendation_rate']['difference_proposed_minus_baseline']) * 100:+.1f} pp |

## Automated interpretation

The proposed method is technically better aligned with the patient context when
it improves condition coverage and full coverage without a substantial reduction
in Precision@5, nDCG@5, or general nutrition retention.

A high full-coverage result alone is not sufficient because the proposed method
contains a clinical safety-floor mechanism. Coverage should therefore be
interpreted together with relevance and retention metrics.

## Statistical outputs

Paired bootstrap 95% confidence intervals are provided in `summary_metrics.csv`.
Exact McNemar p-values are included for binary full coverage and general
nutrition retention.

## Required caution

This evaluation verifies alignment between patient requirements and the stored
domains/tags attached to retrieved passages. It does not independently verify
that the passage text is clinically correct. It should be described as an
automated technical and metadata-based retrieval evaluation, not clinical
validation.
"""

    (output_dir / "automated_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\nEvaluation completed.")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
