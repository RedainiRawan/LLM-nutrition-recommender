"""LLM+RAG arm: retrieval-augmented meal recommendation (Iteration 2)."""

from __future__ import annotations
import json
import time
import uuid
from functools import partial
from pathlib import Path

from src.input.patient_profile import PatientProfile
from src.input import input_validator
from src.glucose import glucose_predictor
from src.glucose.glucose_predictor import GlucosePrediction
from src.rag.models import PatientState
from src.rag.query_builder import build_query
from src.rag.retrieve import retrieve
from src.rag.prompt_builder import format_guidelines
from src.generation.prompt_builder import build_prompt
from src.generation.meal_generator import generate_meals
from src.validation.safety_config import load_safety_config
from src.validation.safety_retry import (
    safety_result_to_dict,
)
from src.pipeline import run_generation
from src.config import load_settings

# Mapping from PatientProfile condition strings to PatientState domain keys.
_COND_MAP: dict[str, str | None] = {
    "chronic_kidney_disease": "ckd",
    "cardiovascular_disease": "cvd",
    "hypertension": "cvd",
    "pregnancy": "pregnancy",
    "obesity": None,
}


def _to_patient_state(
    patient: PatientProfile,
    glucose_pred: GlucosePrediction,
) -> PatientState:
    conds = list({_COND_MAP[c] for c in patient.conditions if _COND_MAP.get(c)})
    return PatientState(
        glucose_trend=glucose_pred.trend,
        meal_type=patient.requested_meal_type,
        conditions=conds,
        bmi_high=patient.bmi >= 30.0,
    )


def recommend_meal_iter2(
    patient: PatientProfile,
    collection,
    embedder,
    reranker,
    call_index: int = 0,
    top_k: int | None = None,
    log_path: str = "logs/iter2_runs.jsonl",
    *,
    apply_safety: bool = False,
    max_regenerations: int = 2,
    provider: str | None = None,
) -> dict:
    """LLM+RAG arm with optional safety filtering and regeneration.

    `apply_safety=False` preserves the raw research arm. Set it to True for the
    runtime path that filters unsafe candidates and regenerates only when all
    three candidates are rejected.

    `provider` selects an LLM provider from settings.yaml::llm.providers (e.g.
    "openai", "openrouter"); omitted, it uses the configured default. Only
    evaluation/comparison callers pass this — production call sites don't.
    """
    run_id = str(uuid.uuid4())
    validated = input_validator.validate(patient)
    glucose_pred = glucose_predictor.predict(validated)
    generator = partial(generate_meals, provider=provider)

    # Hypoglycemia should not proceed to retrieval or normal meal generation.
    if apply_safety:
        safety_config = load_safety_config()
        if (
            safety_config.policy.hypo_short_circuits
            and validated.current_glucose
            <= safety_config.glucose_aware.hypo_threshold
        ):
            outcome = run_generation(
                validated, glucose_pred, "", generator,
                safety_config=safety_config, max_regenerations=max_regenerations,
            )
            response = outcome.response(validated, glucose_pred, "2_llm_rag_with_safety")
            response.update(run_id=run_id, retrieval=None)
            return response

    retrieval_config = load_settings()["retrieval"]
    top_k = retrieval_config["top_k"] if top_k is None else top_k
    state = _to_patient_state(validated, glucose_pred)
    spec = build_query(state, call_index)
    chunks = retrieve(
        state,
        collection,
        embedder,
        reranker,
        call_index=call_index,
        top_k=top_k,
        n_candidates=retrieval_config["n_candidates"],
        safety_floor=retrieval_config["safety_floor"],
        log=False,
    )
    guidelines = format_guidelines(chunks)
    prompt = build_prompt(validated, glucose_pred, guidelines=guidelines)

    outcome = run_generation(
        validated, glucose_pred, prompt, generator,
        safety_config=safety_config if apply_safety else None,
        max_regenerations=max_regenerations,
    )
    if outcome.generation is None:
        raise RuntimeError("Expected a generation attempt outside hypoglycemia.")
    safety_payload = safety_result_to_dict(outcome.safety) if outcome.safety else None
    _log_run(
        log_path, run_id, call_index, validated, glucose_pred,
        state, spec, chunks, outcome.prompt, outcome.generation,
        safety=safety_payload,
        generation_attempts=len(outcome.safety.attempts) if outcome.safety else 1,
        total_tokens=outcome.tokens,
        total_latency_ms=outcome.latency_ms,
    )
    response = outcome.response(
        validated, glucose_pred,
        "2_llm_rag_with_safety" if apply_safety else "2_llm_rag",
    )
    response.update({
        "run_id": run_id,
        "retrieval": {
            "query_text": spec.query_text,
            "active_domains": spec.active_domains,
            "signals_used": spec.signals_used,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "domain": chunk.domain,
                    "recommendation_id": chunk.metadata.get("recommendation_id"),
                    "rerank_score": (
                        round(chunk.rerank_score, 4)
                        if chunk.rerank_score is not None
                        else None
                    ),
                }
                for chunk in chunks
            ],
        }
    })
    return response


def recommend_meal_iter2_safe(
    patient: PatientProfile,
    collection,
    embedder,
    reranker,
    call_index: int = 0,
    top_k: int | None = None,
    log_path: str = "logs/iter2_runs.jsonl",
    *,
    max_regenerations: int = 2,
    provider: str | None = None,
) -> dict:
    """Convenience wrapper for the production-safe Iteration-2 path."""
    return recommend_meal_iter2(
        patient,
        collection,
        embedder,
        reranker,
        call_index=call_index,
        top_k=top_k,
        log_path=log_path,
        apply_safety=True,
        max_regenerations=max_regenerations,
        provider=provider,
    )


def _log_run(
    path,
    run_id,
    call_index,
    patient,
    glucose_pred,
    state,
    spec,
    chunks,
    prompt,
    result,
    *,
    safety=None,
    generation_attempts: int = 1,
    total_tokens: dict | None = None,
    total_latency_ms: float | None = None,
):
    rec = {
        "ts": time.time(),
        "iteration": "2_llm_rag" if safety is None else "2_llm_rag_with_safety",
        "run_id": run_id,
        "call_index": call_index,
        "patient_id": patient.patient_id,
        "input": patient.model_dump(),
        "patient_state": state.model_dump(),
        "glucose_prediction": glucose_pred.model_dump(),
        "query_text": spec.query_text,
        "active_domains": spec.active_domains,
        "signals_used": spec.signals_used,
        "retrieved": [
            {
                "chunk_id": chunk.chunk_id,
                "domain": chunk.domain,
                "recommendation_id": chunk.metadata.get("recommendation_id"),
                "grade": chunk.metadata.get("grade"),
                "rerank_score": (
                    round(chunk.rerank_score, 4)
                    if chunk.rerank_score is not None
                    else None
                ),
            }
            for chunk in chunks
        ],
        "prompt": prompt,
        "llm_raw": result.raw_output,
        "meals": [meal.model_dump() for meal in result.meals],
        "latency_ms": round(result.latency_ms if total_latency_ms is None else total_latency_ms, 1),
        "tokens": result.tokens if total_tokens is None else total_tokens,
        "model": result.model,
        "generation_attempts": generation_attempts,
    }
    if safety is not None:
        rec["safety"] = safety

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file_handle:
        file_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
