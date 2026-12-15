"""Pydantic models for the iteration-2 retrieval pipeline."""

from __future__ import annotations
from pydantic import BaseModel, Field


class PatientState(BaseModel):
    glucose_trend: str                              # rising | falling | stable | severe_hyperglycemia
    meal_type: str                                  # breakfast | lunch | dinner | snack
    conditions: list[str] = Field(default_factory=list)  # subset of {ckd, cvd, pregnancy}
    bmi_high: bool = False


class QuerySpec(BaseModel):
    query_text: str
    active_domains: list[str]
    condition_priority: list[str]                   # active conditions, priority-ordered
    signals_used: dict                              # {layer: variable_signal} for logging/repro


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    domain: str
    distance: float                                 # cosine distance from Chroma
    rerank_score: float | None = None
    metadata: dict
