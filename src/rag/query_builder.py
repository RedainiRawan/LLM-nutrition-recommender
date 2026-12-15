"""Rule-based query construction from patient signals for RAG retrieval."""

from __future__ import annotations
import yaml
from pathlib import Path
from src.rag.models import PatientState, QuerySpec

_SIGNALS_PATH = Path(__file__).parent.parent.parent / "config" / "signals.yaml"
_CFG: dict = yaml.safe_load(_SIGNALS_PATH.read_text(encoding="utf-8"))


def _rotate(options: list[str], call_index: int) -> str:
    return options[call_index % len(options)]


def build_query(state: PatientState, call_index: int = 0) -> QuerySpec:
    """Build a QuerySpec from a PatientState using deterministic signal rotation.

    call_index is the per-session retrieval counter — incrementing it rotates
    variable signals so different chunks surface across meals in one session.
    """
    cfg = _CFG
    parts: list[str] = [cfg["base_query"].format(meal_type=state.meal_type)]
    domains: list[str] = list(cfg["layer_domains"]["glucose"])  # always active
    signals: dict = {}

    # Layer 1 — glucose (always)
    gcase = cfg["glucose_cases"][state.glucose_trend]
    parts += gcase["fixed"]
    sig = _rotate(gcase["variable"], call_index)
    parts.append(sig)
    signals["glucose"] = sig

    # Layer 2 — weight (conditional)
    if state.bmi_high:
        domains += cfg["layer_domains"]["weight"]
        parts += cfg["weight_case"]["fixed"]
        sig = _rotate(cfg["weight_case"]["variable"], call_index)
        parts.append(sig)
        signals["weight"] = sig

    # Layer 3 — clinical override (priority-ordered)
    conds = [c for c in cfg["condition_priority"] if c in set(state.conditions)]
    for cond in conds:
        domains += cfg["layer_domains"][cond]
        oc = cfg["override_cases"][cond]
        parts += oc["fixed"]
        sig = _rotate(oc["variable"], call_index)
        parts.append(sig)
        signals[cond] = sig

    return QuerySpec(
        query_text=", ".join(parts),
        active_domains=sorted(set(domains)),
        condition_priority=conds,
        signals_used=signals,
    )
