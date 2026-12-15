"""Append-only JSONL logger for Iteration 1 pipeline runs."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.generation.meal_schema import Meal
from src.glucose.glucose_predictor import GlucosePrediction
from src.input.patient_profile import PatientProfile

_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
_LOG_FILE = _LOG_DIR / "iter1_runs.jsonl"

logger = logging.getLogger(__name__)


def log_run(
    patient: PatientProfile,
    glucose_pred: GlucosePrediction,
    prompt: str,
    raw_llm_output: str,
    parsed_meals: list[Meal],
    latency_ms: float,
    tokens: dict,
    model: str,
    errors: list[str] | None = None,
) -> None:
    """Append one JSONL record to logs/iter1_runs.jsonl.

    This log file is the baseline dataset for the Iteration 2/3 comparisons
    in Component 7. Losing it means re-running Iteration 1 at cost.
    """
    _LOG_DIR.mkdir(exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "patient_id": patient.patient_id,
        "iteration": "1_llm_only",
        "input": patient.model_dump(),
        "glucose_prediction": glucose_pred.model_dump(),
        "prompt": prompt,
        "raw_llm_output": raw_llm_output,
        "parsed_meals": [m.model_dump() for m in parsed_meals],
        "latency_ms": round(latency_ms, 1),
        "tokens": tokens,
        "model": model,
        "errors": errors or [],
    }

    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "Logged run for patient %s (%.0f ms, %d tokens total)",
        patient.patient_id,
        latency_ms,
        tokens.get("total", 0),
    )
