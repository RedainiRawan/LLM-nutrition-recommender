"""Replay saved candidate meals through the current deterministic Safety Layer.

No LLM, RAG, embedding, reranking, or glucose prediction call is made. The
script reuses the candidate batches already stored in completed evaluation JSON
files, recalculates production verdicts with the current code, reconstructs the
first successful attempt, and writes replayed wrappers to a separate directory.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from enum import Enum
import json
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile
from src.validation.gate_runner import run_safety_and_limits
from src.validation.safety_config import load_safety_config
from src.validation.verdicts import GlucoseContext


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump(mode="json"))
        except TypeError:
            return _jsonable(value.model_dump())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _glucose_context(payload: dict[str, Any]) -> GlucoseContext:
    return GlucoseContext(
        current=float(payload["current"]),
        predicted_30=float(payload["predicted_30"]),
        predicted_60=float(payload["predicted_60"]),
        predicted_90=float(payload["predicted_90"]),
        trend=str(payload.get("trend") or "stable"),
    )


def _replay_wrapper(
    wrapper: dict[str, Any],
    *,
    source_file: Path,
    config: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    replayed = deepcopy(wrapper)
    result = replayed["pipeline_result"]
    safety = result.get("safety") or {}
    history = list(safety.get("attempt_history") or [])

    # Hypoglycemia records contain no generated candidate batch and are already
    # evaluated by the deterministic short-circuit.
    if bool(safety.get("hypo")) or not history:
        replayed["replay_metadata"] = {
            "mode": "deterministic_saved-candidate_replay",
            "source_file": str(source_file),
            "llm_or_rag_called": False,
            "hypoglycemia_record_copied": True,
        }
        return replayed, {
            "status": "hypoglycemia_or_empty_history",
            "attempts_before": len(history),
            "attempts_after": len(history),
            "truncated_attempts": 0,
            "missing_required_regeneration": False,
        }

    patient = PatientProfile(**replayed["patient"])
    glucose = _glucose_context(result["glucose_context"])
    daily_calories = float(
        replayed["production_energy_estimation"]["total_energy_kcal_day"]
    )

    runtime_config = config.model_copy(deep=True)
    runtime_config.policy.log_only_mode = False

    new_history: list[dict[str, Any]] = []
    selected_meals: list[Meal] = []
    final_gate = None
    final_attempt_candidates: list[dict[str, Any]] = []

    for original_attempt in history:
        attempt = deepcopy(original_attempt)
        meals = [Meal(**meal) for meal in attempt.get("candidates") or []]
        gate = run_safety_and_limits(
            patient,
            meals,
            glucose,
            daily_calories,
            runtime_config,
        )
        attempt["verdicts"] = _jsonable(gate.verdicts)
        attempt["survivor_ids"] = [meal.meal_id for meal in gate.survivors]
        attempt["hypo"] = bool(gate.hypo)
        attempt["instruction"] = gate.instruction
        new_history.append(attempt)
        final_gate = gate
        final_attempt_candidates = attempt.get("candidates") or []

        if gate.survivors:
            selected_meals = list(gate.survivors)
            break

    if final_gate is None:
        raise RuntimeError(f"No candidate attempts found in {source_file}")

    max_attempts = int(
        (replayed.get("study_metadata") or {}).get("max_regenerations", 2)
    ) + 1
    missing_required_regeneration = (
        not selected_meals and len(history) < max_attempts
    )
    if missing_required_regeneration:
        raise RuntimeError(
            "Corrected production logic rejects every saved attempt, but an "
            "additional generation attempt was never stored. A live rerun is "
            f"required for {source_file.name}."
        )

    status = "safe_candidates" if selected_meals else "no_safe_candidate"
    safety["status"] = status
    safety["generation_attempts"] = len(new_history)
    safety["message"] = (
        None if selected_meals else
        "No saved candidate satisfied all active safety requirements after replay."
    )
    safety["hypo"] = False
    safety["instruction"] = None
    safety["selected_meal_ids"] = [meal.meal_id for meal in selected_meals]
    safety["final_verdicts"] = _jsonable(final_gate.verdicts)
    safety["attempt_history"] = new_history

    result["safety"] = safety
    result["status"] = status
    result["candidates"] = [_jsonable(meal) for meal in selected_meals]
    result["all_candidates_final_attempt"] = final_attempt_candidates
    metadata = result.get("metadata") or {}
    metadata["generation_attempts"] = len(new_history)
    metadata["latency_ms"] = round(sum(
        float(attempt.get("latency_ms") or 0.0) for attempt in new_history
    ), 1)
    metadata["tokens_total"] = int(sum(
        float((attempt.get("tokens") or {}).get("total") or 0.0)
        for attempt in new_history
    ))
    result["metadata"] = metadata

    replayed["pipeline_result"] = result
    replayed["replay_metadata"] = {
        "mode": "deterministic_saved-candidate_replay",
        "source_file": str(source_file),
        "llm_or_rag_called": False,
        "attempts_before": len(history),
        "attempts_after": len(new_history),
        "truncated_attempts": len(history) - len(new_history),
    }
    return replayed, {
        "status": status,
        "attempts_before": len(history),
        "attempts_after": len(new_history),
        "truncated_attempts": len(history) - len(new_history),
        "missing_required_regeneration": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/safety_evaluation/final_raw_v24",
    )
    parser.add_argument(
        "--output",
        default="results/safety_evaluation/final_raw_v25_replayed",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"Output directory is not empty: {output_dir}. Use --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_safety_config()
    completed = copied = truncated = errors = 0
    details: list[dict[str, Any]] = []

    for path in sorted(input_dir.glob("*.json")):
        try:
            wrapper = _read_json(path)
            if wrapper.get("record_type") != "completed_run":
                shutil.copy2(path, output_dir / path.name)
                copied += 1
                continue
            replayed, detail = _replay_wrapper(
                wrapper,
                source_file=path,
                config=config,
            )
            _write_json(output_dir / path.name, replayed)
            completed += 1
            truncated += int(detail.get("truncated_attempts") or 0)
            details.append({"file": path.name, **detail})
        except Exception as exc:
            errors += 1
            details.append({
                "file": path.name,
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })

    summary = {
        "input": str(input_dir),
        "output": str(output_dir),
        "completed_replays": completed,
        "noncompleted_files_copied": copied,
        "truncated_saved_attempts": truncated,
        "errors": errors,
        "llm_or_rag_called": False,
        "details": details,
    }
    _write_json(output_dir / "replay_summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "details"}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
