"""Run the frozen Safety Layer analytical evaluation scenarios.

Without ``--execute`` this script validates the scenario plan and the new
four-category activity normalization without calling an LLM. With ``--execute``
it runs the selected generation arm and saves raw input, normalized patient data,
production energy metadata, and the full generation/safety history.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.io_utils import read_json, sha256_file, write_json
from src.evaluation.sklearn_compat import (
    capture_sklearn_artifact_warnings,
    runtime_sklearn_metadata,
)
from src.generation.meal_generator import resolve_provider
from src.generation.meal_schema import Meal
from src.input.energy import estimate_energy
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config
from src.validation.simulator import log_comparison, simulate_glucose_impact

DEFAULT_MANIFEST = ROOT / "data/evaluation/safety_scenarios_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "results/safety_evaluation"
REFERENCE_RULES = ROOT / "config/evaluation/reference_safety_rules.json"
PRODUCTION_CONFIG = ROOT / "config/safety_limits.yaml"


def model_to_dict(value: Any) -> Any:
    from src.evaluation.io_utils import model_to_dict as serialize

    return serialize(value)


def git_value(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return completed.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_manifest(manifest: dict[str, Any], runs: int) -> dict[str, Any]:
    scenarios = manifest.get("scenarios") or []
    ids = [item.get("scenario_id") for item in scenarios]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    missing_files: list[str] = []
    malformed: list[dict[str, Any]] = []
    input_activity_counts: dict[str, int] = {}
    canonical_activity_counts: dict[str, int] = {}
    required = {
        "patient_id", "age", "gender", "weight", "height",
        "diabetes_duration", "smoking_years", "conditions", "allergies",
        "cgm_readings", "requested_meal_type", "physical_activity_level",
    }
    for item in scenarios:
        path = ROOT / item["patient_file"]
        if not path.exists():
            missing_files.append(str(path))
            continue
        raw = read_json(path)
        missing = sorted(required - set(raw))
        cgm_length = len(raw.get("cgm_readings") or [])
        errors: list[str] = []
        normalized_activity = None
        try:
            patient = PatientProfile(**raw)
            normalized_activity = patient.physical_activity_level
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        expected = item.get("expected_canonical_activity_level")
        if normalized_activity is not None and expected != normalized_activity:
            errors.append(
                f"Expected canonical activity {expected!r}, received "
                f"{normalized_activity!r}."
            )
        raw_activity = str(raw.get("physical_activity_level"))
        input_activity_counts[raw_activity] = input_activity_counts.get(raw_activity, 0) + 1
        if normalized_activity is not None:
            canonical_activity_counts[normalized_activity] = (
                canonical_activity_counts.get(normalized_activity, 0) + 1
            )
        if missing or cgm_length != 20 or errors:
            malformed.append({
                "scenario_id": item.get("scenario_id"),
                "missing_fields": missing,
                "cgm_length": cgm_length,
                "errors": errors,
            })
    eligible = sum(bool(item.get("generation_eligible")) for item in scenarios)
    hypo = len(scenarios) - eligible
    return {
        "valid": not duplicates and not missing_files and not malformed,
        "scenario_count": len(scenarios),
        "generation_eligible_scenarios": eligible,
        "hypoglycemia_scenarios": hypo,
        "planned_runs": len(scenarios) * runs,
        "planned_generation_runs": eligible * runs,
        "planned_hypoglycemia_runs": hypo * runs,
        "planned_initial_meals": eligible * runs * 3,
        "input_activity_level_counts": input_activity_counts,
        "canonical_activity_level_counts": canonical_activity_counts,
        "duplicate_ids": duplicates,
        "missing_files": missing_files,
        "malformed_scenarios": malformed,
    }


def initialize_engine(
    iteration: int, max_regenerations: int, provider: str | None = None,
) -> Callable[[Any], dict]:
    if iteration == 1:
        from src.pipeline import recommend_meal_iter1_safe

        def run(patient: Any) -> dict:
            return recommend_meal_iter1_safe(
                patient, max_regenerations=max_regenerations, provider=provider,
            )

        return run

    # Keep Iteration-2 resources lazy. Hypoglycemia cases short-circuit before
    # retrieval and generation, so loading the embedder/reranker/vector store is
    # unnecessary and can make the workflow fail before a result is saved.
    from src.rag.recommend import recommend_meal_iter2_safe

    safety_config = load_safety_config()
    resources: dict[str, Any] = {
        "embedder": None,
        "reranker": None,
        "collection": None,
    }

    def is_hypoglycemia_short_circuit(patient: Any) -> bool:
        return bool(
            safety_config.policy.hypo_short_circuits
            and float(patient.current_glucose)
            <= float(safety_config.glucose_aware.hypo_threshold)
        )

    def ensure_resources() -> None:
        if resources["embedder"] is not None:
            return
        from src.rag.vector_store import initialize_resources

        print("Initializing Iteration 2 components once...")
        resources.update(initialize_resources())

    def run(patient: Any) -> dict:
        if is_hypoglycemia_short_circuit(patient):
            # The production function returns before touching these resources.
            return recommend_meal_iter2_safe(
                patient,
                collection=None,
                embedder=None,
                reranker=None,
                max_regenerations=max_regenerations,
                provider=provider,
            )

        ensure_resources()
        return recommend_meal_iter2_safe(
            patient,
            collection=resources["collection"],
            embedder=resources["embedder"],
            reranker=resources["reranker"],
            max_regenerations=max_regenerations,
            provider=provider,
        )

    return run


def simulate_final_candidates(patient: PatientProfile, result: dict) -> dict | None:
    """Simulate every PASS survivor of the final attempt with CarbMetSim.

    Mirrors scripts/new_run_safety_layer_with_simulator.py's policy: only
    limit-sheet PASS candidates (result["candidates"]) are ever simulated.
    Returns None when nothing passed (nothing to simulate — e.g. a
    no_safe_candidate run, or a hypoglycemia short-circuit with no candidates).
    """
    candidates = result.get("candidates") or []
    if not candidates:
        return None

    meals = [Meal(**candidate) for candidate in candidates]
    sim_results = [simulate_glucose_impact(patient, meal) for meal in meals]
    comparison = log_comparison(patient, meals, sim_results)
    return {
        "per_meal": [sim_result.model_dump() for sim_result in sim_results],
        "comparison": comparison,
    }


def main() -> None:
    from src.evaluation.io_utils import experiment_identity, save_study_metadata, should_resume

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Defaults to results/safety_evaluation/raw_<provider>, so GPT and "
            "Llama runs never collide."
        ),
    )
    parser.add_argument("--iteration", type=int, choices=[1, 2], default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-regenerations", type=int, default=2)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--provider",
        default=None,
        help=(
            "LLM provider from config/settings.yaml::llm.providers "
            "(e.g. openai, openrouter). Defaults to llm.active_provider."
        ),
    )
    parser.add_argument(
        "--skip-simulation",
        action="store_true",
        help="Skip the CarbMetSim stage (generation + safety layer only). Useful "
             "when WSL/CarbMetSim isn't available or for a fast dry run.",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if args.max_regenerations < 0:
        parser.error("--max-regenerations must be zero or greater.")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be combined.")

    provider_label = resolve_provider(args.provider).name
    output_dir = Path(args.output_dir) if args.output_dir else (
        DEFAULT_OUTPUT_ROOT / f"raw_{provider_label}"
    )

    manifest_path = Path(args.manifest)
    manifest = read_json(manifest_path)
    validation = validate_manifest(manifest, args.runs)
    print(json.dumps(validation, indent=2))
    if not validation["valid"]:
        raise SystemExit("Scenario manifest validation failed.")
    selected = manifest["scenarios"]
    if args.scenario:
        requested = set(args.scenario)
        selected = [item for item in selected if item["scenario_id"] in requested]
        missing = requested - {item["scenario_id"] for item in selected}
        if missing:
            raise SystemExit(f"Unknown scenario IDs: {sorted(missing)}")
    print(f"Selected {len(selected)} scenarios x {args.runs} run(s); iteration={args.iteration}.")
    if not args.execute:
        print("Plan validated. No model or API call was made.")
        return

    config = load_safety_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = initialize_engine(args.iteration, args.max_regenerations, args.provider)
    resolved_provider = resolve_provider(args.provider)
    study_metadata = {
        "study_id": manifest["study_id"],
        "rules_version": manifest["rules_version"],
        "reference_rules_sha256": sha256_file(REFERENCE_RULES),
        "scenario_manifest_sha256": sha256_file(manifest_path),
        "production_safety_config_sha256": sha256_file(PRODUCTION_CONFIG),
        "production_energy_config": model_to_dict(config.energy),
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_exact_tag": git_value("describe", "--tags", "--exact-match"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "scikit_learn": runtime_sklearn_metadata(),
        "iteration": args.iteration,
        "runs_per_scenario": args.runs,
        "max_regenerations": args.max_regenerations,
        "llm_provider": resolved_provider.name,
        "llm_model": resolved_provider.model,
        "simulation_enabled": not args.skip_simulation,
        **experiment_identity(
            ROOT, manifest_path, selected, runs=args.runs, arm="safety_pipeline",
            provider=resolved_provider.name,
            parameters={"iteration": args.iteration, "max_regenerations": args.max_regenerations,
                        "simulation_enabled": not args.skip_simulation},
        ),
    }
    save_study_metadata(
        output_dir.parent / f"study_metadata_{provider_label}.json",
        study_metadata, overwrite=args.overwrite,
    )

    completed_count = error_count = 0
    reported_artifact_versions: set[str] = set()
    for scenario in selected:
        raw_patient = read_json(ROOT / scenario["patient_file"])
        patient = PatientProfile(**raw_patient)
        normalized_patient = model_to_dict(patient)
        production_energy = model_to_dict(estimate_energy(patient, config.energy))
        for run_number in range(1, args.runs + 1):
            output_path = output_dir / (
                f"{scenario['scenario_id']}_run{run_number:02d}"
                f"_iteration{args.iteration}.json"
            )
            if should_resume(output_path, study_metadata, resume=args.resume, overwrite=args.overwrite):
                print(f"SKIP {output_path.name}")
                continue
            print(f"RUN {scenario['scenario_id']} {run_number}/{args.runs} (iteration {args.iteration})")
            started = datetime.now(timezone.utc)
            clock = time.perf_counter()
            result = None
            sklearn_warnings: list[dict[str, Any]] = []
            try:
                with capture_sklearn_artifact_warnings() as sklearn_warnings:
                    result = engine(patient)
                pipeline_elapsed_ms = (time.perf_counter() - clock) * 1000
                simulation_clock = time.perf_counter()
                simulation = (
                    None
                    if args.skip_simulation
                    else simulate_final_candidates(patient, result)
                )
                if sklearn_warnings:
                    versions = {
                        str(item.get("artifact_sklearn_version"))
                        for item in sklearn_warnings
                        if item.get("artifact_sklearn_version")
                    }
                    new_versions = versions - reported_artifact_versions
                    if new_versions:
                        print(
                            "NOTE: Loaded persisted scikit-learn artifacts created "
                            f"with version(s) {sorted(new_versions)} under runtime "
                            f"{study_metadata['scikit_learn']['runtime_version']}. "
                            "Details are retained in each raw run JSON."
                        )
                        reported_artifact_versions.update(new_versions)
                wrapper = {
                    "record_type": "completed_run",
                    "scenario": scenario,
                    "run_number": run_number,
                    "patient_input": raw_patient,
                    "patient": normalized_patient,
                    "production_energy_estimation": production_energy,
                    "started_at_utc": started.isoformat(),
                    "wrapper_elapsed_seconds": time.perf_counter() - clock,
                    "pipeline_result": model_to_dict(result),
                    "simulation": simulation,
                    "timings_ms": {
                        "pipeline": pipeline_elapsed_ms,
                        "simulation": (time.perf_counter() - simulation_clock) * 1000,
                        "total": (time.perf_counter() - clock) * 1000,
                    },
                    "sklearn_artifact_compatibility_warnings": sklearn_warnings,
                    "study_metadata": study_metadata,
                }
                write_json(output_path, wrapper)
                completed_count += 1
            except Exception as exc:
                error_count += 1
                error_path = output_dir / (
                    f"{scenario['scenario_id']}_run{run_number:02d}"
                    f"_iteration{args.iteration}_ERROR.json"
                )
                write_json(error_path, {
                    "record_type": "failed_run",
                    "scenario": scenario,
                    "run_number": run_number,
                    "patient_input": raw_patient,
                    "patient": normalized_patient,
                    "production_energy_estimation": production_energy,
                    "started_at_utc": started.isoformat(),
                    "wrapper_elapsed_seconds": time.perf_counter() - clock,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "generation_failure": getattr(exc, "generation_record", None),
                    "pipeline_result": model_to_dict(result),
                    "sklearn_artifact_compatibility_warnings": sklearn_warnings,
                    "study_metadata": study_metadata,
                })
                print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
    print(f"Finished. Completed={completed_count}, errors={error_count}, output={output_dir}")


if __name__ == "__main__":
    main()
