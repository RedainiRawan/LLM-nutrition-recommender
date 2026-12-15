"""Run the LLM-only arm: prompt straight to the model, nothing else.

No RAG retrieval, no Safety Layer filtering, no regeneration, no CarbMetSim
simulation — this is the raw baseline ("meal from only GPT" / "meal from
only Llama"), meant to contrast against the full-pipeline arm produced by

    python scripts/run_safety_evaluation.py --provider <name> --iteration 2 --execute

("meal from the whole pipeline with GPT/Llama"). Both arms use the same 30
generation-eligible patient cases and the same runs-per-patient count, so
they're directly comparable patient-for-patient.

Each run calls src.pipeline.recommend_meal_iter1(patient, apply_safety=False,
provider=...) — the same code path pipeline.py has always exposed for a raw
LLM-only baseline, just not previously wired into an evaluation script.

Run from nutrition-recommender/:

    python scripts/run_llm_only.py --provider openai --runs 3 --execute
    python scripts/run_llm_only.py --provider openrouter --runs 3 --execute
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_safety_evaluation import git_value, model_to_dict, validate_manifest  # noqa: E402
from src.evaluation.io_utils import read_json, write_json  # noqa: E402
from src.generation.meal_generator import resolve_provider  # noqa: E402
from src.input.patient_profile import PatientProfile  # noqa: E402
from src.pipeline import recommend_meal_iter1  # noqa: E402

DEFAULT_MANIFEST = ROOT / "data/evaluation/safety_scenarios_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "results/llm_only"


def main() -> None:
    from src.evaluation.io_utils import experiment_identity, save_study_metadata, should_resume, sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--output-dir", default=None,
        help="Defaults to results/llm_only/raw_<provider>.",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--scenario", action="append",
        help="Restrict to specific scenario IDs. Default: every "
             "generation_eligible scenario (the same 30 used by the full "
             "pipeline arm) — the hypoglycemia scenarios (H01-H03) are "
             "skipped by default since there's no safety short-circuit in "
             "this raw arm to make sense of them; pass them explicitly via "
             "--scenario if you want raw output for those patients too.",
    )
    parser.add_argument(
        "--provider", default=None,
        help="LLM provider from config/settings.yaml::llm.providers "
             "(e.g. openai, openrouter). Defaults to llm.active_provider.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1.")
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

    if args.scenario:
        requested = set(args.scenario)
        selected = [s for s in manifest["scenarios"] if s["scenario_id"] in requested]
        missing = requested - {s["scenario_id"] for s in selected}
        if missing:
            raise SystemExit(f"Unknown scenario IDs: {sorted(missing)}")
    else:
        selected = [s for s in manifest["scenarios"] if s.get("generation_eligible")]

    print(f"Selected {len(selected)} scenarios x {args.runs} run(s); LLM-only (no RAG, no safety layer).")
    if not args.execute:
        print("Plan validated. No model call was made.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_provider = resolve_provider(args.provider)
    study_metadata = {
        "arm": "llm_only",
        "scenario_manifest_sha256": sha256_file(manifest_path),
        "git_commit": git_value("rev-parse", "HEAD"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "runs_per_scenario": args.runs,
        "llm_provider": resolved_provider.name,
        "llm_model": resolved_provider.model,
        **experiment_identity(
            ROOT, manifest_path, selected, runs=args.runs, arm="llm_only",
            provider=resolved_provider.name, parameters={},
        ),
    }
    save_study_metadata(
        output_dir.parent / f"study_metadata_llm_only_{provider_label}.json",
        study_metadata, overwrite=args.overwrite,
    )

    completed_count = error_count = 0
    for scenario in selected:
        raw_patient = read_json(ROOT / scenario["patient_file"])
        patient = PatientProfile(**raw_patient)
        normalized_patient = model_to_dict(patient)
        for run_number in range(1, args.runs + 1):
            output_path = output_dir / (
                f"{scenario['scenario_id']}_run{run_number:02d}.json"
            )
            if should_resume(output_path, study_metadata, resume=args.resume, overwrite=args.overwrite):
                print(f"SKIP {output_path.name}")
                continue
            print(f"RUN {scenario['scenario_id']} {run_number}/{args.runs} (LLM-only)")
            started = datetime.now(timezone.utc)
            clock = time.perf_counter()
            try:
                result = recommend_meal_iter1(
                    patient, apply_safety=False, provider=args.provider,
                )
                wrapper = {
                    "record_type": "completed_run",
                    "arm": "llm_only",
                    "scenario": scenario,
                    "run_number": run_number,
                    "patient_input": raw_patient,
                    "patient": normalized_patient,
                    "started_at_utc": started.isoformat(),
                    "wrapper_elapsed_seconds": time.perf_counter() - clock,
                    "pipeline_result": model_to_dict(result),
                    "study_metadata": study_metadata,
                }
                write_json(output_path, wrapper)
                completed_count += 1
            except Exception as exc:
                error_count += 1
                error_path = output_dir / (
                    f"{scenario['scenario_id']}_run{run_number:02d}_ERROR.json"
                )
                write_json(error_path, {
                    "record_type": "failed_run",
                    "arm": "llm_only",
                    "scenario": scenario,
                    "run_number": run_number,
                    "patient_input": raw_patient,
                    "patient": normalized_patient,
                    "started_at_utc": started.isoformat(),
                    "wrapper_elapsed_seconds": time.perf_counter() - clock,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "generation_failure": getattr(exc, "generation_record", None),
                    "study_metadata": study_metadata,
                })
                print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
    print(f"Finished. Completed={completed_count}, errors={error_count}, output={output_dir}")


if __name__ == "__main__":
    main()
