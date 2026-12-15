"""Compute the GPT-vs-Llama comparison metrics from run_safety_evaluation.py output.

Reads the raw per-run JSON files produced by

    python scripts/run_safety_evaluation.py --provider <name> --execute ...

for one or more providers (each provider's runs live in
results/safety_evaluation/raw_<provider>/, kept separate by
run_safety_evaluation.py itself) and computes, per provider:

  1. Initial Safe Meal Rate       - % of the first-attempt candidates that PASS
  2. Final Safe Meal Rate         - % of the final-attempt candidates that PASS
                                     (after the safety layer and any regeneration)
  3. Regeneration Count / Rate    - runs where more than one generation attempt
                                     was needed, and that count as a fraction of
                                     all generation-eligible runs
  4. Mean Initial Safety Violations - mean violation count per first-attempt meal
  5. Mean iAUC of Final Safe Meals  - mean CarbMetSim incremental AUC across every
                                       PASS-verdict meal that was simulated
  6. Operational Efficiency         - mean latency, mean/total tokens, and
                                       estimated USD cost per run (see
                                       config/llm_pricing.yaml)

Every input number here comes straight from what run_safety_evaluation.py
already recorded per run (generation attempts, safety verdicts, simulation
results) - this script only aggregates, it makes no additional model or
CarbMetSim calls.

Run from nutrition-recommender/:

    python scripts/compute_model_comparison_metrics.py \\
        --providers openai openrouter
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.io_utils import read_json, write_json  # noqa: E402

DEFAULT_RESULTS_ROOT = ROOT / "results/safety_evaluation"
DEFAULT_PRICING_CONFIG = ROOT / "config/llm_pricing.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "results/model_comparison"


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def load_runs(directory: Path) -> list[dict[str, Any]]:
    """Read a complete study, refusing failed, duplicate or mixed-run inputs."""
    if not directory.exists():
        return []
    runs = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith("_ERROR.json"):
            completed = path.with_name(path.name.replace("_ERROR.json", ".json"))
            if not completed.exists():
                raise ValueError(f"Unresolved failed run: {path}")
            continue
        record = read_json(path)
        if record.get("record_type") != "completed_run":
            raise ValueError(f"Expected a completed run in {path}")
        runs.append(record)
    keys = [(run["scenario"]["scenario_id"], run["run_number"]) for run in runs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate scenario/repetition records in {directory}")
    fingerprints = {run.get("study_metadata", {}).get("experiment_fingerprint") for run in runs}
    if len(fingerprints) > 1:
        raise ValueError(f"Mixed experiment fingerprints in {directory}")
    if runs:
        metadata = runs[0].get("study_metadata", {})
        identity = metadata.get("experiment_identity")
        if identity:
            expected = {(scenario, repetition)
                        for scenario in identity["scenario_ids"]
                        for repetition in range(1, identity["runs_per_scenario"] + 1)}
            if set(keys) != expected:
                raise ValueError(f"Incomplete study in {directory}: missing {sorted(expected - set(keys))}")
        else:
            # Historical outputs have no fingerprint; still reject mixed models/policies.
            fields = ("llm_model", "iteration", "max_regenerations", "simulation_enabled",
                      "git_commit", "production_safety_config_sha256", "scenario_manifest_sha256")
            for field in fields:
                values = {run.get("study_metadata", {}).get(field) for run in runs}
                if len(values) > 1:
                    raise ValueError(f"Mixed {field} values in {directory}")
    return runs


def extract_run_stats(wrapper: dict[str, Any]) -> dict[str, Any]:
    """Pull the fields needed for the 6 metrics out of one saved run JSON."""
    result = wrapper["pipeline_result"]
    safety = result.get("safety") or {}
    attempts = safety.get("attempt_history") or []
    has_generation = bool(attempts)
    if not has_generation and not safety.get("hypo"):
        raise ValueError("A completed run without generation must explicitly record hypoglycemia.")

    initial_verdicts = attempts[0]["verdicts"] if has_generation else []
    final_verdicts = attempts[-1]["verdicts"] if has_generation else []

    prompt_tokens = sum(a["tokens"].get("prompt", 0) for a in attempts)
    completion_tokens = sum(a["tokens"].get("completion", 0) for a in attempts)
    total_tokens = sum(a["tokens"].get("total", 0) for a in attempts)

    simulation = wrapper.get("simulation")
    iaucs = (
        [meal["area_under_curve"] for meal in simulation["per_meal"]]
        if simulation
        else []
    )

    return {
        "scenario_id": wrapper["scenario"]["scenario_id"],
        "run_number": wrapper["run_number"],
        "has_generation": has_generation,
        "status": safety.get("status"),
        "generation_attempts": len(attempts),
        "regenerated": len(attempts) > 1,
        "initial_pass_count": sum(1 for v in initial_verdicts if v["verdict"] == "pass"),
        "initial_candidate_count": len(initial_verdicts),
        "initial_violation_count": sum(len(v["violations"]) for v in initial_verdicts),
        "final_pass_count": sum(1 for v in final_verdicts if v["verdict"] == "pass"),
        "final_candidate_count": len(final_verdicts),
        "latency_ms": wrapper.get("wrapper_elapsed_seconds", 0) * 1000
        if wrapper.get("wrapper_elapsed_seconds") is not None else None,
        "generation_latency_ms": result["metadata"].get("latency_ms"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "final_safe_meal_iaucs": iaucs,
    }


def aggregate_provider(
    runs: list[dict[str, Any]], pricing: dict[str, float | None] | None,
) -> dict[str, Any]:
    per_run = [extract_run_stats(w) for w in runs]
    generation_runs = [r for r in per_run if r["has_generation"]]

    n_gen = len(generation_runs)
    initial_pass = sum(r["initial_pass_count"] for r in generation_runs)
    initial_total = sum(r["initial_candidate_count"] for r in generation_runs)
    final_pass = sum(r["final_pass_count"] for r in generation_runs)
    final_total = sum(r["final_candidate_count"] for r in generation_runs)
    initial_violations = sum(r["initial_violation_count"] for r in generation_runs)
    regenerated_count = sum(1 for r in generation_runs if r["regenerated"])

    all_iaucs = [v for r in per_run for v in r["final_safe_meal_iaucs"]]

    prompt_tokens_per_run = [r["prompt_tokens"] for r in generation_runs]
    completion_tokens_per_run = [r["completion_tokens"] for r in generation_runs]
    total_tokens_per_run = [r["total_tokens"] for r in generation_runs]
    latencies = [r["latency_ms"] for r in generation_runs if r["latency_ms"] is not None]
    generation_latencies = [r["generation_latency_ms"] for r in generation_runs
                            if r["generation_latency_ms"] is not None]

    total_prompt_tokens = sum(prompt_tokens_per_run)
    total_completion_tokens = sum(completion_tokens_per_run)

    cost_usd = None
    if pricing and pricing.get("input_per_million_usd") is not None \
            and pricing.get("output_per_million_usd") is not None:
        cost_usd = (
            total_prompt_tokens / 1_000_000 * pricing["input_per_million_usd"]
            + total_completion_tokens / 1_000_000 * pricing["output_per_million_usd"]
        )

    return {
        "n_runs_total": len(per_run),
        "n_runs_generation_eligible": n_gen,
        "n_runs_hypo_short_circuit": len(per_run) - n_gen,
        "1_initial_safe_meal_rate": initial_pass / initial_total if initial_total else None,
        "1_initial_pass_count": initial_pass,
        "1_initial_candidate_count": initial_total,
        "2_final_safe_meal_rate": final_pass / final_total if final_total else None,
        "2_final_pass_count": final_pass,
        "2_final_candidate_count": final_total,
        "3_regeneration_count": regenerated_count,
        "3_regeneration_rate": regenerated_count / n_gen if n_gen else None,
        "4_mean_initial_violations_per_meal": (
            initial_violations / initial_total if initial_total else None
        ),
        "5_mean_final_safe_meal_iauc": _mean(all_iaucs),
        "5_n_simulated_meals": len(all_iaucs),
        "6_mean_latency_ms_per_run": _mean(latencies),
        "6_mean_generation_latency_ms_per_run": _mean(generation_latencies),
        "6_mean_prompt_tokens_per_run": _mean(prompt_tokens_per_run),
        "6_mean_completion_tokens_per_run": _mean(completion_tokens_per_run),
        "6_mean_total_tokens_per_run": _mean(total_tokens_per_run),
        "6_total_prompt_tokens": total_prompt_tokens,
        "6_total_completion_tokens": total_completion_tokens,
        "6_estimated_total_cost_usd": cost_usd,
        "6_estimated_mean_cost_usd_per_run": (
            cost_usd / n_gen if cost_usd is not None and n_gen else None
        ),
        "6_cost_note": (
            None if cost_usd is not None
            else "Pricing not set in config/llm_pricing.yaml — see that file's comment."
        ),
        "per_run": per_run,
    }


def format_report(provider_reports: dict[str, dict[str, Any]]) -> str:
    metric_rows = [
        ("Initial Safe Meal Rate", "1_initial_safe_meal_rate", "pct"),
        ("Final Safe Meal Rate", "2_final_safe_meal_rate", "pct"),
        ("Regeneration Count", "3_regeneration_count", "int"),
        ("Regeneration Rate", "3_regeneration_rate", "pct"),
        ("Mean Initial Violations / Meal", "4_mean_initial_violations_per_meal", "float"),
        ("Mean iAUC of Final Safe Meals", "5_mean_final_safe_meal_iauc", "float"),
        ("Mean Workflow Latency (ms/run)", "6_mean_latency_ms_per_run", "float"),
        ("Mean Generation Latency (ms/run)", "6_mean_generation_latency_ms_per_run", "float"),
        ("Mean Total Tokens / Run", "6_mean_total_tokens_per_run", "float"),
        ("Estimated Total Cost (USD)", "6_estimated_total_cost_usd", "usd"),
    ]

    def fmt(value: Any, kind: str) -> str:
        if value is None:
            return "n/a"
        if kind == "pct":
            return f"{value * 100:.1f}%"
        if kind == "usd":
            return f"${value:.4f}"
        if kind == "int":
            return str(value)
        return f"{value:.1f}"

    providers = list(provider_reports)
    header = "Metric".ljust(34) + "".join(p.ljust(18) for p in providers)
    lines = [header, "-" * len(header)]
    for label, key, kind in metric_rows:
        row = label.ljust(34)
        for provider in providers:
            row += fmt(provider_reports[provider].get(key), kind).ljust(18)
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument(
        "--providers", nargs="+", default=["openai", "openrouter"],
        help="Provider labels; each maps to <results-root>/raw_<provider>/.",
    )
    parser.add_argument("--pricing-config", default=str(DEFAULT_PRICING_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    results_root = Path(args.results_root)
    pricing_cfg = yaml.safe_load(Path(args.pricing_config).read_text(encoding="utf-8"))["pricing"]

    provider_reports: dict[str, dict[str, Any]] = {}
    expected_pairs = None
    expected_identity = None
    expected_policy = None
    for provider in args.providers:
        directory = results_root / f"raw_{provider}"
        runs = load_runs(directory)
        if not runs:
            raise SystemExit(f"No completed runs found for requested provider {provider}: {directory}")
        pairs = {(run["scenario"]["scenario_id"], run["run_number"]) for run in runs}
        if expected_pairs is not None and pairs != expected_pairs:
            raise ValueError("Providers must contain exactly the same scenario/repetition pairs.")
        expected_pairs = pairs
        metadata = runs[0].get("study_metadata", {})
        policy_fields = ("iteration", "max_regenerations", "simulation_enabled", "git_commit",
                         "scenario_manifest_sha256", "production_safety_config_sha256",
                         "reference_rules_sha256")
        policy = {field: metadata.get(field) for field in policy_fields}
        if expected_policy is not None and policy != expected_policy:
            raise ValueError("Providers were run with different pipeline policies or provenance.")
        expected_policy = policy
        identity = dict(runs[0].get("study_metadata", {}).get("experiment_identity") or {})
        identity.pop("provider", None)
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("Providers were run under different experiment configurations.")
        expected_identity = identity
        provider_reports[provider] = aggregate_provider(runs, pricing_cfg.get(provider))

    if not provider_reports:
        raise SystemExit(
            "No provider had any runs to aggregate. Run "
            "scripts/run_safety_evaluation.py --provider <name> --execute first."
        )

    report = format_report(provider_reports)
    print(report)

    output_dir = Path(args.output_dir)
    write_json(output_dir / "comparison_report.json", provider_reports)
    (output_dir / "comparison_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\nFull per-run detail and this table saved to {output_dir}")


if __name__ == "__main__":
    main()
