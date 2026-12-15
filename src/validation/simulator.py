"""Layer 2: CarbMetSim subprocess wrapper for postprandial glucose simulation.

CarbMetSim has no working native Windows build in this project's environment
(MSYS2's hardened GCC build aborts on a legitimate zero-mean Poisson draw the
original C++ relies on; see docs/architecture.md Component 7 for the full
story) — it is built and run under WSL. On Windows, invocation is bridged through `wsl.exe`; Linux invokes the binary
natively. On Windows, the binary and its
input files must live somewhere WSL-visible (anything under a Windows drive
qualifies via the default /mnt/<drive> automount), and `/dev/stdout` in the
CLI contract refers to the WSL side's stdout, which `wsl.exe` streams straight
back through to this process's own stdout pipe.

What CarbMetSim cannot see: sodium, fiber (except via the carbs-fiber
subtraction), saturated fat, added sugar, calories, and meal identity are all
invisible to it — the foodsfile interface is only RAG, SAG, protein, fat and
grams. Those remain the limit sheet's and the scorer's responsibility.

Acute CGM trend is also invisible here: the 600-tick warm-up forces BGL to
converge on baseGlucoseLevel_ (a fasting-baseline value derived from the mean
CGM reading, not the momentary one) before the meal ever fires, so the
patient's short-term glucose trajectory cannot reach the simulator. That's a
division of labour, not a defect — the glucose predictor owns the acute
trend, this module owns the meal response.
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from src.config import load_yaml
from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile
from src.validation.carbmetsim_inputs import SimulatorInputError, build_inputs

__all__ = [
    "SimulationResult",
    "SimulatorInputError",
    "simulate_glucose_impact",
    "is_ranking_stable",
    "log_run_iter4",
    "log_comparison",
    "parse_bgl_line",
    "compute_incremental_auc",
    "aggregate_seed_results",
    "load_carbmetsim_config",
]

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "carbmetsim.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOG_DIR = _REPO_ROOT / "logs"
_LOG_FILE = _LOG_DIR / "iter4_runs.jsonl"
_COMPARISON_LOG_FILE = _LOG_DIR / "iter4_comparisons.jsonl"


def load_carbmetsim_config() -> dict:
    return load_yaml(_CONFIG_PATH)


_load_config = load_carbmetsim_config


class SimulationResult(BaseModel):
    """Postprandial glucose simulation output from CarbMetSim, aggregated over seeds."""

    meal_id: str
    seed_count: int

    peak_glucose: float
    peak_glucose_sd: float
    time_to_peak: float                 # mean, minutes
    glucose_at_60min: float
    glucose_at_60min_sd: float
    glucose_at_120min: float
    glucose_at_120min_sd: float
    area_under_curve: float             # mean incremental AUC, mg/dL*min
    area_under_curve_sd: float

    returns_to_baseline: bool           # diagnostic only — True when rate > 0.5
    returns_to_baseline_rate: float     # fraction of seeds

    baseline_glucose: float             # BGL at meal-fire tick, mean across seeds


def _to_wsl_path(windows_path: Path) -> str:
    """Resolve native paths on Linux; translate Windows paths for WSL."""
    resolved = windows_path.resolve()
    if os.name != "nt":
        return str(resolved)
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix()[len(resolved.drive):]
    return f"/mnt/{drive}{rest}"


def parse_bgl_line(line: str) -> tuple[int, float] | None:
    """Parse a 'D:H:M tick HumanBody:: BGL value' line -> (tick, value), or None."""
    parts = line.split()
    if len(parts) < 5 or parts[2] != "HumanBody::" or parts[3] != "BGL":
        return None
    return int(parts[1]), float(parts[4])


def compute_incremental_auc(bgl: dict[int, float], baseline: float, window_minutes: int) -> float:
    """Incremental AUC over [0, window_minutes], trapezoid at 1-min spacing.

    Sub-baseline excursions are clipped to 0 — total AUC would rank patients,
    not meals; this ranks meals against the patient's own baseline.
    """
    iauc = 0.0
    for t in range(0, window_minutes):
        if t in bgl and (t + 1) in bgl:
            iauc += (max(bgl[t] - baseline, 0.0) + max(bgl[t + 1] - baseline, 0.0)) / 2.0
    return iauc


def _run_one_seed(
    *,
    binary_wsl_path: str,
    wsl_distro: str,
    foods_wsl_path: str,
    exercise_wsl_path: str,
    params_wsl_path: str,
    events_wsl_path: str,
    seed: str,
    timeout_seconds: float,
    warmup_minutes: int,
    peak_search_window_minutes: int,
    iauc_window_minutes: int,
    baseline_return_tolerance_mgdl: float,
    observation_window: int,
) -> dict:
    """Run CarbMetSim for one seed and reduce its output to per-seed metrics.

    Runs inside a ProcessPoolExecutor worker — every argument must be picklable.
    """
    cmd = [
        binary_wsl_path,
        foods_wsl_path, exercise_wsl_path, params_wsl_path, events_wsl_path,
        seed, "/dev/stdout",
    ]
    if os.name == "nt":
        cmd = ["wsl", "-d", wsl_distro, "--", *cmd]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    wall_clock_seconds = time.monotonic() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"CarbMetSim exited {proc.returncode} for seed {seed!r}: {proc.stderr[:500]}"
        )

    bgl: dict[int, float] = {}
    for line in proc.stdout.splitlines():
        parsed = parse_bgl_line(line)
        if parsed is not None:
            tick, value = parsed
            bgl[tick - warmup_minutes] = value  # relative minute -> BGL

    if not bgl:
        raise RuntimeError(f"CarbMetSim produced zero BGL lines for seed {seed!r}.")

    baseline = bgl.get(0)
    if baseline is None:
        raise RuntimeError(f"No BGL reading at the meal-fire tick for seed {seed!r}.")

    peak_candidates = {m: v for m, v in bgl.items() if 0 <= m <= peak_search_window_minutes}
    peak_glucose = max(peak_candidates.values())
    time_to_peak = min(m for m, v in peak_candidates.items() if v == peak_glucose)

    glucose_at_60min = bgl.get(60, peak_glucose)
    glucose_at_120min = bgl.get(120, peak_glucose)

    iauc = compute_incremental_auc(bgl, baseline, iauc_window_minutes)

    returns_to_baseline = any(
        v <= baseline + baseline_return_tolerance_mgdl
        for m, v in bgl.items()
        if 0 <= m <= observation_window
    )

    return {
        "seed": seed,
        "peak_glucose": peak_glucose,
        "time_to_peak": float(time_to_peak),
        "glucose_at_60min": glucose_at_60min,
        "glucose_at_120min": glucose_at_120min,
        "area_under_curve": iauc,
        "returns_to_baseline": returns_to_baseline,
        "baseline_glucose": baseline,
        "wall_clock_seconds": wall_clock_seconds,
    }


def aggregate_seed_results(per_seed: list[dict]) -> dict:
    """Reduce per-seed metric dicts to mean/SD. One seed is a sample path, not the answer."""
    def mean_sd(key: str) -> tuple[float, float]:
        values = [r[key] for r in per_seed]
        m = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return m, sd

    peak_m, peak_sd = mean_sd("peak_glucose")
    t60_m, t60_sd = mean_sd("glucose_at_60min")
    t120_m, t120_sd = mean_sd("glucose_at_120min")
    auc_m, auc_sd = mean_sd("area_under_curve")
    ttp_m, _ = mean_sd("time_to_peak")
    baseline_m, _ = mean_sd("baseline_glucose")
    returns_rate = sum(1 for r in per_seed if r["returns_to_baseline"]) / len(per_seed)

    return {
        "peak_glucose": peak_m,
        "peak_glucose_sd": peak_sd,
        "time_to_peak": ttp_m,
        "glucose_at_60min": t60_m,
        "glucose_at_60min_sd": t60_sd,
        "glucose_at_120min": t120_m,
        "glucose_at_120min_sd": t120_sd,
        "area_under_curve": auc_m,
        "area_under_curve_sd": auc_sd,
        "returns_to_baseline": returns_rate > 0.5,
        "returns_to_baseline_rate": returns_rate,
        "baseline_glucose": baseline_m,
    }


def simulate_glucose_impact(
    patient: PatientProfile, meal: Meal, *, config: dict | None = None,
) -> SimulationResult:
    """Write CarbMetSim input for `meal`, run every configured seed, return the aggregate.

    Raises SimulatorInputError for out-of-range patient data (e.g. age), and
    RuntimeError if the subprocess fails, times out, or produces no BGL output
    for any seed — a failed simulation must surface as a failure, never fall
    back to the linear CGM extrapolation silently.
    """
    cfg = config or _load_config()
    sim_cfg = cfg["simulator"]
    sched = cfg["schedule"]
    metrics_cfg = cfg["metrics"]

    inputs = build_inputs(patient, meal, cfg)
    binary_path = _REPO_ROOT / sim_cfg["binary_path"]

    with tempfile.TemporaryDirectory(prefix="carbmetsim_") as tmp:
        tmp_path = Path(tmp)
        foods_path = tmp_path / "foods.txt"
        exercise_path = tmp_path / "exercise.txt"
        params_path = tmp_path / "params.txt"
        events_path = tmp_path / "events.txt"

        foods_path.write_text(inputs.foods_content)
        exercise_path.write_text(inputs.exercise_content)
        params_path.write_text(inputs.params_content)
        events_path.write_text(inputs.events_content)

        common_kwargs = dict(
            binary_wsl_path=_to_wsl_path(binary_path),
            wsl_distro=sim_cfg["wsl_distro"],
            foods_wsl_path=_to_wsl_path(foods_path),
            exercise_wsl_path=_to_wsl_path(exercise_path),
            params_wsl_path=_to_wsl_path(params_path),
            events_wsl_path=_to_wsl_path(events_path),
            timeout_seconds=sim_cfg["timeout_seconds"],
            warmup_minutes=sched["warmup_minutes"],
            peak_search_window_minutes=metrics_cfg["peak_search_window_minutes"],
            iauc_window_minutes=metrics_cfg["iauc_window_minutes"],
            baseline_return_tolerance_mgdl=metrics_cfg["baseline_return_tolerance_mgdl"],
            observation_window=sched["observation_window"],
        )

        seeds = cfg["seeds"]
        seed_results: dict[str, dict] = {}
        max_workers = min(os.cpu_count() or 1, 8)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_run_one_seed, seed=seed, **common_kwargs): seed
                for seed in seeds
            }
            for future in as_completed(futures):
                seed_results[futures[future]] = future.result()

    # Completion order must not change aggregation or detach metrics from seeds.
    per_seed_results = [seed_results[seed] for seed in seeds]

    aggregated = aggregate_seed_results(per_seed_results)
    result = SimulationResult(meal_id=meal.meal_id, seed_count=len(seeds), **aggregated)

    log_run_iter4(
        patient=patient,
        meal=meal,
        foods_row=inputs.foods_row,
        params_overrides=inputs.params_overrides,
        seeds=seeds,
        per_seed_results=per_seed_results,
        result=result,
    )
    return result


def log_run_iter4(
    patient: PatientProfile,
    meal: Meal,
    foods_row: str,
    params_overrides: dict,
    seeds: list[str],
    per_seed_results: list[dict],
    result: SimulationResult,
    *,
    ranking_stable: bool | None = None,
) -> None:
    """Append one JSONL record to logs/iter4_runs.jsonl.

    Captures enough that no simulation ever needs re-running to answer a later
    question: the exact foodsfile row (the RAG/SAG split is the least
    transparent step in the pipeline), the patient-derived params overrides,
    the seed list, every per-seed raw metric, and the aggregate.
    """
    _LOG_DIR.mkdir(exist_ok=True)
    total_wall_clock = sum(r["wall_clock_seconds"] for r in per_seed_results)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "iteration": "4_carbmetsim",
        "patient_id": patient.patient_id,
        "meal_id": meal.meal_id,
        "foods_row": foods_row,
        "params_overrides": params_overrides,
        "seeds": seeds,
        "per_seed_results": per_seed_results,
        "wall_clock_seconds_total": round(total_wall_clock, 3),
        "result": result.model_dump(),
        "ranking_stable": ranking_stable,
    }

    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "Logged iter4 run for patient %s meal %s (%d seeds, %.2fs total)",
        patient.patient_id, meal.meal_id, len(seeds), total_wall_clock,
    )


def is_ranking_stable(top1: SimulationResult, top2: SimulationResult) -> bool:
    """Whether the AUC gap between the top two candidates exceeds their combined noise.

    When False, the simulator genuinely cannot separate the top two candidates
    and the tie must fall through to the next scoring criterion rather than
    being decided by noise.
    """
    gap = abs(top1.area_under_curve - top2.area_under_curve)
    combined_sd = math.sqrt(top1.area_under_curve_sd ** 2 + top2.area_under_curve_sd ** 2)
    return gap >= combined_sd


def log_comparison(
    patient: PatientProfile, meals: list[Meal], results: list[SimulationResult],
) -> dict:
    """Append one JSONL record to logs/iter4_comparisons.jsonl summarizing a candidate set.

    Callers choose the candidate set. The safe workflow passes only survivors;
    raw research runners may pass all candidates. This function records their
    iAUC ranking without applying additional clinical rules.
    Returns the record that was written.
    """
    if len(meals) != len(results):
        raise ValueError("meals and results must be the same length and in the same order")

    by_meal_id = {r.meal_id: r for r in results}
    ranked = sorted(results, key=lambda r: r.area_under_curve)
    best = ranked[0]
    ranking_stable = is_ranking_stable(ranked[0], ranked[1]) if len(ranked) > 1 else True

    _LOG_DIR.mkdir(exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "iteration": "4_carbmetsim_comparison",
        "patient_id": patient.patient_id,
        "requested_meal_type": patient.requested_meal_type,
        "candidates": [
            {"meal_id": meal.meal_id, "meal_name": meal.meal_name, **by_meal_id[meal.meal_id].model_dump()}
            for meal in meals
        ],
        "best_meal_id": best.meal_id,
        "ranking_stable": ranking_stable,
    }

    with open(_COMPARISON_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "Logged iter4 comparison for patient %s: best=%s, ranking_stable=%s",
        patient.patient_id, best.meal_id, ranking_stable,
    )
    return record
