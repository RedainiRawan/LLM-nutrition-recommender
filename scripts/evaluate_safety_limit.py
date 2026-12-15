"""
Run the Layer-1 safety/limit gate over the LLM's ACTUAL 3-meal output —
sourced from existing logs (no API cost) or by calling the LLM live — and
report per-candidate verdicts plus aggregate pass/reject rates per arm.

The gate always runs in log_only_mode (measure, never filter); gate logic
and configs are never touched here.

Usage (from nutrition-recommender/):
    python scripts/evaluate_safety_limit.py --source logs --iteration 1
    python scripts/evaluate_safety_limit.py --source logs --iteration 2 --patients data/patients/
    python scripts/evaluate_safety_limit.py --source logs --iteration both --patients data/patients/
    python scripts/evaluate_safety_limit.py --source live --iteration both --patients data/patients/
    python scripts/evaluate_safety_limit.py --source live --iteration 1
"""

import sys
import json
import argparse
import copy
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile
from src.input.energy import estimate_daily_calories
from src.generation.meal_schema import Meal
from src.validation.verdicts import Verdict, GlucoseContext
from src.validation.safety_config import load_safety_config
from src.validation.gate_runner import run_safety_and_limits

SEP = "=" * 65

ITER_LABEL = {1: "1_llm_only", 2: "2_llm_rag"}

_SAMPLE_PATIENT = PatientProfile(
    patient_id="P001",
    age=52,
    gender="male",
    weight=90.0,
    height=175.0,
    diabetes_duration=7,
    smoking_years=0,
    conditions=["hypertension"],
    allergies=[],
    cgm_readings=[140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                  142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
    requested_meal_type="lunch",
    physical_activity_level="active",
)


# ── shared helpers ───────────────────────────────────────────────

def _profile_from_dict(d: dict, default_activity: str) -> PatientProfile:
    d = {k: v for k, v in d.items() if k in PatientProfile.model_fields}
    d.setdefault("physical_activity_level", default_activity)
    return PatientProfile(**d)


def _glucose_from_prediction(patient: PatientProfile, glucose_prediction: dict) -> GlucoseContext:
    """Build a GlucoseContext from a raw GlucosePrediction.model_dump() (log records):
    current comes from the patient (predictions never carry it), predicted_*
    from glucose_Nmin, trend defaulted to 'unknown' if absent."""
    return GlucoseContext(
        current=patient.current_glucose,
        predicted_30=glucose_prediction["glucose_30min"],
        predicted_60=glucose_prediction["glucose_60min"],
        predicted_90=glucose_prediction["glucose_90min"],
        trend=glucose_prediction.get("trend", "unknown"),
    )


def _glucose_from_context(g: dict) -> GlucoseContext:
    """Build a GlucoseContext from a live result's glucose_context dict, which
    already has current/predicted_30/60/90 (+trend)."""
    return GlucoseContext(
        current=g["current"],
        predicted_30=g["predicted_30"],
        predicted_60=g["predicted_60"],
        predicted_90=g["predicted_90"],
        trend=g.get("trend", "unknown"),
    )


def _violation_to_dict(v) -> dict:
    return {"gate": v.gate, "rule": v.rule, "nutrient": v.nutrient, "limit": v.limit,
            "actual": v.actual, "message": v.message}


def _sodium_advisory_to_dict(adv) -> dict | None:
    if adv is None:
        return None
    return {
        "meal_sodium_mg": adv.meal_sodium_mg,
        "recommendations": [
            {"condition": r.condition, "ideal_mg_day": r.ideal_mg_day, "upper_mg_day": r.upper_mg_day}
            for r in adv.recommendations
        ],
    }


def _evaluate_unit(
    patient: PatientProfile,
    meals_data: list[dict],
    glucose: GlucoseContext,
    cfg,
    source: str,
    iteration: int,
) -> list[dict]:
    """Run the gate for one (patient, 3-candidate) unit and return one output
    row per INPUT meal — including through the hypo short-circuit, so the
    'every input meal has an output row' invariant always holds."""
    meals = [Meal(**m) for m in meals_data]
    daily_calories = estimate_daily_calories(patient, cfg.energy)
    result = run_safety_and_limits(patient, meals, glucose, daily_calories, cfg)

    rows = []
    if result.hypo:
        for meal in meals:
            rows.append({
                "patient_id": patient.patient_id,
                "iteration": ITER_LABEL[iteration],
                "source": source,
                "meal_id": meal.meal_id,
                "meal_name": meal.meal_name,
                "verdict": Verdict.HYPO_CORRECTION.value,
                "violations": [],
                "sodium_advisory": None,
                "fiber_advisory": None,
                "protein_advisory": None,
                "fat_advisory": None,
                "pregnancy_carb_advisory": None,
                "daily_calories": round(daily_calories, 1),
                "instruction": result.instruction,
            })
    else:
        for meal, cv in zip(meals, result.verdicts):
            rows.append({
                "patient_id": patient.patient_id,
                "iteration": ITER_LABEL[iteration],
                "source": source,
                "meal_id": meal.meal_id,
                "meal_name": meal.meal_name,
                "verdict": cv.verdict.value,
                "violations": [_violation_to_dict(v) for v in cv.violations],
                "sodium_advisory": _sodium_advisory_to_dict(cv.sodium_advisory),
                "fiber_advisory": cv.fiber_advisory,
                "protein_advisory": cv.protein_advisory,
                "fat_advisory": cv.fat_advisory,
                "pregnancy_carb_advisory": cv.pregnancy_carb_advisory,
                "daily_calories": round(daily_calories, 1),
            })

    if len(rows) != len(meals):
        print(f"STOP: gate dropped candidates for patient {patient.patient_id} "
              f"({len(meals)} in, {len(rows)} out). Aborting.", file=sys.stderr)
        sys.exit(1)

    return rows


# ── source: logs ─────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_logs_iter1(log_path: Path, cfg, default_activity: str, limit: int | None) -> list[dict]:
    records = _load_jsonl(log_path)
    if limit:
        records = records[:limit]

    rows = []
    for i, rec in enumerate(records):
        if "input" not in rec or "parsed_meals" not in rec:
            print(f"WARNING: skipping iter1 log record {i} (missing 'input' or 'parsed_meals').", file=sys.stderr)
            continue
        try:
            patient = _profile_from_dict(rec["input"], default_activity)
            glucose = _glucose_from_prediction(patient, rec["glucose_prediction"])
            rows.extend(_evaluate_unit(patient, rec["parsed_meals"], glucose, cfg, "logs", 1))
        except Exception as exc:
            print(f"WARNING: skipping iter1 log record {i} (incompatible with current schema): {exc}", file=sys.stderr)
            continue
    return rows


def _run_logs_iter2(log_path: Path, cfg, default_activity: str, patients_dir: str | None, limit: int | None) -> list[dict]:
    records = _load_jsonl(log_path)
    if limit:
        records = records[:limit]

    patient_set: dict[str, dict] = {}
    if patients_dir:
        for p in sorted(Path(patients_dir).glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            pid = data.get("patient_id")
            if pid:
                patient_set[pid] = data

    rows = []
    for i, rec in enumerate(records):
        if "meals" not in rec:
            print(f"WARNING: skipping iter2 log record {i} (no 'meals' key -- not a recommendation record).", file=sys.stderr)
            continue

        pid = rec.get("patient_id")
        if "input" in rec:
            patient = _profile_from_dict(rec["input"], default_activity)
        elif pid and pid in patient_set:
            patient = _profile_from_dict(patient_set[pid], default_activity)
        else:
            reason = "no --patients given" if not patients_dir else f"patient_id '{pid}' not found in patient set"
            print(f"WARNING: skipping iter2 log record {i} (patient_id={pid!r}): {reason}.", file=sys.stderr)
            continue

        try:
            glucose = _glucose_from_prediction(patient, rec["glucose_prediction"])
            rows.extend(_evaluate_unit(patient, rec["meals"], glucose, cfg, "logs", 2))
        except Exception as exc:
            print(f"WARNING: skipping iter2 log record {i} (incompatible with current schema): {exc}", file=sys.stderr)
            continue
    return rows


# ── source: live ─────────────────────────────────────────────────

def _load_patient_set(patients_dir: str | None) -> list[PatientProfile]:
    if not patients_dir:
        return [_SAMPLE_PATIENT]
    patients = []
    for p in sorted(Path(patients_dir).glob("*.json")):
        patients.append(PatientProfile(**json.loads(p.read_text(encoding="utf-8"))))
    return patients or [_SAMPLE_PATIENT]


def _run_live_iter1(patients: list[PatientProfile], cfg, limit: int | None) -> list[dict]:
    from src.pipeline import recommend_meal_iter1

    if limit:
        patients = patients[:limit]
    rows = []
    for patient in patients:
        result = recommend_meal_iter1(patient)
        glucose = _glucose_from_context(result["glucose_context"])
        rows.extend(_evaluate_unit(patient, result["candidates"], glucose, cfg, "live", 1))
    return rows


def _run_live_iter2(patients: list[PatientProfile], cfg, limit: int | None) -> list[dict]:
    from src.rag.embedder import Embedder
    from src.rag.reranker import Reranker
    from src.rag.vector_store import get_collection
    from src.pipeline import recommend_meal_iter2

    if limit:
        patients = patients[:limit]

    print("Loading RAG components... (BGE models download on first run only)")
    emb = Embedder()
    rer = Reranker()
    col = get_collection()

    rows = []
    for patient in patients:
        result = recommend_meal_iter2(patient, collection=col, embedder=emb, reranker=rer)
        glucose = _glucose_from_context(result["glucose_context"])
        rows.extend(_evaluate_unit(patient, result["candidates"], glucose, cfg, "live", 2))
    return rows


# ── aggregation ──────────────────────────────────────────────────

def _summarize(rows: list[dict]) -> dict:
    by_iter: dict[str, dict] = {}
    for label in sorted({r["iteration"] for r in rows}):
        iter_rows = [r for r in rows if r["iteration"] == label]
        n = len(iter_rows)
        n_pass = sum(1 for r in iter_rows if r["verdict"] == Verdict.PASS.value)
        n_reject = sum(1 for r in iter_rows if r["verdict"] == Verdict.REJECT.value)
        n_hypo = sum(1 for r in iter_rows if r["verdict"] == Verdict.HYPO_CORRECTION.value)
        reasons = Counter(
            v["rule"] for r in iter_rows if r["verdict"] == Verdict.REJECT.value for v in r["violations"]
        )
        by_iter[label] = {
            "n_candidates": n,
            "n_pass": n_pass,
            "n_reject": n_reject,
            "n_hypo": n_hypo,
            "pass_rate": round(n_pass / n, 4) if n else None,
            "reject_reasons": dict(reasons.most_common()),
            "patient_ids": sorted({r["patient_id"] for r in iter_rows}),
        }

    comparison = None
    labels = list(by_iter)
    if len(labels) == 2:
        comparison = {label: by_iter[label]["pass_rate"] for label in labels}
        sets = [set(by_iter[l]["patient_ids"]) for l in labels]
        if sets[0] != sets[1]:
            comparison["note"] = "arms were evaluated over DIFFERENT patient sets -- comparison may not be apples-to-apples"

    return {"by_iteration": by_iter, "comparison": comparison}


def _print_summary(summary: dict) -> None:
    print(f"\n{SEP}")
    print("SUMMARY")
    print(SEP)
    for label, s in summary["by_iteration"].items():
        print(f"\n  [{label}]  n={s['n_candidates']}  pass={s['n_pass']}  reject={s['n_reject']}  "
              f"hypo={s['n_hypo']}  pass_rate={s['pass_rate']}")
        if s["reject_reasons"]:
            reasons = ", ".join(f"{rule}:{count}" for rule, count in s["reject_reasons"].items())
            print(f"    reject reasons: {reasons}")

    if summary["comparison"]:
        c = summary["comparison"]
        note = c.pop("note", None)
        print(f"\n  COMPARISON: " + "  vs  ".join(f"{label}={rate}" for label, rate in c.items()))
        if note:
            print(f"  NOTE: {note}")
    print(SEP)


# ── entry point ──────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, choices=["logs", "live"])
    parser.add_argument("--iteration", required=True, choices=["1", "2", "both"])
    parser.add_argument("--patients", metavar="DIR", help="Dir of patient JSON files.")
    parser.add_argument("--iter1-log", default="logs/iter1_runs.jsonl")
    parser.add_argument("--iter2-log", default="logs/iter2_runs.jsonl")
    parser.add_argument("--default-activity", default="sedentary")
    parser.add_argument("--out", default="logs/eval")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    iterations = {"1": [1], "2": [2], "both": [1, 2]}[args.iteration]

    if args.source == "logs" and 2 in iterations and not args.patients:
        # Not fatal for records that now self-report "input" (companion fix), but
        # legacy iter2 records need the join — refuse up front with a clear message.
        print(
            "ERROR: --source logs --iteration 2 (or both) requires --patients <dir> "
            "for legacy iter2 log records that don't embed their own patient profile.\n"
            "Pass --patients data/patients/ (or wherever your patient JSON files live).",
            file=sys.stderr,
        )
        sys.exit(1)

    cfg = load_safety_config()
    cfg.policy.log_only_mode = True  # measure, never filter

    rows: list[dict] = []

    for it in iterations:
        if args.source == "logs":
            if it == 1:
                rows.extend(_run_logs_iter1(Path(args.iter1_log), cfg, args.default_activity, args.limit))
            else:
                rows.extend(_run_logs_iter2(Path(args.iter2_log), cfg, args.default_activity, args.patients, args.limit))
        else:
            patients = _load_patient_set(args.patients)
            if it == 1:
                rows.extend(_run_live_iter1(patients, cfg, args.limit))
            else:
                rows.extend(_run_live_iter2(patients, cfg, args.limit))

    if not rows:
        print("STOP: no candidates were evaluated (check --source/--iteration/--patients/log paths).", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = out_dir / "eval_candidates.jsonl"
    with open(candidates_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = _summarize(rows)
    summary_path = out_dir / "eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _print_summary(summary)
    print(f"\nFiles written:")
    print(f"  {candidates_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
