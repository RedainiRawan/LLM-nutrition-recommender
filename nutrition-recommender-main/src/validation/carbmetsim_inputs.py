"""Maps PatientProfile + Meal data into CarbMetSim's four input file formats.

All numeric coefficients come from config/carbmetsim.yaml — no magic numbers here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from src.generation.meal_schema import Meal
from src.input.patient_profile import PatientProfile

_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[2] / "carbmetsim" / "templates" / "params_t2d.txt"
)

_MIN_AGE = 20
_MAX_AGE = 79  # HumanBody::setVO2Max() exit(-1)s outside [20, 79]


class SimulatorInputError(ValueError):
    """Raised when patient/meal data cannot be mapped to a valid simulator input."""


@dataclass
class CarbMetSimInputs:
    """Filesystem-ready CarbMetSim input file contents for one meal simulation."""

    foods_content: str
    exercise_content: str
    params_content: str
    events_content: str
    total_grams: int
    foods_row: str
    params_overrides: dict


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _slugify(name: str) -> str:
    """CarbMetSim's foodsfile parses `description` by whitespace — it must contain none."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return slug or "meal"


def _minutes_to_dhm(total_minutes: int) -> str:
    days, rem = divmod(total_minutes, 1440)
    hours, minutes = divmod(rem, 60)
    return f"{days}:{hours}:{minutes}"


def compute_param_overrides(patient: PatientProfile, cfg: dict) -> dict:
    """The six patient-derived params-file lines, keyed by 'ALL <ORGAN> <parameter>'."""
    if patient.age < _MIN_AGE or patient.age > _MAX_AGE:
        raise SimulatorInputError(
            f"CarbMetSim only supports ages {_MIN_AGE}-{_MAX_AGE} "
            f"(HumanBody::setVO2Max hard bound); got {patient.age}."
        )

    fitness_table = cfg["fitness_percentile"]
    if patient.physical_activity_level not in fitness_table:
        raise SimulatorInputError(
            f"No fitness_percentile mapping for activity level "
            f"{patient.physical_activity_level!r} in config/carbmetsim.yaml."
        )

    gender_code = 0 if patient.gender == "male" else 1
    base_glucose = _clamp(mean(patient.cgm_readings), 90.0, 250.0)
    high_glucose = base_glucose + 150.0

    return {
        "ALL HUMAN_BODY bodyWeight_": patient.weight,
        "ALL HUMAN_BODY age_": patient.age,
        "ALL HUMAN_BODY gender_": gender_code,
        "ALL HUMAN_BODY fitnessLevel_": fitness_table[patient.physical_activity_level],
        "ALL BLOOD baseGlucoseLevel_": base_glucose,
        "ALL BLOOD highGlucoseLevel_": high_glucose,
    }


def build_params_content(overrides: dict) -> str:
    """Render the T2D template with its six patient-derived lines overridden."""
    template_lines = _TEMPLATE_PATH.read_text().splitlines()
    out_lines = []
    applied = set()
    for line in template_lines:
        key = " ".join(line.split()[:3])  # "ALL <ORGAN> <parameter>"
        if key in overrides:
            out_lines.append(f"{key} {overrides[key]}")
            applied.add(key)
        else:
            out_lines.append(line)

    missing = set(overrides) - applied
    if missing:
        raise SimulatorInputError(
            f"carbmetsim/templates/params_t2d.txt is missing expected line(s): {sorted(missing)}"
        )
    return "\n".join(out_lines) + "\n"


def compute_rag_fraction(gi_value: float, cfg: dict) -> float:
    """Linear GI -> RAG-fraction map, clamped to the configured bounds.

    Anchored on the three category midpoints: GI 40 -> 0.30, GI 62 -> 0.54,
    GI 85 -> 0.80.
    """
    mapping_cfg = cfg["rag_sag_mapping"]
    return _clamp(
        mapping_cfg["gi_slope"] * gi_value + mapping_cfg["gi_intercept"],
        mapping_cfg["f_rag_min"],
        mapping_cfg["f_rag_max"],
    )


def build_foods_content(meal: Meal, cfg: dict) -> tuple[str, int]:
    """Aggregate all components into one foodsfile row.

    Stomach::addFood() pools RAG/SAG/protein/fat into shared totals regardless,
    so per-component rows would be mathematically identical to one aggregate
    row while adding failure modes for nothing.
    """
    total_rag = 0.0
    total_sag = 0.0
    total_protein = 0.0
    total_fat = 0.0
    total_grams = 0.0

    for component in meal.components:
        available_carb = max(component.carbs - component.fiber, 0.0)
        f_rag = compute_rag_fraction(component.gi_value, cfg)
        total_rag += available_carb * f_rag
        total_sag += available_carb * (1.0 - f_rag)
        total_protein += component.protein
        total_fat += component.fat
        total_grams += component.grams

    grams_int = round(total_grams)
    description = _slugify(meal.meal_name)
    row = (
        f"1 {description} {grams_int} "
        f"{total_rag:.4f} {total_sag:.4f} {total_protein:.4f} {total_fat:.4f}"
    )
    return row, grams_int


def build_exercise_content() -> str:
    """Required argument even though no exercise events are fired (Iteration 4 scope)."""
    return "1 Walk 5\n"


def build_events_content(total_grams: int, cfg: dict) -> str:
    sched = cfg["schedule"]
    fire_at = _minutes_to_dhm(sched["warmup_minutes"])
    halt_at = _minutes_to_dhm(sched["halt_minutes"])
    return f"{fire_at} 0 1 {total_grams}\n{halt_at} 2 0 0\n"


def build_inputs(patient: PatientProfile, meal: Meal, cfg: dict) -> CarbMetSimInputs:
    """Build all four CarbMetSim input file contents for one patient/meal pair."""
    foods_row, total_grams = build_foods_content(meal, cfg)
    overrides = compute_param_overrides(patient, cfg)
    return CarbMetSimInputs(
        foods_content=foods_row + "\n",
        exercise_content=build_exercise_content(),
        params_content=build_params_content(overrides),
        events_content=build_events_content(total_grams, cfg),
        total_grams=total_grams,
        foods_row=foods_row,
        params_overrides=overrides,
    )
