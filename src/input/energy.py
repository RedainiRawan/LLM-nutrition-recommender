"""Resting metabolic rate and daily energy estimation.

The implementation follows the Academy of Nutrition and Dietetics energy-needs
workflow: estimate resting metabolic rate (RMR) with the Mifflin-St Jeor
equation when indirect calorimetry is unavailable, then multiply RMR by a
physical-activity factor.

The activity-factor ranges come from the Academy's Adult Weight Management
Evidence-Based Nutrition Practice Guideline. The single factors configured for
this software are operational midpoints of those ranges; the guideline itself
specifies ranges, not mandatory point values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.input.patient_profile import PatientProfile
from src.validation.safety_config import EnergyConfig


@dataclass(frozen=True)
class EnergyEstimate:
    """Transparent output of the two-step energy calculation."""

    rmr_kcal_day: float
    activity_level: str
    activity_factor: float
    total_energy_kcal_day: float
    method: str = "Mifflin-St Jeor RMR multiplied by activity factor"

    def as_dict(self) -> dict[str, float | str]:
        """Return JSON-serialisable calculation metadata."""
        return asdict(self)


def estimate_resting_metabolic_rate(patient: PatientProfile) -> float:
    """Estimate RMR in kcal/day using the rounded Mifflin-St Jeor equations.

    Men:    RMR = 10W + 6.25H - 5A + 5
    Women:  RMR = 10W + 6.25H - 5A - 161

    W is actual body weight in kilograms, H is height in centimetres, and A is
    age in years. The result is an estimate of *resting* metabolic rate, not a
    measured basal metabolic rate.
    """
    weight_kg = patient.weight
    height_cm = patient.height
    age_years = patient.age

    sex_constant = 5 if patient.gender == "male" else -161
    rmr = (
        10.0 * weight_kg
        + 6.25 * height_cm
        - 5.0 * age_years
        + sex_constant
    )

    if rmr <= 0:
        raise ValueError(
            "Mifflin-St Jeor produced a non-positive RMR; check age, weight, "
            "height, and sex inputs."
        )
    return float(rmr)


def estimate_energy(patient: PatientProfile, cfg: EnergyConfig) -> EnergyEstimate:
    """Estimate RMR and total daily energy using the configured activity factor."""
    activity_level = patient.physical_activity_level
    try:
        activity_factor = cfg.activity_factors[activity_level]
    except KeyError as exc:
        allowed = ", ".join(sorted(cfg.activity_factors))
        raise ValueError(
            f"Unsupported physical_activity_level={activity_level!r}. "
            f"Allowed canonical values: {allowed}."
        ) from exc

    rmr = estimate_resting_metabolic_rate(patient)
    total_energy = rmr * activity_factor

    return EnergyEstimate(
        rmr_kcal_day=rmr,
        activity_level=activity_level,
        activity_factor=float(activity_factor),
        total_energy_kcal_day=float(total_energy),
    )


def estimate_daily_calories(patient: PatientProfile, cfg: EnergyConfig) -> float:
    """Backward-compatible helper returning total estimated kcal/day only."""
    return estimate_energy(patient, cfg).total_energy_kcal_day
