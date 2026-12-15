"""Validates and sanitizes all patient input fields before pipeline execution."""

import logging

from src.input.patient_profile import (
    PatientProfile,
    VALID_ACTIVITY_LEVELS,
    VALID_CONDITIONS,
    VALID_MEAL_TYPES,
)

logger = logging.getLogger(__name__)


def validate(patient: PatientProfile) -> PatientProfile:
    """Validate a PatientProfile; raise ValueError on invalid data.

    Checks:
    - conditions ⊆ VALID_CONDITIONS
    - requested_meal_type ∈ VALID_MEAL_TYPES
    - physical_activity_level ∈ VALID_ACTIVITY_LEVELS
    - len(cgm_readings) == 20
    """
    invalid_conditions = set(patient.conditions) - VALID_CONDITIONS
    if invalid_conditions:
        raise ValueError(
            f"Unknown conditions: {invalid_conditions}. Valid: {VALID_CONDITIONS}"
        )

    if patient.requested_meal_type not in VALID_MEAL_TYPES:
        raise ValueError(
            f"Invalid meal type '{patient.requested_meal_type}'. Valid: {VALID_MEAL_TYPES}"
        )

    if patient.physical_activity_level not in VALID_ACTIVITY_LEVELS:
        raise ValueError(
            f"Invalid physical_activity_level '{patient.physical_activity_level}'. "
            f"Valid: {VALID_ACTIVITY_LEVELS}"
        )

    if len(patient.cgm_readings) != 20:
        raise ValueError(
            f"Expected 20 CGM readings, got {len(patient.cgm_readings)}"
        )

    return patient
