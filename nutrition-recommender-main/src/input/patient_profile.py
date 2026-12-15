"""Pydantic data model for a patient's clinical and CGM profile."""

from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator


VALID_CONDITIONS = frozenset([
    "obesity",
    "chronic_kidney_disease",
    "hypertension",
    "cardiovascular_disease",
    "pregnancy",
])

VALID_MEAL_TYPES = frozenset(["breakfast", "lunch", "dinner", "snack"])

CANONICAL_ACTIVITY_LEVELS = frozenset([
    "sedentary",
    "low_active",
    "active",
    "very_active",
])

# Definitions adapted from the Academy of Nutrition and Dietetics activity
# categories. They can be reused by a dropdown/help-text layer so category
# assignment is explicit rather than an undocumented free-text choice.
ACTIVITY_LEVEL_DESCRIPTIONS = {
    "sedentary": "Typical daily living activities only.",
    "low_active": (
        "Typical daily living activities plus approximately 30 to 60 minutes "
        "of daily moderate activity."
    ),
    "active": (
        "Typical daily living activities plus at least 60 minutes of daily "
        "moderate activity."
    ),
    "very_active": (
        "Typical daily living activities plus at least 60 minutes of daily "
        "moderate activity and additional vigorous or extended moderate activity."
    ),
}

# Backward compatibility for patient JSON files created under the previous
# five-level scheme. New records should use the four canonical AND/DRI labels.
LEGACY_ACTIVITY_LEVEL_ALIASES = {
    "lightly_active": "low_active",
    "moderately_active": "active",
    "extra_active": "very_active",
}

VALID_ACTIVITY_LEVELS = frozenset(
    CANONICAL_ACTIVITY_LEVELS | LEGACY_ACTIVITY_LEVEL_ALIASES.keys()
)

ActivityLevel = Literal[
    "sedentary",
    "low_active",
    "active",
    "very_active",
]


class PatientProfile(BaseModel):
    """Complete patient profile used as the system's primary input."""

    patient_id: str
    age: int = Field(..., ge=0, le=120)
    gender: Literal["male", "female"]
    weight: float = Field(..., gt=0)        # kg
    height: float = Field(..., gt=0)        # cm
    diabetes_duration: int = Field(..., ge=0)   # years since diagnosis
    smoking_years: int = Field(..., ge=0)        # 0 if non-smoker
    conditions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    cgm_readings: list[float] = Field(..., min_length=1)
    requested_meal_type: Literal["breakfast", "lunch", "dinner", "snack"]
    # Missing on legacy records defaults to sedentary. Legacy activity labels
    # are normalised by the validator below.
    physical_activity_level: ActivityLevel = "sedentary"

    @field_validator("physical_activity_level", mode="before")
    @classmethod
    def normalize_activity_level(cls, value: object) -> str:
        """Normalise display text and legacy activity labels to four categories."""
        if value is None or str(value).strip() == "":
            return "sedentary"

        normalized = (
            str(value)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )
        normalized = LEGACY_ACTIVITY_LEVEL_ALIASES.get(normalized, normalized)

        if normalized not in CANONICAL_ACTIVITY_LEVELS:
            allowed = ", ".join(sorted(CANONICAL_ACTIVITY_LEVELS))
            raise ValueError(
                f"Unsupported physical activity level {value!r}. "
                f"Use one of: {allowed}."
            )
        return normalized

    @computed_field  # type: ignore[prop-decorator]
    @property
    def bmi(self) -> float:
        """BMI computed from weight/height — never accepted as input."""
        return self.weight / (self.height / 100) ** 2

    @computed_field  # type: ignore[prop-decorator]
    @property
    def current_glucose(self) -> float:
        """Current glucose is the last reading in the CGM sequence."""
        return self.cgm_readings[-1]
