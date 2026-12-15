"""Pydantic config models + loader for config/safety_limits.yaml (v4)."""

from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import BaseModel, model_validator

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "safety_limits.yaml"


class RegimeBand(BaseModel):
    current_ge: float | None = None
    current_lo: float | None = None
    current_hi: float | None = None
    max_ge: float | None = None
    max_lo: float | None = None
    max_hi: float | None = None


class MainMealCarbBand(BaseModel):
    """Main-meal carbohydrate rule for one glucose regime.

    Non-pregnant limits are fixed gram ceilings. Pregnancy limits are stored as
    the proportion of daily energy assigned to carbohydrate and are converted
    to a meal-specific gram ceiling at runtime.
    """

    non_pregnant_g: float
    pregnant_energy_ratio: float


class SnackCarbCeilingBand(BaseModel):
    non_pregnant: float
    pregnant: float


class GlucoseAwareConfig(BaseModel):
    hypo_threshold: float
    regimes: dict[str, RegimeBand]
    carb_ceiling: dict[str, MainMealCarbBand]
    snack_carb_ceiling: SnackCarbCeilingBand
    pregnancy_min_daily_carbs_g: float


class CkdConfig(BaseModel):
    protein_g_per_kg: float


class PregnancyConfig(BaseModel):
    terms_file: str


class AllergyConfig(BaseModel):
    aliases_file: str


class SpecificConditionConfig(BaseModel):
    ckd: CkdConfig
    pregnancy: PregnancyConfig
    allergy: AllergyConfig


class SodiumBand(BaseModel):
    ideal_mg_day: float | None = None
    upper_mg_day: float


class SodiumAdvisoryConfig(BaseModel):
    hypertension_cvd: SodiumBand
    ckd: SodiumBand


class DailyRatios(BaseModel):
    carbs: float
    protein: float
    fat: float


class LimitSheetConfig(BaseModel):
    daily_ratios: DailyRatios
    fiber_per_1000kcal: float
    satfat_ratio: float


class ActivityFactorRange(BaseModel):
    lower: float
    upper_exclusive: float


class EnergyConfig(BaseModel):
    method: str
    activity_factor_selection: str
    activity_factors: dict[str, float]
    activity_factor_ranges: dict[str, ActivityFactorRange]
    activity_category_definitions: dict[str, str]
    references: list[str] = []

    @model_validator(mode="after")
    def validate_activity_factors(self) -> "EnergyConfig":
        expected = {"sedentary", "low_active", "active", "very_active"}
        factor_keys = set(self.activity_factors)
        range_keys = set(self.activity_factor_ranges)
        definition_keys = set(self.activity_category_definitions)

        if factor_keys != expected:
            raise ValueError(
                "energy.activity_factors must define exactly: "
                "sedentary, low_active, active, very_active"
            )
        if range_keys != expected:
            raise ValueError(
                "energy.activity_factor_ranges must define exactly: "
                "sedentary, low_active, active, very_active"
            )
        if definition_keys != expected:
            raise ValueError(
                "energy.activity_category_definitions must define exactly: "
                "sedentary, low_active, active, very_active"
            )

        for level in expected:
            factor = self.activity_factors[level]
            band = self.activity_factor_ranges[level]
            if not (band.lower <= factor < band.upper_exclusive):
                raise ValueError(
                    f"Activity factor {factor} for {level} is outside its "
                    f"configured range [{band.lower}, {band.upper_exclusive})."
                )
        return self


class PolicyConfig(BaseModel):
    hypo_short_circuits: bool
    log_only_mode: bool


class SafetyLimitConfig(BaseModel):
    glucose_aware: GlucoseAwareConfig
    specific_condition: SpecificConditionConfig
    sodium_advisory: SodiumAdvisoryConfig
    limit_sheet: LimitSheetConfig
    energy: EnergyConfig
    policy: PolicyConfig


def load_safety_config(path: Path | None = None) -> SafetyLimitConfig:
    """Load and validate config/safety_limits.yaml."""
    p = path or _CONFIG_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return SafetyLimitConfig(**data)
