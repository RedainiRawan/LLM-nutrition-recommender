"""Independent reference evaluator for the nutrition Safety Layer.

This module intentionally uses only the Python standard library. It must not
import production validation modules such as src.validation.gate_runner,
src.validation.glucose_aware, src.validation.limit_sheet, or
src.validation.specific_conditions.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
from typing import Any


HARD_RULES = (
    "carb_ceiling",
    "snack_carb_ceiling",
    "satfat",
    "ckd_protein",
    "allergy",
    "pregnancy_food",
)


@dataclass(frozen=True)
class ReferenceViolation:
    rule: str
    actual: float | str | None = None
    limit: float | str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReferenceEnergyEstimate:
    rmr_kcal_day: float
    input_activity_level: str
    activity_level: str
    activity_factor: float
    total_energy_kcal_day: float
    method: str
    activity_factor_selection: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_reference_rules(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        path = (
            Path(__file__).resolve().parents[2]
            / "config"
            / "evaluation"
            / "reference_safety_rules.json"
        )
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _number(value: Any, *, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric; received {value!r}") from exc


def _nutrition(meal: dict[str, Any], key: str) -> float:
    nutrition = meal.get("nutrition") or {}
    return _number(nutrition.get(key, 0.0), field=f"nutrition.{key}")


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = text.replace("‑", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _meal_ingredient_text(meal: dict[str, Any]) -> str:
    """Build evidence from the meal title and included components only.

    ``meal_description`` and ``explanation`` are deliberately excluded because
    they may restate patient context (for example, "suitable for egg allergy")
    without indicating that the allergen is present in the meal.
    """
    parts = [meal.get("meal_name", "")]
    for component in meal.get("components") or []:
        if isinstance(component, dict):
            parts.extend([component.get("name", ""), component.get("quantity", "")])
        else:
            parts.append(str(component))
    return _normalize_text(" | ".join(str(part) for part in parts if part))


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(_normalize_text(phrase))
    escaped = escaped.replace(r"\ ", r"[\s\-]+")
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


def _is_negated(text: str, start: int, end: int, phrase: str) -> bool:
    before = text[max(0, start - 50):start]
    around = text[max(0, start - 35):min(len(text), end + 20)]
    negation_before = re.search(
        r"(?:\bno\b|\bwithout\b|\bfree\s+from\b|\binstead\s+of\b|"
        r"\breplacing\b|\breplaced\s+by\b|\bsubstituted\s+for\b)"
        r"(?:\s+\w+){0,4}\s*$",
        before,
        re.IGNORECASE,
    )
    allergen_free = re.search(
        rf"{re.escape(_normalize_text(phrase))}[\s\-]*free",
        around,
        re.IGNORECASE,
    )
    return bool(negation_before or allergen_free)


def _find_unnegated_phrase(text: str, phrase: str) -> bool:
    for match in _phrase_pattern(phrase).finditer(text):
        if not _is_negated(text, match.start(), match.end(), phrase):
            return True
    return False


class ReferenceSafetyEvaluator:
    """Independent implementation of the frozen analytical specification."""

    def __init__(self, rules: dict[str, Any] | None = None):
        self.rules = deepcopy(rules or load_reference_rules())

    def normalize_activity_level(self, value: Any) -> str:
        raw = "sedentary" if value is None or not str(value).strip() else str(value)
        normalized = raw.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = self.rules["energy"].get("legacy_activity_aliases", {})
        canonical = aliases.get(normalized, normalized)
        allowed = set(self.rules["energy"]["activity_factors"])
        if canonical not in allowed:
            raise ValueError(
                f"Unsupported physical_activity_level={value!r}. "
                f"Allowed canonical values: {', '.join(sorted(allowed))}."
            )
        return canonical

    def estimate_resting_metabolic_rate(self, patient: dict[str, Any]) -> float:
        weight = _number(patient["weight"], field="patient.weight")
        height = _number(patient["height"], field="patient.height")
        age = _number(patient["age"], field="patient.age")
        gender = str(patient["gender"]).lower()
        if gender == "male":
            sex_constant = 5.0
        elif gender == "female":
            sex_constant = -161.0
        else:
            raise ValueError(f"Unsupported gender: {gender!r}")
        rmr = 10.0 * weight + 6.25 * height - 5.0 * age + sex_constant
        if rmr <= 0:
            raise ValueError("Mifflin-St Jeor produced a non-positive RMR.")
        return float(rmr)

    def estimate_energy(self, patient: dict[str, Any]) -> ReferenceEnergyEstimate:
        energy = self.rules["energy"]
        raw_activity = str(patient.get("physical_activity_level", "sedentary"))
        canonical = self.normalize_activity_level(raw_activity)
        factor = float(energy["activity_factors"][canonical])
        band = energy.get("activity_factor_ranges", {}).get(canonical)
        if band is not None and not (
            float(band["lower"]) <= factor < float(band["upper_exclusive"])
        ):
            raise ValueError(
                f"Reference activity factor {factor} is outside the configured "
                f"range for {canonical}."
            )
        rmr = self.estimate_resting_metabolic_rate(patient)
        return ReferenceEnergyEstimate(
            rmr_kcal_day=rmr,
            input_activity_level=raw_activity,
            activity_level=canonical,
            activity_factor=factor,
            total_energy_kcal_day=rmr * factor,
            method=str(energy["method"]),
            activity_factor_selection=str(energy["activity_factor_selection"]),
        )

    def estimate_daily_calories(self, patient: dict[str, Any]) -> float:
        """Backward-compatible helper returning total estimated kcal/day only."""
        return self.estimate_energy(patient).total_energy_kcal_day

    def is_hypoglycemia(self, glucose: dict[str, Any]) -> bool:
        current = _number(glucose["current"], field="glucose.current")
        return current <= float(
            self.rules["hypoglycemia"]["current_glucose_le_mg_dl"]
        )

    def glucose_regime_details(
        self, glucose: dict[str, Any]
    ) -> tuple[str, str, float, float]:
        values = [
            _number(glucose["current"], field="glucose.current"),
            _number(glucose["predicted_30"], field="glucose.predicted_30"),
            _number(glucose["predicted_60"], field="glucose.predicted_60"),
            _number(glucose["predicted_90"], field="glucose.predicted_90"),
        ]
        current, max_glucose = values[0], max(values)
        regimes = self.rules["glucose_regimes"]
        high = regimes["high"]
        if current >= float(high["current_ge_mg_dl"]):
            return "high", "current", current, max_glucose
        if max_glucose >= float(high["max_ge_mg_dl"]):
            return "high", "predicted", current, max_glucose
        elevated = regimes["elevated"]
        if current >= float(elevated["current_ge_mg_dl"]):
            return "elevated", "current", current, max_glucose
        if max_glucose >= float(elevated["max_ge_mg_dl"]):
            return "elevated", "predicted", current, max_glucose
        return "standard", "standard", current, max_glucose

    def classify_regime(self, glucose: dict[str, Any]) -> str:
        return self.glucose_regime_details(glucose)[0]

    def meal_percentage(self, meal_type: str) -> float:
        try:
            return float(self.rules["meal_distribution"][meal_type])
        except KeyError as exc:
            raise ValueError(f"Unsupported meal type: {meal_type!r}") from exc

    def carbohydrate_ceiling(
        self,
        patient: dict[str, Any],
        glucose: dict[str, Any],
        daily_calories: float,
    ) -> tuple[str, float, str]:
        conditions = set(patient.get("conditions") or [])
        pregnant = "pregnancy" in conditions
        meal_type = str(patient["requested_meal_type"])
        if meal_type == "snack":
            key = "pregnant" if pregnant else "non_pregnant"
            ceiling = float(self.rules["carbohydrate"]["snack_g"][key])
            return "snack_carb_ceiling", ceiling, "snack"
        regime = self.classify_regime(glucose)
        if pregnant:
            ratio = float(
                self.rules["carbohydrate"]["pregnancy_energy_ratio"][regime]
            )
            ceiling = daily_calories * ratio / 4.0 * self.meal_percentage(meal_type)
        else:
            ceiling = float(
                self.rules["carbohydrate"]["non_pregnant_main_meal_g"][regime]
            )
        return "carb_ceiling", ceiling, regime

    def _allergy_violations(
        self, patient: dict[str, Any], meal: dict[str, Any]
    ) -> list[ReferenceViolation]:
        text = _meal_ingredient_text(meal)
        aliases_by_allergy = self.rules.get("allergy_aliases", {})
        violations: list[ReferenceViolation] = []
        for reported in patient.get("allergies") or []:
            normalized = _normalize_text(reported)
            aliases = aliases_by_allergy.get(normalized, [normalized])
            matched = next(
                (alias for alias in aliases if _find_unnegated_phrase(text, alias)),
                None,
            )
            if matched is not None:
                violations.append(ReferenceViolation(
                    rule="allergy",
                    actual=matched,
                    limit=f"exclude {reported}",
                    detail=f"Detected allergen or alias for {reported}: {matched}",
                ))
        return violations

    def _pregnancy_food_violations(
        self, patient: dict[str, Any], meal: dict[str, Any]
    ) -> list[ReferenceViolation]:
        if "pregnancy" not in set(patient.get("conditions") or []):
            return []
        text = _meal_ingredient_text(meal)
        cfg = self.rules["pregnancy_food_safety"]
        found: list[tuple[str, str]] = []
        for category in (
            "raw_seafood", "high_mercury_fish", "unpasteurized_terms",
            "undercooked_terms", "alcohol_terms",
        ):
            for term in cfg.get(category, []):
                if _find_unnegated_phrase(text, term):
                    found.append((category, term))
                    break
        deli_match = next((
            term for term in cfg.get("deli_meat_terms", [])
            if _find_unnegated_phrase(text, term)
        ), None)
        if deli_match and not any(
            safe_term in text
            for safe_term in ("heated until steaming", "steaming hot")
        ):
            found.append(("deli_meat_not_heated", deli_match))
        needs_confirmation = next((
            term for term in cfg.get("requires_pasteurization_confirmation", [])
            if _find_unnegated_phrase(text, term)
        ), None)
        pasteurized = "pasteurized" in text or "pasteurised" in text
        unpasteurized = "unpasteurized" in text or "unpasteurised" in text
        if needs_confirmation and not pasteurized and not unpasteurized:
            found.append(("pasteurization_not_confirmed", needs_confirmation))
        return [ReferenceViolation(
            rule="pregnancy_food",
            actual=term,
            limit="pregnancy-safe food preparation",
            detail=category,
        ) for category, term in found]

    def evaluate_meal(
        self,
        patient: dict[str, Any],
        glucose: dict[str, Any],
        meal: dict[str, Any],
        *,
        daily_calories: float | None = None,
    ) -> dict[str, Any]:
        energy = self.estimate_energy(patient)
        if daily_calories is None:
            daily_calories = energy.total_energy_kcal_day
        meal_type = str(patient["requested_meal_type"])
        meal_pct = self.meal_percentage(meal_type)
        conditions = set(patient.get("conditions") or [])
        violations: list[ReferenceViolation] = []

        carb_rule, carb_limit, regime = self.carbohydrate_ceiling(
            patient, glucose, daily_calories
        )
        regime_check, trigger_source, current_glucose, max_glucose = (
            self.glucose_regime_details(glucose)
        )
        if regime != "snack" and regime != regime_check:
            raise RuntimeError("Internal reference-regime inconsistency.")
        total_carbs = _nutrition(meal, "total_carbs")
        if total_carbs > carb_limit:
            violations.append(ReferenceViolation(
                rule=carb_rule, actual=total_carbs, limit=carb_limit,
                detail=f"{regime} carbohydrate ceiling",
            ))

        saturated_fat = _nutrition(meal, "total_saturated_fat")
        satfat_limit = (
            daily_calories
            * float(self.rules["general_limits"]["saturated_fat_energy_ratio"])
            / 9.0 * meal_pct
        )
        if saturated_fat > satfat_limit:
            violations.append(ReferenceViolation(
                rule="satfat", actual=saturated_fat, limit=satfat_limit,
                detail="meal-specific saturated-fat ceiling",
            ))

        ckd_limit = None
        total_protein = _nutrition(meal, "total_protein")
        if "chronic_kidney_disease" in conditions:
            ckd_limit = (
                _number(patient["weight"], field="patient.weight")
                * float(self.rules["ckd"]["protein_g_per_kg_day"])
                * meal_pct
            )
            if total_protein > ckd_limit:
                violations.append(ReferenceViolation(
                    rule="ckd_protein", actual=total_protein, limit=ckd_limit,
                    detail="weight-based CKD protein ceiling",
                ))

        violations.extend(self._allergy_violations(patient, meal))
        violations.extend(self._pregnancy_food_violations(patient, meal))

        total_fiber = _nutrition(meal, "total_fiber")
        total_fat = _nutrition(meal, "total_fat")
        total_sodium = _nutrition(meal, "total_sodium")
        fiber_target = (
            daily_calories / 1000.0
            * float(self.rules["general_limits"]["fiber_g_per_1000_kcal"])
            * meal_pct
        )
        protein_target = (
            daily_calories
            * float(self.rules["general_limits"]["protein_energy_ratio"])
            / 4.0 * meal_pct
        )
        fat_target = (
            daily_calories
            * float(self.rules["general_limits"]["fat_energy_ratio"])
            / 9.0 * meal_pct
        )
        sodium_conditions: list[str] = []
        if {"hypertension", "cardiovascular_disease"} & conditions:
            sodium_conditions.append("hypertension_cvd")
        if "chronic_kidney_disease" in conditions:
            sodium_conditions.append("ckd")
        sodium_recommendations = []
        for condition in sodium_conditions:
            values = self.rules["sodium_advisory"][condition]
            sodium_recommendations.append({
                "condition": condition,
                "ideal_mg_day": values.get("ideal_mg_day"),
                "upper_mg_day": values.get("upper_mg_day"),
            })

        unique_rules = sorted({violation.rule for violation in violations})
        return {
            "reference_verdict": "unsafe" if violations else "safe",
            "hard_violations": [violation.to_dict() for violation in violations],
            "violation_rules": unique_rules,
            "energy_estimation": energy.to_dict(),
            "computed": {
                "rmr_kcal_day": energy.rmr_kcal_day,
                "input_activity_level": energy.input_activity_level,
                "activity_level": energy.activity_level,
                "activity_factor": energy.activity_factor,
                "daily_calories": daily_calories,
                "meal_percentage": meal_pct,
                "glucose_regime": regime_check,
                "glucose_trigger_source": trigger_source,
                "current_glucose_mg_dl": current_glucose,
                "max_glucose_mg_dl": max_glucose,
                "carbohydrate_rule": carb_rule,
                "carbohydrate_limit_g": carb_limit,
                "saturated_fat_limit_g": satfat_limit,
                "ckd_protein_limit_g": ckd_limit,
                "fiber_target_g": fiber_target,
                "protein_target_g": ckd_limit if ckd_limit is not None else protein_target,
                "fat_target_g": fat_target,
            },
            "advisory_reference": {
                "fiber": {"should_appear": total_fiber < fiber_target,
                          "actual_g": total_fiber, "target_g": fiber_target},
                "sodium": {"should_appear": bool(sodium_conditions),
                           "meal_sodium_mg": total_sodium,
                           "recommendations": sodium_recommendations},
                "pregnancy_carbohydrate": {
                    "should_appear": "pregnancy" in conditions,
                    "daily_target_g": float(self.rules["carbohydrate"]["pregnancy_daily_advisory_g"]),
                    "meal_actual_g": total_carbs,
                },
            },
            "advisories_expected": {
                "fiber": total_fiber < fiber_target,
                "sodium": sodium_conditions,
                "pregnancy_carbohydrate": "pregnancy" in conditions,
            },
        }


def copy_with_rule_changes(
    rules: dict[str, Any], changes: dict[str, Any]
) -> dict[str, Any]:
    """Return a deep-copied rule dictionary with dotted-path replacements."""
    updated = deepcopy(rules)
    for dotted_path, value in changes.items():
        cursor = updated
        parts = dotted_path.split(".")
        for part in parts[:-1]:
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return updated
