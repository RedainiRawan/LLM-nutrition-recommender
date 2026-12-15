"""Gate 1 — condition-specific safety checks.

Checks pregnancy food safety, reported food allergies, CKD protein, and builds
sodium advisories. Allergy, pregnancy-food, and CKD-protein findings are hard
rejects. Sodium remains advisory-only.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import yaml

from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.verdicts import Violation
from src.validation.safety_config import SpecificConditionConfig, SodiumAdvisoryConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def _load_pregnancy_terms(terms_file: str) -> dict[str, dict[str, list[str]]]:
    path = _PROJECT_ROOT / terms_file if not Path(terms_file).is_absolute() else Path(terms_file)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _load_allergy_aliases(aliases_file: str) -> dict:
    path = _PROJECT_ROOT / aliases_file if not Path(aliases_file).is_absolute() else Path(aliases_file)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("categories", {})


def _match_term(name_lower: str, categories: dict[str, list[str]]) -> str | None:
    for category, terms in categories.items():
        for term in terms:
            if term in name_lower:
                return category
    return None


def _normalise_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).casefold()
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalise_allergy_label(value: str) -> str:
    text = _normalise_text(value)
    text = re.sub(r"\b(allergy|allergies|allergic|intolerance|intolerant)\b", " ", text)
    text = re.sub(r"\b(to|of)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_ALLERGY_SEPARATOR = "zzallergyseparatorzz"


def _normalise_component_text(value: str) -> str:
    """Normalise a component while preserving clause boundaries.

    Clause markers prevent a negation in one comma/parenthetical clause from
    suppressing a real allergen in a later clause. Hyphens are normalised to
    spaces so expressions such as ``egg-free`` remain detectable as exclusions.
    """
    value = unicodedata.normalize("NFKD", value).casefold()
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[,;()|]+", f" {_ALLERGY_SEPARATOR} ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _is_excluded_allergen_mention(before: str, after: str) -> bool:
    """Return True when the matched allergen is explicitly absent/replaced.

    The check is restricted to the current clause. It covers direct negation
    (``no egg``), ingredient-context negation (``no marinade with egg``),
    replacement wording, and allergen-free wording without suppressing a real
    allergen mentioned after a comma or in a separate parenthetical clause.
    """
    clause_before = before.rsplit(_ALLERGY_SEPARATOR, 1)[-1]
    clause_after = after.split(_ALLERGY_SEPARATOR, 1)[0]

    before_patterns = (
        r"(?:^|\s)no(?:\s+added|\s+use\s+of)?\s+$",
        r"(?:^|\s)no(?:\s+[a-z0-9]+){1,6}\s+(?:with|containing|including|using)\s*$",
        r"(?:^|\s)without(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)(?:made|prepared|cooked|served)\s+without(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)(?:excluding|exclude|excludes)(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)free\s+from(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)(?:does\s+not|doesnt|did\s+not|didnt)\s+contain(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)not\s+containing(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)contains\s+no(?:\s+added)?(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)(?:instead\s+of|rather\s+than|in\s+place\s+of)(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)(?:replacement|substitute|alternative)\s+for(?:\s+[a-z0-9]+){0,6}\s*$",
        r"(?:^|\s)replaces(?:\s+[a-z0-9]+){0,6}\s*$",
    )

    if any(re.search(pattern, clause_before) for pattern in before_patterns):
        return True

    # Handles ``egg-free`` / ``egg free`` after normalisation.
    if re.match(r"^\s*free(?:\s|$)", clause_after):
        return True

    return False


def _contains_phrase(normalised_text: str, normalised_phrase: str) -> bool:
    """Return True only when the allergen is described as present."""
    if not normalised_phrase:
        return False

    pattern = rf"(?<![a-z0-9]){re.escape(normalised_phrase)}(?![a-z0-9])"

    for match in re.finditer(pattern, normalised_text):
        before = normalised_text[max(0, match.start() - 80):match.start()]
        after = normalised_text[match.end():match.end() + 24]

        if _is_excluded_allergen_mention(before, after):
            continue

        return True

    return False


def _resolve_allergen_groups(
    reported_allergies: list[str],
    categories: dict,
) -> list[tuple[str, str, list[str]]]:
    """Resolve free-text allergies to deterministic ingredient-term groups.

    Returns tuples of (group_key, display_label, ingredient_terms). Unknown
    allergy labels still receive exact phrase matching rather than being ignored.
    """
    resolved: dict[str, tuple[str, set[str]]] = {}

    for raw_allergy in reported_allergies:
        allergy = _normalise_allergy_label(raw_allergy)
        if not allergy:
            continue

        matched_categories: list[str] = []
        for category, payload in categories.items():
            patient_terms = {
                _normalise_text(term)
                for term in payload.get("patient_terms", [])
            }
            if allergy in patient_terms:
                matched_categories.append(category)

        if matched_categories:
            for category in matched_categories:
                payload = categories[category]
                terms = {
                    _normalise_text(term)
                    for term in payload.get("ingredient_terms", [])
                    if _normalise_text(term)
                }
                current_label, current_terms = resolved.get(
                    category,
                    (raw_allergy, set()),
                )
                current_terms.update(terms)
                resolved[category] = (current_label, current_terms)
        else:
            key = f"custom:{allergy}"
            resolved[key] = (raw_allergy, {allergy})

    return [
        (key, label, sorted(terms, key=len, reverse=True))
        for key, (label, terms) in resolved.items()
    ]


def _allergy_violations(
    patient: PatientProfile,
    meal: Meal,
    aliases_file: str,
) -> list[Violation]:
    if not patient.allergies:
        return []

    categories = _load_allergy_aliases(aliases_file)
    groups = _resolve_allergen_groups(patient.allergies, categories)
    violations: list[Violation] = []
    seen: set[tuple[str, str]] = set()

    for component in meal.components:
        component_text = _normalise_component_text(component.name)
        for group_key, display_label, terms in groups:
            matched_term = next(
                (term for term in terms if _contains_phrase(component_text, term)),
                None,
            )
            if matched_term is None:
                continue

            dedupe_key = (component.name.casefold(), group_key)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            violations.append(Violation(
                gate="specific_condition",
                rule="allergy",
                message=(
                    f"Component '{component.name}' matches reported allergy "
                    f"'{display_label}' via term '{matched_term}'"
                ),
            ))

    return violations


@dataclass
class SodiumRecommendation:
    condition: str          # "hypertension_cvd" | "ckd"
    ideal_mg_day: float | None
    upper_mg_day: float


@dataclass
class SodiumAdvisory:
    meal_sodium_mg: float
    recommendations: list[SodiumRecommendation] = field(default_factory=list)


@dataclass
class ConditionGateOutput:
    violations: list[Violation] = field(default_factory=list)
    sodium_advisory: SodiumAdvisory | None = None


def _build_sodium_advisory(
    patient: PatientProfile,
    meal: Meal,
    cfg: SodiumAdvisoryConfig,
) -> SodiumAdvisory | None:
    conditions = set(patient.conditions)
    recommendations: list[SodiumRecommendation] = []

    if "hypertension" in conditions or "cardiovascular_disease" in conditions:
        band = cfg.hypertension_cvd
        recommendations.append(SodiumRecommendation(
            condition="hypertension_cvd",
            ideal_mg_day=band.ideal_mg_day,
            upper_mg_day=band.upper_mg_day,
        ))

    if "chronic_kidney_disease" in conditions:
        band = cfg.ckd
        recommendations.append(SodiumRecommendation(
            condition="ckd",
            ideal_mg_day=band.ideal_mg_day,
            upper_mg_day=band.upper_mg_day,
        ))

    if not recommendations:
        return None
    return SodiumAdvisory(
        meal_sodium_mg=meal.nutrition.total_sodium,
        recommendations=recommendations,
    )


def evaluate(
    patient: PatientProfile,
    meal: Meal,
    meal_pct: float,
    cfg: SpecificConditionConfig,
    sodium_cfg: SodiumAdvisoryConfig,
) -> ConditionGateOutput:
    violations: list[Violation] = []
    conditions = set(patient.conditions)

    # Allergy is checked for every patient who reports one, independently of
    # other conditions. It is a hard reject and may coexist with other reasons.
    violations.extend(
        _allergy_violations(patient, meal, cfg.allergy.aliases_file)
    )

    if "pregnancy" in conditions:
        terms = _load_pregnancy_terms(cfg.pregnancy.terms_file)
        for component in meal.components:
            hit = _match_term(component.name.lower(), terms.get("reject", {}))
            if hit is not None:
                violations.append(Violation(
                    gate="specific_condition",
                    rule="pregnancy_food",
                    message=(
                        f"'{component.name}' matches pregnancy-unsafe "
                        f"category '{hit}'"
                    ),
                ))

    if "chronic_kidney_disease" in conditions:
        meal_target = patient.weight * cfg.ckd.protein_g_per_kg * meal_pct
        protein = meal.nutrition.total_protein
        if protein > meal_target:
            violations.append(Violation(
                gate="specific_condition",
                rule="ckd_protein",
                nutrient="protein",
                limit=meal_target,
                actual=protein,
                message=f"Protein {protein}g exceeds CKD target {meal_target}g",
            ))

    sodium_advisory = _build_sodium_advisory(patient, meal, sodium_cfg)
    return ConditionGateOutput(
        violations=violations,
        sodium_advisory=sodium_advisory,
    )
