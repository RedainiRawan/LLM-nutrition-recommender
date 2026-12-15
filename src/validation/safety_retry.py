"""Regenerate meals only when all three generated candidates are rejected.

This module is intentionally separate from the deterministic gate. The gate
continues to emit only PASS/REJECT (plus the hypoglycemia short-circuit), while
this orchestration layer decides whether another LLM generation call is needed.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

from src.generation.meal_generator import MealGenerationResult
from src.generation.meal_schema import Meal
from src.input.energy import estimate_daily_calories
from src.input.patient_profile import PatientProfile
from src.validation.gate_runner import run_safety_and_limits
from src.validation.safety_config import SafetyLimitConfig
from src.validation.verdicts import GlucoseContext, SafetyLimitResult


@dataclass
class SafetyGenerationAttempt:
    attempt_number: int
    prompt: str
    generation: MealGenerationResult
    safety_result: SafetyLimitResult


@dataclass
class SafeGenerationResult:
    status: str  # safe_candidates | no_safe_candidate | hypo_correction
    selected_meals: list[Meal]
    safety_result: SafetyLimitResult
    attempts: list[SafetyGenerationAttempt] = field(default_factory=list)
    message: str | None = None

    @property
    def final_attempt(self) -> SafetyGenerationAttempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def total_latency_ms(self) -> float:
        return sum(attempt.generation.latency_ms for attempt in self.attempts)

    @property
    def total_tokens(self) -> dict[str, int]:
        totals = {"prompt": 0, "completion": 0, "total": 0}
        for attempt in self.attempts:
            for key in totals:
                totals[key] += int(attempt.generation.tokens.get(key, 0))
        return totals


def _append_initial_constraints(
    prompt: str,
    patient: PatientProfile,
    config: SafetyLimitConfig,
) -> str:
    constraints: list[str] = []

    if patient.requested_meal_type == "snack":
        pregnant = "pregnancy" in patient.conditions
        band = config.glucose_aware.snack_carb_ceiling
        ceiling = band.pregnant if pregnant else band.non_pregnant
        constraints.append(
            f"- Each snack must contain no more than {ceiling:g} g total carbohydrate."
        )

    if not constraints:
        return prompt

    return (
        prompt
        + "\n\n## Deterministic Safety Constraints\n"
        + "\n".join(constraints)
        + "\nThese constraints are mandatory for every candidate."
    )


def _build_rejection_feedback(
    patient: PatientProfile,
    safety_result: SafetyLimitResult,
) -> str:
    upper_limits: dict[str, float] = {}
    flag_rules: set[str] = set()

    for candidate in safety_result.verdicts:
        for violation in candidate.violations:
            if violation.rule in {
                "carb_ceiling",
                "snack_carb_ceiling",
                "ckd_protein",
                "satfat",
            } and violation.limit is not None:
                current = upper_limits.get(violation.rule)
                upper_limits[violation.rule] = (
                    violation.limit
                    if current is None
                    else min(current, violation.limit)
                )
            else:
                flag_rules.add(violation.rule)

    instructions: list[str] = []

    carb_limit = upper_limits.get("snack_carb_ceiling")
    if carb_limit is not None:
        instructions.append(
            f"- Keep total snack carbohydrates at or below {carb_limit:g} g."
        )
    else:
        carb_limit = upper_limits.get("carb_ceiling")
        if carb_limit is not None:
            instructions.append(
                f"- Keep total meal carbohydrates at or below {carb_limit:g} g."
            )

    protein_limit = upper_limits.get("ckd_protein")
    if protein_limit is not None:
        instructions.append(
            f"- Keep total protein at or below {protein_limit:.2f} g for CKD."
        )

    satfat_limit = upper_limits.get("satfat")
    if satfat_limit is not None:
        instructions.append(
            f"- Keep saturated fat at or below {satfat_limit:.2f} g."
        )

    if "allergy" in flag_rules and patient.allergies:
        instructions.append(
            "- Completely exclude the reported allergens and their derivatives: "
            + ", ".join(patient.allergies)
            + ". Do not mention excluded allergens in component names using phrases "
              "such as 'no egg', 'without milk', or 'allergen-free'; simply list the "
              "ingredients that are actually included."
        )

    if "pregnancy_food" in flag_rules:
        instructions.append(
            "- Exclude every pregnancy-unsafe ingredient identified in the previous batch."
        )

    if not instructions:
        instructions.append(
            "- Correct every deterministic safety violation reported for the previous batch."
        )

    return (
        "\n\n## Mandatory Regeneration After Safety Rejection\n"
        "All three previous candidates were rejected by the deterministic safety layer.\n"
        "Generate three completely new candidates. Every candidate must satisfy all of the following:\n"
        + "\n".join(instructions)
        + "\nReturn exactly three meals in the original JSON schema and no additional prose."
    )


def generate_meals_with_safety(
    *,
    patient: PatientProfile,
    glucose: GlucoseContext,
    base_prompt: str,
    generator: Callable[[str], MealGenerationResult],
    config: SafetyLimitConfig,
    max_regenerations: int = 2,
) -> SafeGenerationResult:
    """Generate, filter, and regenerate only when no candidate survives.

    `max_regenerations=2` means one initial generation plus at most two new
    batches. The runtime copy always disables log-only mode so rejected meals
    cannot be returned as survivors.
    """
    if max_regenerations < 0:
        raise ValueError("max_regenerations must be >= 0")

    runtime_config = config.model_copy(deep=True)
    runtime_config.policy.log_only_mode = False
    daily_calories = estimate_daily_calories(patient, runtime_config.energy)

    # Do not call the LLM for a hypoglycemia short-circuit.
    initial_gate = run_safety_and_limits(
        patient,
        [],
        glucose,
        daily_calories,
        runtime_config,
    )
    if initial_gate.hypo:
        return SafeGenerationResult(
            status="hypo_correction",
            selected_meals=[],
            safety_result=initial_gate,
            message=initial_gate.instruction,
        )

    attempts: list[SafetyGenerationAttempt] = []
    root_prompt = _append_initial_constraints(base_prompt, patient, runtime_config)
    prompt = root_prompt

    for attempt_index in range(max_regenerations + 1):
        generation = generator(prompt)
        safety_result = run_safety_and_limits(
            patient,
            generation.meals,
            glucose,
            daily_calories,
            runtime_config,
        )
        attempts.append(SafetyGenerationAttempt(
            attempt_number=attempt_index + 1,
            prompt=prompt,
            generation=generation,
            safety_result=safety_result,
        ))

        if safety_result.survivors:
            return SafeGenerationResult(
                status="safe_candidates",
                selected_meals=safety_result.survivors,
                safety_result=safety_result,
                attempts=attempts,
            )

        if attempt_index < max_regenerations:
            prompt = root_prompt + _build_rejection_feedback(
                patient,
                safety_result,
            )

    return SafeGenerationResult(
        status="no_safe_candidate",
        selected_meals=[],
        safety_result=attempts[-1].safety_result,
        attempts=attempts,
        message=(
            "No meal candidate satisfied all active safety requirements "
            "after the permitted generation attempts."
        ),
    )


def _candidate_verdicts_to_dict(safety_result: SafetyLimitResult) -> list[dict]:
    """Serialize every candidate verdict from one safety evaluation."""
    verdicts: list[dict] = []

    for candidate in safety_result.verdicts:
        advisory = candidate.sodium_advisory
        verdicts.append({
            "meal_id": candidate.meal_id,
            "verdict": candidate.verdict.value,
            "violations": [
                {
                    "gate": violation.gate,
                    "rule": violation.rule,
                    "nutrient": violation.nutrient,
                    "limit": violation.limit,
                    "actual": violation.actual,
                    "message": violation.message,
                }
                for violation in candidate.violations
            ],
            "sodium_advisory": (
                {
                    "meal_sodium_mg": advisory.meal_sodium_mg,
                    "recommendations": [
                        {
                            "condition": recommendation.condition,
                            "ideal_mg_day": recommendation.ideal_mg_day,
                            "upper_mg_day": recommendation.upper_mg_day,
                        }
                        for recommendation in advisory.recommendations
                    ],
                }
                if advisory is not None
                else None
            ),
            "fiber_advisory": candidate.fiber_advisory,
            "pregnancy_carb_advisory": candidate.pregnancy_carb_advisory,
        })

    return verdicts


def _attempt_to_dict(attempt: SafetyGenerationAttempt) -> dict:
    """Serialize a complete generation attempt without discarding old batches."""
    generation = attempt.generation
    safety_result = attempt.safety_result

    return {
        "attempt_number": attempt.attempt_number,
        "attempt_type": (
            "original"
            if attempt.attempt_number == 1
            else "safety_regeneration"
        ),
        **generation.as_dict(attempt.prompt),
        "verdicts": _candidate_verdicts_to_dict(safety_result),
        "survivor_ids": [meal.meal_id for meal in safety_result.survivors],
        "hypo": safety_result.hypo,
        "instruction": safety_result.instruction,
    }


def safety_result_to_dict(result: SafeGenerationResult) -> dict:
    """Convert the full safe-generation history to a serialisable payload.

    The payload retains the original three candidates and every regenerated
    batch, including complete meal data, verdicts, prompts, raw model output,
    token usage, and latency. Nothing from an earlier rejected batch is lost.
    """
    return {
        "status": result.status,
        "generation_attempts": len(result.attempts),
        "message": result.message,
        "hypo": result.safety_result.hypo,
        "instruction": result.safety_result.instruction,
        "selected_meal_ids": [meal.meal_id for meal in result.selected_meals],
        "final_verdicts": _candidate_verdicts_to_dict(result.safety_result),
        "attempt_history": [
            _attempt_to_dict(attempt)
            for attempt in result.attempts
        ],
    }
