"""Shared generation workflow and compatible iteration-specific entry points."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from src import logging_utils
from src.generation import prompt_builder
from src.generation.meal_generator import MealGenerationResult, generate_meals
from src.glucose import glucose_predictor
from src.input import input_validator
from src.input.patient_profile import PatientProfile
from src.validation.safety_config import load_safety_config
from src.validation.safety_retry import (
    SafeGenerationResult,
    generate_meals_with_safety,
    safety_result_to_dict,
)
from src.validation.verdicts import GlucoseContext


def _glucose_context(patient: PatientProfile, prediction) -> GlucoseContext:
    return GlucoseContext(
        current=patient.current_glucose,
        predicted_30=prediction.glucose_30min,
        predicted_60=prediction.glucose_60min,
        predicted_90=prediction.glucose_90min,
        trend=prediction.trend,
    )


def glucose_payload(patient: PatientProfile, prediction) -> dict:
    return vars(_glucose_context(patient, prediction)).copy()


@dataclass
class GenerationOutcome:
    """Common result of raw generation or safety filtering/regeneration."""

    prompt: str
    generation: MealGenerationResult | None
    safety: SafeGenerationResult | None = None

    @property
    def tokens(self) -> dict:
        return self.safety.total_tokens if self.safety is not None else self.generation.tokens

    @property
    def latency_ms(self) -> float:
        return self.safety.total_latency_ms if self.safety is not None else self.generation.latency_ms

    def response(self, patient: PatientProfile, prediction, iteration: str) -> dict:
        final = self.generation.meals if self.generation else []
        selected = self.safety.selected_meals if self.safety else final
        payload = {
            "iteration": iteration,
            "patient_id": patient.patient_id,
            "requested_meal_type": patient.requested_meal_type,
            "candidates": [meal.model_dump() for meal in selected],
            "glucose_context": glucose_payload(patient, prediction),
            "generation": self.generation.as_dict(self.prompt) if self.generation else None,
            "metadata": {
                "model": self.generation.model if self.generation else None,
                "latency_ms": round(self.latency_ms, 1),
                "tokens_total": self.tokens.get("total", 0),
                "tokens": dict(self.tokens),
                "generation_attempts": len(self.safety.attempts) if self.safety else 1,
            },
        }
        if self.safety is not None:
            payload.update(
                status=self.safety.status,
                all_candidates_final_attempt=[meal.model_dump() for meal in final],
                safety=safety_result_to_dict(self.safety),
            )
        return payload


def run_generation(
    patient: PatientProfile,
    prediction,
    prompt: str,
    generator: Callable[[str], MealGenerationResult],
    *,
    safety_config=None,
    max_regenerations: int = 2,
) -> GenerationOutcome:
    """Run the same generation policy for baseline and retrieval arms."""
    if safety_config is None:
        return GenerationOutcome(prompt, generator(prompt))
    safe = generate_meals_with_safety(
        patient=patient,
        glucose=_glucose_context(patient, prediction),
        base_prompt=prompt,
        generator=generator,
        config=safety_config,
        max_regenerations=max_regenerations,
    )
    final = safe.final_attempt
    return GenerationOutcome(
        final.prompt if final else prompt,
        final.generation if final else None,
        safe,
    )


def recommend_meal_iter1(
    patient: PatientProfile,
    *,
    apply_safety: bool = False,
    max_regenerations: int = 2,
    provider: str | None = None,
) -> dict:
    """Generate without retrieval; optionally filter and regenerate rejected meals."""
    validated = input_validator.validate(patient)
    prediction = glucose_predictor.predict(validated)
    prompt = prompt_builder.build_prompt(validated, prediction, guidelines=[])
    outcome = run_generation(
        validated, prediction, prompt, partial(generate_meals, provider=provider),
        safety_config=load_safety_config() if apply_safety else None,
        max_regenerations=max_regenerations,
    )
    if outcome.generation is not None:
        result = outcome.generation
        logging_utils.log_run(
            patient=validated, glucose_pred=prediction, prompt=outcome.prompt,
            raw_llm_output=result.raw_output, parsed_meals=result.meals,
            latency_ms=outcome.latency_ms, tokens=outcome.tokens, model=result.model,
        )
    return outcome.response(
        validated, prediction,
        "1_llm_only_with_safety" if apply_safety else "1_llm_only",
    )


def recommend_meal_iter1_safe(
    patient: PatientProfile,
    *,
    max_regenerations: int = 2,
    provider: str | None = None,
) -> dict:
    return recommend_meal_iter1(
        patient, apply_safety=True,
        max_regenerations=max_regenerations, provider=provider,
    )


def recommend_meal_iter2(*args, **kwargs) -> dict:
    """Compatibility entry point; load retrieval dependencies on demand."""
    from src.rag.recommend import recommend_meal_iter2 as recommend

    return recommend(*args, **kwargs)


def recommend_meal(patient: PatientProfile) -> dict:
    """Reserved for the unfinished weighted-scoring pipeline."""
    raise NotImplementedError(
        "Full pipeline is Iteration 5+. Use the iteration-specific functions for now."
    )
