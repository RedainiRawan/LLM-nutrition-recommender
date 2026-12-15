"""Calls the LLM API and parses the response into 3 candidate Meal objects."""

import json
import logging
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from src.generation.meal_schema import Meal
from src.config import ROOT, SETTINGS_PATH, load_yaml

load_dotenv(ROOT / ".env")
logger = logging.getLogger(__name__)

_SETTINGS_PATH = SETTINGS_PATH


def _load_llm_config() -> dict:
    return load_yaml(_SETTINGS_PATH)["llm"]


@dataclass
class ProviderConfig:
    """Resolved provider settings for one generate_meals() call."""

    name: str
    model: str
    api_key: str | None
    base_url: str | None
    max_tokens_param: str
    json_mode: bool


def resolve_provider(provider: str | None = None, cfg: dict | None = None) -> ProviderConfig:
    """Resolve a provider name (or the configured default) to its settings.

    Does not require the API key to be set — a missing key surfaces as a
    normal authentication error from the API call itself, same as before this
    module supported multiple providers.
    """
    cfg = cfg or _load_llm_config()
    name = provider or cfg["active_provider"]
    providers = cfg["providers"]
    if name not in providers:
        raise ValueError(f"Unknown LLM provider {name!r}. Configured: {sorted(providers)}")
    provider_cfg = providers[name]
    return ProviderConfig(
        name=name,
        model=provider_cfg["model"],
        api_key=os.environ.get(provider_cfg["api_key_env"]),
        base_url=provider_cfg.get("base_url"),
        max_tokens_param=provider_cfg.get("max_tokens_param", "max_completion_tokens"),
        json_mode=provider_cfg.get("json_mode", True),
    )


@dataclass
class MealGenerationResult:
    """LLM call output bundled with metadata for logging."""

    meals: list[Meal]
    raw_output: str
    tokens: dict
    latency_ms: float
    model: str
    provider: str = ""
    responses: list[dict] = field(default_factory=list)

    def as_dict(self, prompt: str) -> dict:
        """Self-contained generation record, including format correction calls."""
        return {
            "prompt": prompt,
            "raw_llm_output": self.raw_output,
            "candidates": [meal.model_dump() for meal in self.meals],
            "tokens": dict(self.tokens),
            "latency_ms": round(self.latency_ms, 1),
            "model": self.model,
            "provider": self.provider,
            "responses": self.responses,
        }


def _parse_meals(raw: str) -> list[Meal]:
    """Parse and normalize one batch using the existing nutritional checks."""
    data = json.loads(raw)

    if "meals" not in data or len(data["meals"]) != 3:
        raise ValueError(
            f"Expected 3 meals, got {len(data.get('meals', []))}"
        )

    meals = [Meal(**m) for m in data["meals"]]

    for meal in meals:
        for component in meal.components:
            if component.fiber > component.carbs:
                logger.warning(
                    "Meal %s component %r: fiber (%.1fg) exceeds carbs (%.1fg); "
                    "clamping fiber to carbs.",
                    meal.meal_id, component.name, component.fiber, component.carbs,
                )
                component.fiber = component.carbs

            macro_mass = (
                component.carbs + component.protein
                + component.fat + component.fiber
            )
            # +0.5g flat allowance on top of the 5% margin: at garnish scale
            # (~1g of cinnamon, etc.) ordinary rounding in the LLM's
            # quantity-to-grams estimate is a huge relative error despite
            # being nutritionally meaningless. Without this, tiny components
            # routinely exhaust all retries and kill the whole recommendation.
            if macro_mass > component.grams * 1.05 + 0.5:
                raise ValueError(
                    f"Meal {meal.meal_id} component {component.name!r}: "
                    f"macronutrient mass ({macro_mass:.1f}g) exceeds its "
                    f"{component.grams:.1f}g serving size by more than 5% "
                    "— physically implausible."
                )

    return meals


def generate_meals(prompt: str, provider: str | None = None) -> MealGenerationResult:
    """Send prompt to the LLM and parse the JSON response into 3 Meals.

    `provider` selects an entry under settings.yaml::llm.providers (e.g.
    "openai", "openrouter"); omitted, it uses llm.active_provider. All
    production call sites omit it and keep using the default provider —
    this parameter exists so evaluation/comparison scripts can request a
    specific model without changing the pipeline's own code.

    Retries up to settings.yaml::llm.retry_attempts times on malformed output.
    On retry, appends a corrective message with the previous error so the model
    can self-correct without restarting the conversation.
    """
    cfg = _load_llm_config()
    resolved = resolve_provider(provider, cfg)
    client = OpenAI(api_key=resolved.api_key, base_url=resolved.base_url)

    messages: list[dict] = [{"role": "user", "content": prompt}]
    last_error = ""
    raw = ""
    tokens = {"prompt": 0, "completion": 0, "total": 0}
    responses: list[dict] = []
    t0 = time.monotonic()

    for attempt in range(cfg["retry_attempts"]):
        if attempt > 0:
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous response was invalid: {last_error}. "
                    "Return ONLY valid JSON matching the schema."
                ),
            })

        try:
            request_kwargs: dict = {
                "model": resolved.model,
                resolved.max_tokens_param: cfg["max_tokens"],
                "messages": messages,
            }
            if resolved.json_mode:
                request_kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**request_kwargs)
            raw = response.choices[0].message.content
            usage = response.usage
            response_tokens = {
                "prompt": usage.prompt_tokens,
                "completion": usage.completion_tokens,
                "total": usage.total_tokens,
            }
            for key, value in response_tokens.items():
                tokens[key] += value
            responses.append({
                "attempt_number": attempt + 1,
                "raw_llm_output": raw,
                "tokens": response_tokens,
                "error": None,
            })
            meals = _parse_meals(raw)

            latency_ms = (time.monotonic() - t0) * 1000

            return MealGenerationResult(
                meals=meals,
                raw_output=raw,
                tokens=tokens,
                latency_ms=latency_ms,
                model=resolved.model,
                provider=resolved.name,
                responses=responses,
            )

        except Exception as exc:
            last_error = str(exc)
            if responses and responses[-1]["attempt_number"] == attempt + 1:
                responses[-1]["error"] = last_error
            logger.warning(
                "Attempt %d/%d failed: %s", attempt + 1, cfg["retry_attempts"], exc
            )

    error = RuntimeError(
        f"Failed to generate valid meals after {cfg['retry_attempts']} attempts. "
        f"Last error: {last_error}"
    )
    error.generation_record = {
        "prompt": prompt, "model": resolved.model, "provider": resolved.name,
        "tokens": tokens, "responses": responses,
        "latency_ms": (time.monotonic() - t0) * 1000,
    }
    raise error
