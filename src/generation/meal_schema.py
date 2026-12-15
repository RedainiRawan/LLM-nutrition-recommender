"""Pydantic data models for a Meal and its constituent parts."""

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class MealComponent(BaseModel):
    """A single food item within a meal."""

    name: str
    quantity: str                           # e.g. "150g"
    grams: float = Field(..., gt=0)         # numeric weight as served
    calories: float = Field(..., ge=0)
    carbs: float = Field(..., ge=0)         # g
    protein: float = Field(..., ge=0)       # g
    fat: float = Field(..., ge=0)           # g
    fiber: float = Field(..., ge=0)         # g
    sodium: float = Field(..., ge=0)        # mg
    gi_value: float = Field(..., ge=0, le=110)   # numeric glycaemic index
    gi_category: Literal["low", "medium", "high"]

    @model_validator(mode="before")
    @classmethod
    def _derive_gi_category(cls, data: Any) -> Any:
        """gi_category is derived from gi_value, not requested from the LLM.

        Single source of truth — overwrites any gi_category the LLM supplies
        anyway, to prevent contradictions like gi_value: 72, gi_category: "low".
        """
        if isinstance(data, dict) and data.get("gi_value") is not None:
            gi_value = data["gi_value"]
            if gi_value <= 55:
                data["gi_category"] = "low"
            elif gi_value <= 69:
                data["gi_category"] = "medium"
            else:
                data["gi_category"] = "high"
        return data


class NutritionProfile(BaseModel):
    """Aggregated nutritional totals for a complete meal."""

    total_calories: float = Field(..., ge=0)
    total_carbs: float = Field(..., ge=0)
    total_protein: float = Field(..., ge=0)
    total_fat: float = Field(..., ge=0)
    total_fiber: float = Field(..., ge=0)
    total_sodium: float = Field(..., ge=0)
    total_saturated_fat: float = Field(..., ge=0)
    total_added_sugar: float = Field(..., ge=0)


class Meal(BaseModel):
    """A candidate meal produced by the LLM."""

    meal_id: Literal["A", "B", "C"]
    meal_name: str
    meal_description: str
    meal_type: Literal["breakfast", "lunch", "dinner", "snack"]
    components: list[MealComponent]
    nutrition: NutritionProfile
    explanation: str
