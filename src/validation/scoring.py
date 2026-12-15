"""Layer 3: Weighted clinical scoring and ranking of candidate meals."""

import logging
from pydantic import BaseModel, Field
from src.generation.meal_schema import Meal
from src.validation.simulator import SimulationResult
from src.validation.limit_sheet import NutrientLimits

logger = logging.getLogger(__name__)


class MealScore(BaseModel):
    """Weighted clinical score for a single candidate meal."""

    meal_id: str
    glucose_impact_score: float
    carb_amount_score: float
    carb_quality_score: float
    fiber_score: float
    protein_quality_score: float
    fat_quality_score: float
    safety_score: float
    total_score: float
    passed_limits: bool


def score_meals(
    meals: list[Meal],
    sim_results: list[SimulationResult],
    limits: NutrientLimits,
) -> list[MealScore]:
    """Compute a weighted MealScore for each meal using simulation results and limits."""
    raise NotImplementedError


def select_best_meal(scored_meals: list[MealScore]) -> MealScore:
    """Return the highest-scoring meal; ties broken by glucose_impact_score."""
    raise NotImplementedError
