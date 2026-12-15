"""Formats the final meal recommendation into a structured response dict."""

import logging
from src.generation.meal_schema import Meal
from src.validation.scoring import MealScore
from src.validation.limit_sheet import NutrientLimits

logger = logging.getLogger(__name__)


def format_response(meal: Meal, score: MealScore, limits: NutrientLimits) -> dict:
    """Build and return the structured recommendation response.

    Includes: meal components with quantities, full nutrition values,
    clinical explanation (glucose impact + condition suitability), and score summary.
    """
    raise NotImplementedError
