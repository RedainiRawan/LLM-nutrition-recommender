"""Deferred tests for the future scoring/ranking layer.

The current branch implements deterministic safety filtering and conditional
regeneration, but the scoring/ranking layer is not yet part of the active
pipeline. These tests stay visible and are skipped until that module's public
API is implemented.
"""

import pytest


pytestmark = pytest.mark.skip(
    reason="Scoring/ranking is a future validation layer and has no stable public API yet."
)


def test_higher_glucose_impact_wins():
    pass


def test_tie_broken_by_glucose_impact_score():
    pass


def test_weights_sum_to_one():
    pass
