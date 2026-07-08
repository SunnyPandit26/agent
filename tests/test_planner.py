"""Tests for the starter planner."""

from __future__ import annotations

import pytest

from aion.planner.planner import RuleBasedPlanner


def test_planner_rejects_empty_goal() -> None:
    """Empty goals should be rejected early."""

    planner = RuleBasedPlanner()

    with pytest.raises(ValueError, match="Goal cannot be empty"):
        planner.create_plan("   ")


def test_planner_creates_a_deterministic_plan() -> None:
    """The baseline planner should return a stable first step."""

    planner = RuleBasedPlanner()
    plan = planner.create_plan("open the browser")

    assert plan.goal == "open the browser"
    assert plan.steps[0].description == "Clarify goal: open the browser"
