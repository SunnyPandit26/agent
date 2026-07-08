"""Task planning primitives for AION."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PlanStep:
    """Represents one ordered action in a plan."""

    description: str


@dataclass(frozen=True, slots=True)
class Plan:
    """Represents a simple execution plan."""

    goal: str
    steps: tuple[PlanStep, ...] = field(default_factory=tuple)


class RuleBasedPlanner:
    """Minimal planner used until richer reasoning is introduced."""

    def create_plan(self, goal: str) -> Plan:
        """Create a deterministic starter plan from a natural-language goal."""

        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise ValueError("Goal cannot be empty.")
        return Plan(goal=cleaned_goal, steps=(PlanStep(description=f"Clarify goal: {cleaned_goal}"),))
