"""AgentManager managing routing, capability selection, lifecycle orchestrations, and telemetry updates."""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any
from uuid import UUID, uuid4

from ..core.event_bus import Event, EventBus
from .base import AgentContext, AgentSession, BaseAgent
from .registry import AgentRegistry


class AgentManager:
    """Manages routing capability request to matched agents, lifecycle executions, and telemetries."""

    def __init__(
        self,
        registry: AgentRegistry,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self.event_bus = event_bus
        self.logger = logger or logging.getLogger("aion.agent.manager")
        self._active_sessions: dict[UUID, AgentSession] = {}

    def select_agent(
        self,
        capability: str,
        platform: str | None = None,
        permissions: frozenset[str] = frozenset(),
    ) -> BaseAgent | None:
        """Dynamically match the best registered agent for the capability.

        Selection hierarchy:
        1. Capability match
        2. Platform compatibility (supported_platforms)
        3. Dependency compliance (all listed dependencies are registered)
        4. Permissions availability (agent permissions must match request requirements)
        5. Sorting by highest priority value
        """
        target_platform = platform or sys.platform
        candidates = self.registry.find_by_capability(capability)

        valid_candidates = []
        for agent in candidates:
            desc = agent.descriptor

            # Check Platform
            if target_platform not in desc.supported_platforms:
                continue

            # Check Permissions
            if not desc.permissions.issubset(permissions) and len(desc.permissions) > 0:
                continue

            # Check Dependencies
            missing_dep = False
            for dep in desc.dependencies:
                if not self.registry.get(dep):
                    missing_dep = True
                    break
            if missing_dep:
                continue

            valid_candidates.append(agent)

        if not valid_candidates:
            return None

        # Sort by priority value descending (highest priority number preferred)
        valid_candidates.sort(key=lambda a: a.descriptor.priority, reverse=True)
        return valid_candidates[0]

    async def execute_agent(
        self,
        agent_id: str,
        context: AgentContext,
        parent_session_id: UUID | None = None,
        max_retries: int = 2,
    ) -> Any:
        """Initialize, prepare, and run the selected agent with session tracking."""
        agent = self.registry.get(agent_id)
        if not agent:
            raise ValueError(f"Agent with ID '{agent_id}' is not registered.")

        # Instantiate a new tracking session
        session = AgentSession(
            session_id=uuid4(),
            parent_session_id=parent_session_id,
            agent_id=agent_id,
        )
        self._active_sessions[session.session_id] = session

        # Link parent/child sessions
        if parent_session_id and parent_session_id in self._active_sessions:
            parent = self._active_sessions[parent_session_id]
            parent.child_session_ids.append(session.session_id)

        # Inject session into agent
        agent._session = session

        attempts = 0
        last_error = None

        while attempts <= max_retries:
            try:
                if attempts > 0:
                    session.retries += 1
                    session.history.append({
                        "timestamp": session.updated_at.isoformat(),
                        "event": "retry",
                        "attempt": attempts,
                    })
                    if self.event_bus:
                        await self.event_bus.publish(
                            Event(
                                name="AgentRetryTriggered",
                                payload={
                                    "agent_id": agent_id,
                                    "session_id": str(session.session_id),
                                    "attempt": attempts,
                                },
                                source="agent_manager",
                            )
                        )

                # Initialize (state transition validation handles state check)
                if agent.state == "uninitialized":
                    await agent.initialize(context)

                # Prepare
                await agent.prepare()

                # Execute core work
                res = await agent.execute(context)

                # Cleanup
                await agent.cleanup()

                return res

            except Exception as e:
                attempts += 1
                last_error = e
                self.logger.warning(
                    "Execution attempt %d failed for agent '%s': %s",
                    attempts,
                    agent_id,
                    e,
                )
                # Cleanup state before retry if initialized
                try:
                    await agent.cleanup()
                except Exception:
                    pass

        # If all retries exhausted, raise failure
        self.logger.error("Agent '%s' failed execution after %d retries.", agent_id, max_retries)
        raise RuntimeError(f"Agent '{agent_id}' execution failed.") from last_error

    def get_session(self, session_id: UUID) -> AgentSession | None:
        """Retrieve execution tracking session details."""
        return self._active_sessions.get(session_id)

    def get_all_sessions(self) -> list[AgentSession]:
        """List all active and past agent sessions in current runtime."""
        return list(self._active_sessions.values())

    async def poll_agent_health(self) -> dict[str, tuple[bool, str]]:
        """Query all registered agents and compile a health status mapping."""
        report = {}
        for agent in self.registry.list_agents():
            ok, msg = await agent.health_check()
            report[agent.descriptor.id] = (ok, msg)

            if self.event_bus:
                await self.event_bus.publish(
                    Event(
                        name="AgentHeartbeat",
                        payload={"agent_id": agent.descriptor.id, "healthy": ok, "message": msg},
                        source="agent_manager",
                    )
                )

        return report
