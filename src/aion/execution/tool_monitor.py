"""Telemetry monitor and metrics aggregator for tool execution."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from .tool_models import ToolExecutionResult, ToolExecutionStatus


class ToolExecutionMonitor:
    """Collects runtime telemetry, execution times, failure rates, and system load."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.execution.tool_monitor")
        # Global counters
        self.total_executions = 0
        self.status_counts: dict[ToolExecutionStatus, int] = defaultdict(int)
        self.total_retries = 0

        # Latency statistics
        self.total_execution_time_ms = 0.0

        # Per-tool statistics: tool_name -> dict
        # Fields: execution_count, success_count, failure_count, total_time_ms, retries
        self.tool_metrics: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "execution_count": 0,
                "success_count": 0,
                "failure_count": 0,
                "total_time_ms": 0.0,
                "retries": 0,
            }
        )

        self._psutil_available = False
        try:
            import psutil  # noqa: F401
            self._psutil_available = True
        except ImportError:
            pass

    def record_execution(
        self,
        tool_name: str,
        result: ToolExecutionResult,
        elapsed_ms: float,
        retries: int = 0,
    ) -> None:
        """Update monitor metrics with the results of a finished tool run."""
        self.total_executions += 1
        self.status_counts[result.status] += 1
        self.total_retries += retries
        self.total_execution_time_ms += elapsed_ms

        metrics = self.tool_metrics[tool_name]
        metrics["execution_count"] += 1
        metrics["total_time_ms"] += elapsed_ms
        metrics["retries"] += retries

        if result.succeeded:
            metrics["success_count"] += 1
        else:
            metrics["failure_count"] += 1

    @property
    def average_runtime_ms(self) -> float:
        """Calculate average execution duration across all tasks."""
        if self.total_executions == 0:
            return 0.0
        return self.total_execution_time_ms / self.total_executions

    def get_tool_average_runtime_ms(self, tool_name: str) -> float:
        """Calculate average execution duration for a specific tool."""
        metrics = self.tool_metrics.get(tool_name)
        if not metrics or metrics["execution_count"] == 0:
            return 0.0
        return metrics["total_time_ms"] / metrics["execution_count"]

    def get_system_metrics(self) -> dict[str, float]:
        """Collect current CPU and Memory usage percentages if psutil is available."""
        cpu = 0.0
        ram = 0.0
        if self._psutil_available:
            try:
                import psutil  # noqa: F401
                cpu = psutil.cpu_percent(interval=None)
                ram = psutil.virtual_memory().percent
            except Exception:
                pass
        return {"cpu_percent": cpu, "ram_percent": ram}

    def get_summary(self) -> dict[str, Any]:
        """Compile a summary dictionary of all current stats."""
        sys_metrics = self.get_system_metrics()
        return {
            "total_executions": self.total_executions,
            "average_runtime_ms": self.average_runtime_ms,
            "total_retries": self.total_retries,
            "status_breakdown": {status.value: count for status, count in self.status_counts.items()},
            "system_load": sys_metrics,
            "tools": {
                name: {
                    "count": m["execution_count"],
                    "success_rate": (
                        m["success_count"] / m["execution_count"]
                        if m["execution_count"] > 0
                        else 0.0
                    ),
                    "avg_time_ms": (
                        m["total_time_ms"] / m["execution_count"]
                        if m["execution_count"] > 0
                        else 0.0
                    ),
                }
                for name, m in self.tool_metrics.items()
            },
        }
