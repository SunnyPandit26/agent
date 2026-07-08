"""AION AI Runtime diagnostics script.

Run from project root::

    python diagnostics.py

Prints a live snapshot of the runtime state.
"""

from __future__ import annotations

import asyncio
import sys

sys.path.insert(0, "src")


async def main() -> None:
    from aion.ai_runtime.manager import build_runtime
    from aion.ai_runtime.models import CapabilityRequest, ModelCapability
    from aion.ai_runtime.settings import AIRuntimeSettings, ModelDescriptorSettings
    from aion.ai_runtime.providers import MockAIProvider

    print("AION AI Runtime — Diagnostics\n")

    # Build a demo runtime with a mock model
    settings = AIRuntimeSettings(
        models=(
            ModelDescriptorSettings(
                name="demo-chat-model",
                provider="mock",
                capabilities=("chat", "reasoning"),
                required_ram_mb=2048,
                keep_alive_seconds=60.0,
            ),
        ),
    )

    runtime = build_runtime(settings)

    # Inject mock provider (skips real Ollama)
    from aion.ai_runtime.providers import MockAIProvider
    mock = MockAIProvider(response="Hello from diagnostics!")
    runtime.provider_manager.register(mock)

    await runtime.start()

    # Run a sample inference
    req = CapabilityRequest(
        capability=ModelCapability.CHAT,
        prompt="What can you do?",
    )
    result = await runtime.infer(req)
    print(f"Inference result: {result.text!r}")
    print(f"Status: {result.status.value}  Model: {result.model_used}  Duration: {result.duration_ms:.1f}ms\n")

    # Print diagnostics
    runtime.print_diagnostics()

    await runtime.stop()


if __name__ == "__main__":
    asyncio.run(main())
