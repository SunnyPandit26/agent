"""Provider Manager — owns all provider instances and routes by name."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .models import HealthCheckResult
from .providers import AIProvider, OllamaProvider
from .settings import AIRuntimeSettings


@dataclass(slots=True)
class ProviderManager:
    """Maintains a registry of all configured :class:`AIProvider` instances.

    Providers are registered by name.  The model record's ``provider`` field
    is the lookup key.  Adding a new provider is a one-line registration call.
    """

    _providers: dict[str, AIProvider] = field(default_factory=dict)
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.provider_manager")
    )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, provider: AIProvider) -> None:
        """Register a provider under its declared name."""
        name = provider.provider_name
        self._providers[name] = provider
        self._logger.debug("Registered provider '%s'", name)

    def build_from_settings(self, settings: AIRuntimeSettings) -> None:
        """Build and register providers based on configuration."""
        ollama = OllamaProvider(settings.providers.ollama, logger=self._logger)
        self.register(ollama)
        self._logger.info(
            "Provider Manager initialised with providers: %s",
            list(self._providers),
        )

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, provider_name: str) -> AIProvider | None:
        return self._providers.get(provider_name)

    def get_or_raise(self, provider_name: str) -> AIProvider:
        provider = self._providers.get(provider_name)
        if provider is None:
            raise RuntimeError(
                f"Provider '{provider_name}' is not registered. "
                f"Available: {list(self._providers)}"
            )
        return provider

    def names(self) -> list[str]:
        return list(self._providers.keys())

    # ------------------------------------------------------------------
    # Health checks
    # ------------------------------------------------------------------

    async def health_check(self, provider_name: str) -> HealthCheckResult:
        """Perform a health check on the named provider."""
        provider = self._providers.get(provider_name)
        if provider is None:
            return HealthCheckResult(
                provider=provider_name,
                healthy=False,
                error=f"Provider '{provider_name}' not registered.",
            )
        try:
            healthy, latency_ms = await provider.health_check()
            return HealthCheckResult(
                provider=provider_name,
                healthy=healthy,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            return HealthCheckResult(
                provider=provider_name,
                healthy=False,
                error=str(exc),
            )

    async def health_check_all(self) -> dict[str, HealthCheckResult]:
        """Check all registered providers concurrently."""
        import asyncio
        results = await asyncio.gather(
            *[self.health_check(name) for name in self._providers],
            return_exceptions=True,
        )
        return {
            name: result if isinstance(result, HealthCheckResult)
            else HealthCheckResult(provider=name, healthy=False, error=str(result))
            for name, result in zip(self._providers, results)
        }
