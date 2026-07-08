"""Module registry for AION."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .module import LifecycleModule


@dataclass(slots=True)
class ModuleRegistry:
    """Stores runtime modules by name."""

    _modules: dict[str, LifecycleModule] = field(default_factory=dict)

    def register(self, module: LifecycleModule) -> None:
        """Register a module and reject duplicates by module name."""

        name = module.info.name
        if name in self._modules:
            raise ValueError(f"Module '{name}' is already registered.")
        self._modules[name] = module

    def get(self, name: str) -> LifecycleModule:
        """Return a registered module by name."""

        return self._modules[name]

    def values(self) -> Iterable[LifecycleModule]:
        """Iterate over registered modules in registration order."""

        return self._modules.values()

    def names(self) -> list[str]:
        """Return the registered module names."""

        return list(self._modules)
