"""Dynamic plugin loader that scans and instantiates Tool classes from files or directories."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from pathlib import Path

from .tool_base import Tool
from .tool_registry import ToolRegistry


class ToolLoader:
    """Discovers and imports Tools from modules, registering them automatically."""

    def __init__(
        self,
        registry: ToolRegistry,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self._logger = logger or logging.getLogger("aion.execution.tool_loader")

    async def load_from_file(self, file_path: Path | str) -> list[Tool]:
        """Load and register all Tool classes defined inside a python file."""
        path = Path(file_path).resolve()
        if not path.is_file():
            self._logger.error("Specified path is not a file: %s", path)
            return []

        if path.suffix != ".py":
            self._logger.warning("Skipping non-python file: %s", path)
            return []

        loaded_tools: list[Tool] = []
        module_name = f"aion.dynamic_tools.{path.stem}"

        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                self._logger.error("Could not create spec for: %s", path)
                return []

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            # Discover all subclasses of Tool (excluding abstract base class Tool itself)
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, Tool) and obj is not Tool:
                    # Try to instantiate the tool. Dynamic tools must accept a descriptor
                    # or have default construction parameters.
                    try:
                        # Inspect constructor to see what it requires
                        sig = inspect.signature(obj)
                        # Instantiate either with default constructor or try to resolve
                        if len(sig.parameters) == 0:
                            instance = obj()  # type: ignore
                        else:
                            # Let's inspect parameter annotations or create a default descriptor
                            from .tool_models import ToolDescriptor
                            default_desc = ToolDescriptor(
                                name=obj.__name__.lower(),
                                description=f"Dynamically loaded tool: {obj.__name__}",
                            )
                            instance = obj(default_desc)

                        await self.registry.register(instance)
                        loaded_tools.append(instance)
                        self._logger.info("Dynamically loaded tool '%s' from %s", instance.descriptor.name, path.name)
                    except Exception:
                        self._logger.exception("Failed to instantiate tool class '%s' in module %s", name, path)

        except Exception:
            self._logger.exception("Failed to load module file: %s", path)

        return loaded_tools

    async def load_from_directory(self, dir_path: Path | str) -> list[Tool]:
        """Scan a directory and load all Tool subclasses defined in any .py files."""
        path = Path(dir_path).resolve()
        if not path.is_dir():
            self._logger.error("Specified path is not a directory: %s", path)
            return []

        self._logger.info("Scanning directory for tool plugins: %s", path)
        loaded_tools: list[Tool] = []
        for child in path.iterdir():
            if child.is_file() and child.suffix == ".py" and not child.name.startswith("_"):
                tools = await self.load_from_file(child)
                loaded_tools.extend(tools)
        return loaded_tools
