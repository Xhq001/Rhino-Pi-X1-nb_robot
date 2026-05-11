"""Shared tool registration primitives used by the agent runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


ToolHandler = Callable[..., Any]


@dataclass(slots=True)
class ToolDefinition:
    """Describe a tool in both executable and LLM-schema form."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler

    def to_schema(self) -> dict[str, Any]:
        """Convert the tool definition to the schema expected by the model API."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(slots=True)
class ToolExecutionContext:
    """Runtime context injected into every tool call."""

    workdir: Path
    project_root: Path
    todo_manager: Any | None = None


class ToolRegistry:
    """Store tool definitions and dispatch calls by tool name."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a new tool and reject duplicate names early."""
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        """Return a tool definition if it exists."""
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """Expose all registered tools as LLM-callable schemas."""
        return [tool.to_schema() for tool in self._tools.values()]

    def execute(self, name: str, context: ToolExecutionContext, payload: dict[str, Any]) -> Any:
        """Run a tool handler with its execution context and validated payload."""
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name}")
        return tool.handler(context=context, **payload)
