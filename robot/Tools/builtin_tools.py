"""Built-in tools that support agent orchestration rather than robot hardware."""

from __future__ import annotations

from typing import Any

from .registry import ToolDefinition, ToolExecutionContext, ToolRegistry


def _run_todo(*, context: ToolExecutionContext, items: list[dict[str, Any]]) -> str:
    """Update the in-memory todo list tracked by the current agent session."""
    if context.todo_manager is None:
        raise RuntimeError("todo manager is not available")
    return context.todo_manager.update(items)


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Register bookkeeping tools shared by every agent session."""
    registry.register(
        ToolDefinition(
            name="todo",
            description="Update task list. Track progress on multi-step tasks.",
            input_schema={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["id", "text", "status"],
                        },
                    }
                },
                "required": ["items"],
            },
            handler=_run_todo,
        )
    )
