"""Tool registry bootstrap for the robot agent."""

from __future__ import annotations

from .arm_tool import register_arm_tool
from .builtin_tools import register_builtin_tools
from .eeg_tool import register_eeg_tool
from .registry import ToolExecutionContext, ToolRegistry
from .vision_tool import register_vision_tool


def build_default_tool_registry() -> ToolRegistry:
    """Build the standard tool set used by both the CLI agent and the Gradio UI."""
    registry = ToolRegistry()
    register_builtin_tools(registry)
    register_eeg_tool(registry)
    register_vision_tool(registry)
    register_arm_tool(registry)
    return registry


__all__ = [
    "ToolExecutionContext",
    "ToolRegistry",
    "build_default_tool_registry",
]
