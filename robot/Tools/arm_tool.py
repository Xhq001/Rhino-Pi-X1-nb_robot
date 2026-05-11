"""Agent-facing wrappers around the lower-level arm serial control module."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from Package import arm_control

from .registry import ToolDefinition, ToolExecutionContext, ToolRegistry

DEFAULT_TOOL_ROTATION = float(os.getenv("ARM_DEFAULT_T", "3.14"))
DEFAULT_INITIAL_POSE = {
    "T": arm_control.DEFAULT_COMMAND_TYPE,
    "x": float(os.getenv("ARM_INITIAL_X_MM", "235")),
    "y": float(os.getenv("ARM_INITIAL_Y_MM", "0")),
    "z": float(os.getenv("ARM_INITIAL_Z_MM", "234")),
    "t": float(os.getenv("ARM_INITIAL_T_RAD", str(DEFAULT_TOOL_ROTATION))),
}
MAX_HISTORY_ITEMS = 200
AXIS_CONVENTION = {
    "x_positive": "forward",
    "y_positive": "left",
    "z_positive": "up",
}


def _arm_artifact_dir(context: ToolExecutionContext) -> Path:
    """Return the artifact directory used to persist arm state."""
    path = context.project_root / "artifacts" / "arm"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _arm_state_path(context: ToolExecutionContext) -> Path:
    """Return the JSON file used to persist arm state across calls."""
    return _arm_artifact_dir(context) / "arm_state.json"


def _now_iso() -> str:
    """Return a compact timestamp for arm history records."""
    return datetime.now().isoformat(timespec="seconds")


def _pose_dict(x: float, y: float, z: float, t: float) -> dict[str, float]:
    """Normalize a pose payload to the precision used in state files."""
    return {
        "x": round(float(x), 3),
        "y": round(float(y), 3),
        "z": round(float(z), 3),
        "t": round(float(t), 6),
    }


def _command_pose(command: dict[str, float]) -> dict[str, float]:
    """Extract only the pose fields from a motion command."""
    return _pose_dict(command["x"], command["y"], command["z"], command["t"])


def _initial_pose() -> dict[str, float]:
    """Return a copy of the configured home pose."""
    return dict(DEFAULT_INITIAL_POSE)


def _led_command(led_on: bool) -> dict[str, int]:
    """Build the LED command paired with motion commands."""
    return arm_control.build_led_command(led=led_on)


def _default_state() -> dict[str, Any]:
    """Create the default state snapshot used when no history file exists."""
    initial_pose = _command_pose(_initial_pose())
    return {
        "initialized": False,
        "initial_pose_mm": initial_pose,
        "current_pose_mm": initial_pose,
        "last_command_mm": None,
        "led_on": False,
        "history": [],
        "axis_convention": dict(AXIS_CONVENTION),
    }


def _load_state(context: ToolExecutionContext) -> dict[str, Any]:
    """Load the arm state file, falling back to defaults on corruption."""
    path = _arm_state_path(context)
    if not path.exists():
        return _default_state()
    try:
        state = json.loads(path.read_text())
    except json.JSONDecodeError:
        return _default_state()

    if not isinstance(state, dict):
        return _default_state()

    merged = _default_state()
    merged.update(state)
    if not isinstance(merged.get("history"), list):
        merged["history"] = []
    return merged


def _save_state(context: ToolExecutionContext, state: dict[str, Any]) -> None:
    """Persist the arm state to disk for later inspection and recovery."""
    _arm_state_path(context).write_text(json.dumps(state, ensure_ascii=False, indent=2))


def _append_history(
    state: dict[str, Any],
    *,
    action: str,
    status: str,
    command: dict[str, float],
    led_command: dict[str, int] | None,
    previous_pose: dict[str, float] | None,
    notes: list[str] | None = None,
) -> None:
    """Append one arm action to bounded history for later debugging."""
    history = list(state.get("history", []))
    history.append(
        {
            "timestamp": _now_iso(),
            "action": action,
            "status": status,
            "command_mm": _command_pose(command),
            "led_command": led_command,
            "led_on": bool(state.get("led_on", False)),
            "previous_pose_mm": previous_pose,
            "current_pose_mm": _command_pose(command),
            "notes": notes or [],
        }
    )
    state["history"] = history[-MAX_HISTORY_ITEMS:]


def _resolve_serial_params(
    *,
    port: str | None,
    baudrate: int | None,
    timeout: float | None,
) -> tuple[str, int, float]:
    """Merge optional tool overrides with serial defaults from the environment."""
    return (
        port or arm_control.DEFAULT_PORT,
        int(baudrate or arm_control.DEFAULT_BAUDRATE),
        float(timeout or arm_control.DEFAULT_TIMEOUT),
    )


def _send_if_needed(
    *,
    commands: list[dict[str, Any]],
    resolved_port: str,
    resolved_baudrate: int,
    resolved_timeout: float,
    dry_run: bool,
) -> str:
    """Optionally dispatch commands to hardware or simulate them in dry-run mode."""
    if dry_run:
        return "dry_run"
    arm_control.send_commands(
        port=resolved_port,
        baudrate=resolved_baudrate,
        timeout=resolved_timeout,
        commands=commands,
    )
    return "sent"


def _build_response(
    *,
    state: dict[str, Any],
    status: str,
    action: str,
    command: dict[str, float],
    command_sequence: list[dict[str, Any]],
    led_command: dict[str, int] | None,
    resolved_port: str,
    resolved_baudrate: int,
    resolved_timeout: float,
    notes: list[str] | None = None,
) -> str:
    """Build the JSON payload returned to the agent after an arm action."""
    payload = {
        "status": status,
        "action": action,
        "port": resolved_port,
        "baudrate": resolved_baudrate,
        "timeout": resolved_timeout,
        "command": command,
        "command_sequence": command_sequence,
        "led_command": led_command,
        "initial_pose_mm": state["initial_pose_mm"],
        "current_pose_mm": state["current_pose_mm"],
        "last_command_mm": state["last_command_mm"],
        "led_on": bool(state.get("led_on", False)),
        "history_count": len(state["history"]),
        "state_file": str(state.get("state_file", "")),
        "axis_convention": dict(AXIS_CONVENTION),
        "notes": notes or [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _current_pose_or_initial(state: dict[str, Any]) -> dict[str, float]:
    """Return the tracked current pose, falling back to the configured home pose."""
    current_pose = state.get("current_pose_mm")
    if isinstance(current_pose, dict):
        return _pose_dict(
            current_pose["x"],
            current_pose["y"],
            current_pose["z"],
            current_pose["t"],
        )
    return _command_pose(_initial_pose())


def _arm_initialize(
    *,
    context: ToolExecutionContext,
    dry_run: bool = False,
    port: str | None = None,
    baudrate: int | None = None,
    timeout: float | None = None,
) -> str:
    """Reset the arm to its configured home pose and clear tracked state."""
    command = _initial_pose()
    led_command = _led_command(False)
    command_sequence = [command, led_command]
    state = _load_state(context)
    state_path = _arm_state_path(context)
    previous_pose = state.get("current_pose_mm")
    resolved_port, resolved_baudrate, resolved_timeout = _resolve_serial_params(
        port=port,
        baudrate=baudrate,
        timeout=timeout,
    )
    status = _send_if_needed(
        commands=command_sequence,
        resolved_port=resolved_port,
        resolved_baudrate=resolved_baudrate,
        resolved_timeout=resolved_timeout,
        dry_run=dry_run,
    )

    notes = [
        "机械臂已恢复到配置的 home pose",
        "已在恢复位置后关闭机械臂 LED 指示灯",
    ]
    state["initialized"] = True
    state["initial_pose_mm"] = _command_pose(command)
    state["current_pose_mm"] = _command_pose(command)
    state["last_command_mm"] = _command_pose(command)
    state["state_file"] = str(state_path)
    state["led_on"] = False
    _append_history(
        state,
        action="initialize",
        status=status,
        command=command,
        led_command=led_command,
        previous_pose=previous_pose,
        notes=notes,
    )
    _save_state(context, state)
    return _build_response(
        state=state,
        status=status,
        action="initialize",
        command=command,
        command_sequence=command_sequence,
        led_command=led_command,
        resolved_port=resolved_port,
        resolved_baudrate=resolved_baudrate,
        resolved_timeout=resolved_timeout,
        notes=notes,
    )


def _arm_move(
    *,
    context: ToolExecutionContext,
    x: float,
    y: float,
    z: float,
    t: float | None = None,
    dry_run: bool = False,
    port: str | None = None,
    baudrate: int | None = None,
    timeout: float | None = None,
) -> str:
    """Send one absolute move command and update the tracked arm state."""
    command = arm_control.build_motion_command(
        x=float(x),
        y=float(y),
        z=float(z),
        t=float(DEFAULT_TOOL_ROTATION if t is None else t),
    )
    led_command = _led_command(True)
    command_sequence = [led_command, command]
    state = _load_state(context)
    state_path = _arm_state_path(context)
    previous_pose = state.get("current_pose_mm")
    resolved_port, resolved_baudrate, resolved_timeout = _resolve_serial_params(
        port=port,
        baudrate=baudrate,
        timeout=timeout,
    )
    status = _send_if_needed(
        commands=command_sequence,
        resolved_port=resolved_port,
        resolved_baudrate=resolved_baudrate,
        resolved_timeout=resolved_timeout,
        dry_run=dry_run,
    )

    notes = [
        "已在移动到抓取位姿前打开机械臂 LED 指示灯",
        "机械臂基坐标系采用 +X 向前、+Y 向左、+Z 向上",
    ]
    if not state.get("initialized", False):
        notes.append("状态文件尚未显式初始化，已基于配置的初始位姿建立绝对位姿记录")
        state["initialized"] = True
        state["initial_pose_mm"] = state.get("initial_pose_mm") or _command_pose(_initial_pose())

    state["current_pose_mm"] = _command_pose(command)
    state["last_command_mm"] = _command_pose(command)
    state["state_file"] = str(state_path)
    state["led_on"] = True
    _append_history(
        state,
        action="move",
        status=status,
        command=command,
        led_command=led_command,
        previous_pose=previous_pose,
        notes=notes,
    )
    _save_state(context, state)
    return _build_response(
        state=state,
        status=status,
        action="move",
        command=command,
        command_sequence=command_sequence,
        led_command=led_command,
        resolved_port=resolved_port,
        resolved_baudrate=resolved_baudrate,
        resolved_timeout=resolved_timeout,
        notes=notes,
    )


def _arm_offset_move(
    *,
    context: ToolExecutionContext,
    delta_x: float = 0.0,
    delta_y: float = 0.0,
    delta_z: float = 0.0,
    t: float | None = None,
    dry_run: bool = False,
    port: str | None = None,
    baudrate: int | None = None,
    timeout: float | None = None,
) -> str:
    """Apply a relative offset in the arm base frame and send the resulting absolute pose."""
    state = _load_state(context)
    base_pose = _current_pose_or_initial(state)
    target_pose = {
        "x": round(base_pose["x"] + float(delta_x), 3),
        "y": round(base_pose["y"] + float(delta_y), 3),
        "z": round(base_pose["z"] + float(delta_z), 3),
        "t": round(base_pose["t"] if t is None else float(t), 6),
    }
    response = json.loads(
        _arm_move(
            context=context,
            x=target_pose["x"],
            y=target_pose["y"],
            z=target_pose["z"],
            t=target_pose["t"],
            dry_run=dry_run,
            port=port,
            baudrate=baudrate,
            timeout=timeout,
        )
    )
    response["action"] = "offset_move"
    response["previous_pose_mm"] = base_pose
    response["delta_mm"] = {
        "x": round(float(delta_x), 3),
        "y": round(float(delta_y), 3),
        "z": round(float(delta_z), 3),
    }
    response["notes"] = list(response.get("notes", [])) + [
        "相对移动采用机械臂基坐标系：+X 向前，+Y 向左，+Z 向上",
        "因此向左移动 10cm 应传入 delta_y=100，向右移动 10cm 应传入 delta_y=-100",
    ]
    return json.dumps(response, ensure_ascii=False, indent=2)


def _arm_get_state(*, context: ToolExecutionContext) -> str:
    """Expose the persisted arm state to the agent or UI."""
    state = _load_state(context)
    state["state_file"] = str(_arm_state_path(context))
    state["axis_convention"] = dict(AXIS_CONVENTION)
    return json.dumps(state, ensure_ascii=False, indent=2)


def register_arm_tool(registry: ToolRegistry) -> None:
    """Register arm control tools used by the agent."""
    registry.register(
        ToolDefinition(
            name="arm_initialize",
            description=(
                "Move the arm to the configured initial absolute pose "
                '{"T":1041,"x":235,"y":0,"z":234,"t":3.14}, reset pose tracking, and turn off the LED.'
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "dry_run": {
                        "type": "boolean",
                        "description": "If true, only validate and record the initialize action.",
                    },
                    "port": {
                        "type": "string",
                        "description": "Optional serial port override.",
                    },
                    "baudrate": {
                        "type": "integer",
                        "description": "Optional serial baudrate override.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional serial timeout override.",
                    },
                },
            },
            handler=_arm_initialize,
        )
    )
    registry.register(
        ToolDefinition(
            name="arm_move",
            description=(
                "Turn on the LED, then send an absolute motion command to the arm in millimeters and update the tracked absolute pose. "
                "The arm base frame is +X forward, +Y left, +Z up. "
                "For example, increasing y moves the arm left; decreasing y moves it right."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Target X in millimeters"},
                    "y": {"type": "number", "description": "Target Y in millimeters"},
                    "z": {"type": "number", "description": "Target Z in millimeters"},
                    "t": {
                        "type": "number",
                        "description": "End effector rotation in radians. Optional.",
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "If true, only validate and record the target command.",
                    },
                    "port": {
                        "type": "string",
                        "description": "Optional serial port override.",
                    },
                    "baudrate": {
                        "type": "integer",
                        "description": "Optional serial baudrate override.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional serial timeout override.",
                    },
                },
                "required": ["x", "y", "z"],
            },
            handler=_arm_move,
        )
    )
    registry.register(
        ToolDefinition(
            name="arm_offset_move",
            description=(
                "Move the arm by a relative offset from the tracked current pose. "
                "Axis convention is +X forward, +Y left, +Z up, so delta_y=100 means move left by 100mm."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "delta_x": {"type": "number", "description": "Relative X offset in millimeters."},
                    "delta_y": {
                        "type": "number",
                        "description": "Relative Y offset in millimeters. Positive is left, negative is right.",
                    },
                    "delta_z": {"type": "number", "description": "Relative Z offset in millimeters."},
                    "t": {
                        "type": "number",
                        "description": "Optional end effector rotation in radians. Defaults to the current pose rotation.",
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "If true, only validate and record the derived absolute target command.",
                    },
                    "port": {
                        "type": "string",
                        "description": "Optional serial port override.",
                    },
                    "baudrate": {
                        "type": "integer",
                        "description": "Optional serial baudrate override.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional serial timeout override.",
                    },
                },
            },
            handler=_arm_offset_move,
        )
    )
    registry.register(
        ToolDefinition(
            name="arm_get_state",
            description=(
                "Return the current absolute pose, initial pose, axis convention, LED state, "
                "and recent motion history recorded for the arm."
            ),
            input_schema={
                "type": "object",
                "properties": {},
            },
            handler=_arm_get_state,
        )
    )
