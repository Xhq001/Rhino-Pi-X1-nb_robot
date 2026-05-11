#!/usr/bin/env python3
"""通过串口向四轴机械臂发送 JSON 控制指令。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import serial

try:
    from .env_config import load_package_env
except ImportError:
    from env_config import load_package_env


load_package_env(__file__)

DEFAULT_PORT = os.getenv("ARM_SERIAL_PORT", "/dev/ttyUSB0")
DEFAULT_BAUDRATE = int(os.getenv("ARM_SERIAL_BAUDRATE", "115200"))
DEFAULT_TIMEOUT = float(os.getenv("ARM_SERIAL_TIMEOUT", "1.0"))
DEFAULT_COMMAND_TYPE = 1041
LED_COMMAND_TYPE = 114
LED_ON_VALUE = 255
LED_OFF_VALUE = 0


def build_motion_command(x: float, y: float, z: float, t: float) -> dict[str, float]:
    """构建机械臂运动控制指令。

    坐标系说明：
    - X 正方向：机械臂正前方
    - Y 正方向：机械臂前方左侧
    - Z 正方向：机械臂竖直向上
    - t：机械爪旋转角度，单位为弧度
    """
    return {
        "T": DEFAULT_COMMAND_TYPE,
        "x": x,
        "y": y,
        "z": z,
        "t": t,
    }


def build_led_command(*, led: int | bool) -> dict[str, int]:
    """Construct the LED control packet used by the arm firmware."""
    value = LED_ON_VALUE if bool(led) else LED_OFF_VALUE
    return {
        "T": LED_COMMAND_TYPE,
        "led": value,
    }


def normalize_command(raw_command: dict[str, Any]) -> dict[str, float]:
    """Validate a motion packet and coerce numeric fields to float."""
    required_fields = ("x", "y", "z", "t")
    missing_fields = [field for field in required_fields if field not in raw_command]
    if missing_fields:
        raise ValueError(f"缺少字段: {', '.join(missing_fields)}")

    command_type = int(raw_command.get("T", DEFAULT_COMMAND_TYPE))
    if command_type != DEFAULT_COMMAND_TYPE:
        raise ValueError(f"T 必须为 {DEFAULT_COMMAND_TYPE}，当前为 {command_type}")

    normalized = {
        "T": command_type,
        "x": float(raw_command["x"]),
        "y": float(raw_command["y"]),
        "z": float(raw_command["z"]),
        "t": float(raw_command["t"]),
    }
    return normalized


def send_command(
    port: str,
    baudrate: int,
    timeout: float,
    command: dict[str, Any],
) -> None:
    """Send one JSON command over the configured serial port."""
    payload = json.dumps(command, ensure_ascii=False)
    with serial.Serial(port=port, baudrate=baudrate, timeout=timeout) as ser:
        ser.write(payload.encode("utf-8") + b"\n")
        ser.flush()


def send_commands(
    port: str,
    baudrate: int,
    timeout: float,
    commands: list[dict[str, Any]],
) -> None:
    """Send multiple JSON commands over one serial session."""
    with serial.Serial(port=port, baudrate=baudrate, timeout=timeout) as ser:
        # Reusing a single serial session avoids reopen jitter between back-to-
        # back arm packets such as "move" followed by "LED update".
        for command in commands:
            payload = json.dumps(command, ensure_ascii=False)
            ser.write(payload.encode("utf-8") + b"\n")
            ser.flush()


def parse_json_command(json_text: str) -> dict[str, float]:
    """Parse a JSON string from CLI input into a validated arm command."""
    try:
        raw_command = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 解析失败: {exc}") from exc

    if not isinstance(raw_command, dict):
        raise ValueError("输入的 JSON 必须是对象，例如：{\"x\": 100, \"y\": 0, \"z\": 50, \"t\": 3.14}")

    return normalize_command(raw_command)


def read_command_from_stdin() -> dict[str, float]:
    """Read a JSON command payload from standard input."""
    stdin_text = sys.stdin.read().strip()
    if not stdin_text:
        raise ValueError("标准输入为空，请通过管道传入 JSON 数据。")
    return parse_json_command(stdin_text)


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone CLI parser for direct arm control debugging."""
    parser = argparse.ArgumentParser(
        description="通过串口发送四轴机械臂 JSON 运动控制指令。",
    )
    parser.add_argument("--port", default=DEFAULT_PORT, help=f"串口设备，默认 {DEFAULT_PORT}")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help=f"波特率，默认 {DEFAULT_BAUDRATE}")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"串口超时，默认 {DEFAULT_TIMEOUT} 秒")
    parser.add_argument("--x", type=float, help="末端点 X 坐标，单位 mm")
    parser.add_argument("--y", type=float, help="末端点 Y 坐标，单位 mm")
    parser.add_argument("--z", type=float, help="末端点 Z 坐标，单位 mm")
    parser.add_argument("--t", type=float, help="机械爪旋转角度，单位弧度")
    parser.add_argument(
        "--json",
        help='直接传入 JSON 字符串，例如: \'{"T":1041,"x":120,"y":40,"z":60,"t":3.14}\'',
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="从标准输入读取 JSON，例如: echo '{\"x\":120,\"y\":40,\"z\":60,\"t\":3.14}' | python3 arm_controller.py --stdin",
    )
    return parser


def resolve_command(args: argparse.Namespace) -> dict[str, float]:
    """Resolve one command from `--json`, `--stdin`, or explicit coordinates."""
    if args.json:
        return parse_json_command(args.json)

    if args.stdin:
        return read_command_from_stdin()

    coordinates = (args.x, args.y, args.z, args.t)
    if any(value is not None for value in coordinates):
        if not all(value is not None for value in coordinates):
            raise ValueError("使用命令行坐标模式时，必须同时提供 --x --y --z --t")
        return build_motion_command(args.x, args.y, args.z, args.t)

    raise ValueError("请使用 --json、--stdin，或者同时提供 --x --y --z --t")


def main() -> int:
    """CLI entrypoint for sending one command to the robot arm."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        command = resolve_command(args)
        send_command(
            port=args.port,
            baudrate=args.baudrate,
            timeout=args.timeout,
            command=command,
        )
    except serial.SerialException as exc:
        print(f"串口打开或发送失败: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    print("已发送控制指令:")
    print(json.dumps(command, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
