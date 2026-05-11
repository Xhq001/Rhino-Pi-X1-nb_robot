"""CLI-oriented agent loop that binds the LLM to the local robot toolset."""

import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Callable

from anthropic import Anthropic
from dotenv import load_dotenv
from Tools import ToolExecutionContext, build_default_tool_registry

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

_CLIENT: Anthropic | None = None


def _required_env(name: str) -> str:
    """Read a required environment variable with a setup-oriented error."""
    value = os.getenv(name)
    if value:
        return value
    raise RuntimeError(
        f"缺少环境变量 {name}。请先执行 `cp robot/.env.example robot/.env`，"
        "再填写模型服务配置。"
    )


def _model_id() -> str:
    """Return the configured model id."""
    return _required_env("MODEL_ID")


def _anthropic_client() -> Anthropic:
    """Create the Anthropic client lazily so imports work before local setup."""
    global _CLIENT
    if _CLIENT is None:
        base_url = os.getenv("ANTHROPIC_BASE_URL")
        if base_url:
            # Some OpenAI-compatible gateways reject Anthropic's extra auth header,
            # so we drop it when a custom base URL is configured.
            os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        _CLIENT = Anthropic(
            base_url=base_url,
            api_key=_required_env("ANTHROPIC_API_KEY"),
        )
    return _CLIENT

SYSTEM_TEMPLATE = """You are a coding agent at {workdir}.
Use the todo tool to plan multi-step tasks. Mark in_progress before starting, completed when done.
Prefer tools over prose.
If the user provides an EEG file path or asks for EEG-driven grasping, use eeg_target_inference first.
For robot tasks, use vision_perception first to get detections.
If you have a 3D camera point, convert it with camera_point_to_arm_base before calling arm_move.
Use arm_initialize when you need to reset the arm to the configured initial absolute pose.
For relative arm requests such as "move left/right/up/down", prefer arm_offset_move.
Arm base frame convention is +X forward, +Y left, +Z up, so moving left means increasing Y."""


class TodoManager:
    """Track the agent's multi-step plan in a compact UI-friendly format."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def update(self, items: list[dict[str, Any]]) -> str:
        """Validate and replace the current todo list."""
        if len(items) > 20:
            raise ValueError("Max 20 todos allowed")
        validated = []
        in_progress_count = 0
        for index, item in enumerate(items):
            text = str(item.get("text", "")).strip()
            status = str(item.get("status", "pending")).lower()
            item_id = str(item.get("id", str(index + 1)))
            if not text:
                raise ValueError(f"Item {item_id}: text required")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Item {item_id}: invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"id": item_id, "text": text, "status": status})
        if in_progress_count > 1:
            raise ValueError("Only one task can be in_progress at a time")
        self.items = validated
        return self.render()

    def render(self) -> str:
        """Render todos into a plain-text checklist used by the UI and CLI."""
        if not self.items:
            return "No todos."
        lines = []
        for item in self.items:
            marker = {
                "pending": "[ ]",
                "in_progress": "[>]",
                "completed": "[x]",
            }[item["status"]]
            lines.append(f"{marker} #{item['id']}: {item['text']}")
        done = sum(1 for item in self.items if item["status"] == "completed")
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)


def _block_attr(block: Any, key: str, default: Any = None) -> Any:
    """Support both dict-based and SDK-object-based content blocks."""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def normalize_content_blocks(blocks: Any) -> list[dict[str, Any]]:
    """Normalize model responses into a serializable message structure."""
    if isinstance(blocks, str):
        return [{"type": "text", "text": blocks}]

    normalized = []
    for block in blocks:
        block_type = _block_attr(block, "type")
        if block_type == "text":
            normalized.append({"type": "text", "text": _block_attr(block, "text", "")})
            continue
        if block_type == "tool_use":
            normalized.append(
                {
                    "type": "tool_use",
                    "id": _block_attr(block, "id"),
                    "name": _block_attr(block, "name"),
                    "input": _block_attr(block, "input", {}),
                }
            )
    return normalized


def extract_text_from_content(content: Any) -> str:
    """Extract only user-facing text blocks from a mixed content payload."""
    if isinstance(content, str):
        return content.strip()

    texts = []
    for block in content or []:
        if _block_attr(block, "type") == "text":
            text = str(_block_attr(block, "text", "")).strip()
            if text:
                texts.append(text)
    return "\n\n".join(texts).strip()


class AgentSession:
    """Own one conversation session, its tool registry, and todo state."""

    def __init__(self, workdir: Path | None = None) -> None:
        self.workdir = (workdir or PROJECT_ROOT).resolve()
        self.system_prompt = SYSTEM_TEMPLATE.format(workdir=self.workdir)
        self.history: list[dict[str, Any]] = []
        self.todo = TodoManager()
        self.tool_registry = build_default_tool_registry()

    def reset(self) -> None:
        """Clear message history and rebuild the session state from scratch."""
        self.history.clear()
        self.todo = TodoManager()
        self.tool_registry = build_default_tool_registry()

    def todo_snapshot(self) -> str:
        """Return the current todo list for external display."""
        return self.todo.render()

    def ask(
        self,
        query: str,
        on_status: Callable[[str], None] | None = None,
        on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_log: Callable[[str, str], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> str:
        """Submit one natural-language query and return the assistant text reply."""
        message = query.strip()
        if not message:
            return ""
        self.history.append({"role": "user", "content": message})
        final_content = self._agent_loop(
            on_status=on_status,
            on_tool_start=on_tool_start,
            on_tool_log=on_tool_log,
            on_tool_result=on_tool_result,
        )
        return extract_text_from_content(final_content)

    def _agent_loop(
        self,
        on_status: Callable[[str], None] | None = None,
        on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_log: Callable[[str, str], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the tool-calling loop until the model stops requesting tools."""
        rounds_since_todo = 0
        tool_context = ToolExecutionContext(
            workdir=self.workdir,
            project_root=PROJECT_ROOT,
            todo_manager=self.todo,
        )

        while True:
            if on_status:
                on_status("模型思考中...")
            # History is replayed on every round so the model can see both the
            # user dialog and the structured tool results it produced earlier.
            response = _anthropic_client().messages.create(
                model=_model_id(),
                system=self.system_prompt,
                messages=self.history,
                tools=self.tool_registry.schemas(),
                max_tokens=8000,
            )
            assistant_content = normalize_content_blocks(response.content)
            self.history.append({"role": "assistant", "content": assistant_content})

            if response.stop_reason != "tool_use":
                if on_status:
                    on_status("模型已生成最终回复。")
                return assistant_content

            results = []
            used_todo = False
            for block in assistant_content:
                if block.get("type") != "tool_use":
                    continue
                name = block["name"]
                payload = block.get("input", {})
                if on_tool_start:
                    on_tool_start(name, payload)
                if on_status:
                    on_status(f"正在执行工具: {name}")

                tool_stdout = io.StringIO()
                try:
                    with redirect_stdout(tool_stdout), redirect_stderr(tool_stdout):
                        # Tool stdout/stderr is captured so the UI can show low-level logs
                        # without mixing them into the assistant's final natural-language reply.
                        output = self.tool_registry.execute(
                            name,
                            tool_context,
                            payload,
                        )
                except Exception as exc:  # noqa: BLE001
                    output = f"Error: {exc}"

                execution_log = tool_stdout.getvalue().strip()
                if execution_log and on_tool_log:
                    on_tool_log(name, execution_log)

                output_text = str(output)
                if on_tool_result:
                    on_tool_result(name, output_text)
                if on_status:
                    on_status(f"工具执行完成: {name}")
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": output_text,
                    }
                )
                if name == "todo":
                    used_todo = True

            rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
            if rounds_since_todo >= 3:
                # Nudge the model to keep its internal task tracking fresh on long tool chains.
                results.append({"type": "text", "text": "<reminder>Update your todos.</reminder>"})

            # Tool results are fed back as a synthetic user turn because that is
            # the format expected by Anthropic's tool-calling message contract.
            self.history.append({"role": "user", "content": results})


def _print_tool_result(name: str, output: str) -> None:
    """Print a shortened tool result in the interactive CLI."""
    print(f"> {name}:")
    print(output[:200])


def main() -> int:
    """Run the interactive terminal agent until the user exits."""
    session = AgentSession()
    while True:
        try:
            query = input("\033[36ms03 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        reply = session.ask(query, on_tool_result=_print_tool_result)
        if reply:
            print(reply)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
