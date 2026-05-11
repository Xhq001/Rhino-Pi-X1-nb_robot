"""Gradio control panel that binds text, audio, and EEG inputs to one agent session."""

import argparse
import io
import json
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import gradio as gr

from Tools import ToolExecutionContext
from Utils.asr import PLACEHOLDER_RESULTS, is_test_asr_compatible, probe_audio, transcribe_with_test_asr
from reactAgent import AgentSession

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ASR_BIN = PROJECT_ROOT / "Utils" / "bin" / "test_asr"
MAX_LOG_CHARS = 30000

CUSTOM_CSS = """
:root {
  --page-bg: radial-gradient(circle at top left, #ffe7c2 0%, #f7efe2 38%, #e8f0e8 100%);
  --panel-bg: rgba(255, 251, 245, 0.82);
  --panel-border: rgba(98, 74, 34, 0.14);
  --shadow: 0 18px 40px rgba(110, 82, 32, 0.12);
}

body, .gradio-container {
  background: var(--page-bg);
  font-family: "Noto Sans SC", "IBM Plex Sans", sans-serif;
}

.app-shell {
  max-width: 1380px;
  margin: 0 auto;
}

.glass-panel {
  background: var(--panel-bg);
  border: 1px solid var(--panel-border);
  border-radius: 20px;
  box-shadow: var(--shadow);
  backdrop-filter: blur(10px);
}

.title-block {
  padding: 8px 4px 20px 4px;
}

.title-block h1 {
  margin: 0;
  font-size: 2.2rem;
  letter-spacing: 0.02em;
}

.title-block p {
  margin: 8px 0 0 0;
  color: #5e584d;
}
"""

THEME = gr.themes.Base(
    primary_hue="amber",
    secondary_hue="emerald",
    neutral_hue="stone",
    font=["Noto Sans SC", "IBM Plex Sans", "sans-serif"],
)


def ensure_session(session: AgentSession | None) -> AgentSession:
    """Reuse an existing agent session or create a fresh one for UI events."""
    return session if isinstance(session, AgentSession) else AgentSession()


def _timestamp() -> str:
    """Return the current wall-clock time for UI log entries."""
    return time.strftime("%H:%M:%S")


def truncate_text(text: str, limit: int = 1200) -> str:
    """Trim long log entries so the UI stays responsive and readable."""
    clean_text = text.strip() or "(no output)"
    if len(clean_text) > limit:
        return clean_text[:limit] + "\n... (truncated)"
    return clean_text


def stringify_payload(payload: Any, limit: int = 800) -> str:
    """Serialize arbitrary tool payloads into short log-friendly text."""
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        text = str(payload)
    return truncate_text(text, limit=limit)


def append_log(log_entries: list[str], title: str, body: str) -> str:
    """Append one formatted log entry and enforce the global log size cap."""
    entry = f"[{_timestamp()}] {title}\n{body.strip() or '(no output)'}"
    log_entries.append(entry)
    joined = "\n\n".join(log_entries)
    if len(joined) > MAX_LOG_CHARS:
        joined = joined[-MAX_LOG_CHARS:]
    return joined


def parse_vision_output(output: str) -> dict[str, Any]:
    """Best-effort parse of the vision tool's JSON result."""
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def vision_media_updates(output: str) -> tuple[str | None, str | None, str | None]:
    """Extract UI image updates and a short status summary from vision output."""
    payload = parse_vision_output(output)
    capture_image = payload.get("image_path")
    detection_image = payload.get("rendered_image_path")
    selected = payload.get("selected_detection") or {}

    capture_value = capture_image if isinstance(capture_image, str) and Path(capture_image).exists() else None
    detection_value = detection_image if isinstance(detection_image, str) and Path(detection_image).exists() else None

    if isinstance(selected, dict) and selected:
        label = selected.get("label", "unknown")
        score = selected.get("score")
        if isinstance(score, (int, float)):
            summary = f"视觉识别完成: {label} ({float(score):.2f})"
        else:
            summary = f"视觉识别完成: {label}"
    else:
        summary = "视觉识别完成，但未选中目标。" if payload else None
    return capture_value, detection_value, summary


def parse_eeg_output(output: str) -> dict[str, Any]:
    """Best-effort parse of the EEG tool's JSON result."""
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def eeg_media_updates(output: str) -> tuple[str | None, str | None]:
    """Extract EEG summary text and a matching reference image for the UI."""
    payload = parse_eeg_output(output)
    if not payload:
        return None, None

    target_label = payload.get("vision_target_label") or payload.get("category_name") or "unknown"
    score = payload.get("score")
    summary_lines = [f"目标类别: {target_label}"]
    if isinstance(score, (int, float)):
        summary_lines.append(f"匹配得分: {float(score):.4f}")

    topk_items = payload.get("topk")
    if isinstance(topk_items, list) and topk_items:
        summary_lines.append("Top-K:")
        for item in topk_items[:5]:
            if not isinstance(item, dict):
                continue
            rank = item.get("rank", "?")
            category_name = item.get("category_name", "unknown")
            item_score = item.get("score")
            if isinstance(item_score, (int, float)):
                summary_lines.append(f"{rank}. {category_name} ({float(item_score):.4f})")
            else:
                summary_lines.append(f"{rank}. {category_name}")

    reference_image = payload.get("reference_image_path")
    reference_value = reference_image if isinstance(reference_image, str) and Path(reference_image).exists() else None
    return "\n".join(summary_lines), reference_value


def execute_tool_with_capture(
    session: AgentSession,
    *,
    name: str,
    payload: dict[str, Any],
) -> tuple[str, str]:
    """Run one tool directly from the UI and capture both output and tool logs."""
    tool_context = ToolExecutionContext(
        workdir=session.workdir,
        project_root=PROJECT_ROOT,
        todo_manager=session.todo,
    )
    tool_stdout = io.StringIO()
    try:
        with redirect_stdout(tool_stdout), redirect_stderr(tool_stdout):
            output = session.tool_registry.execute(name, tool_context, payload)
    except Exception as exc:  # noqa: BLE001
        output = f"Error: {exc}"
    return str(output), tool_stdout.getvalue().strip()


def build_outputs(
    chatbot_history: list,
    session: AgentSession,
    text_value: Any,
    audio_value: Any,
    transcript_value: Any,
    todo_text: str,
    tool_log_text: str,
    status_text: str,
    capture_image: Any,
    detection_image: Any,
    eeg_result_text: Any,
    eeg_reference_image: Any,
):
    """Pack the shared UI outputs so every streaming branch returns the same shape."""
    return (
        chatbot_history,
        session,
        text_value,
        audio_value,
        transcript_value,
        todo_text,
        tool_log_text,
        status_text,
        capture_image,
        detection_image,
        eeg_result_text,
        eeg_reference_image,
    )


def transcribe_audio(audio_path: str | None) -> tuple[str, str]:
    """Transcribe one audio file and return both transcript and user-facing status."""
    if not audio_path:
        return "", "请先结束录音或上传音频文件。"

    wav_path = Path(audio_path).expanduser().resolve()
    audio_info = probe_audio(wav_path)
    compatible = is_test_asr_compatible(wav_path)
    transcript = transcribe_with_test_asr(
        wav_path=wav_path,
        asr_bin=DEFAULT_ASR_BIN,
        normalize=True,
        reject_placeholder=False,
    )

    sample_rate = audio_info.get("sample_rate", "?")
    channels = audio_info.get("channels", "?")
    codec = audio_info.get("codec_name", "?")
    if compatible:
        format_hint = f"原始音频已兼容: {sample_rate}Hz/{channels}ch/{codec}"
    else:
        format_hint = f"原始音频 {sample_rate}Hz/{channels}ch/{codec}，已自动转为 16k/单声道/pcm_s16le"

    if transcript in PLACEHOLDER_RESULTS:
        status = f"转写结果无效。{format_hint}。请重试并把录音时间拉长一点。"
        return "", status

    status = f"转写完成: {wav_path.name}。{format_hint}"
    return transcript, status


def transcribe_audio_to_text(audio_path: str | None):
    """UI adapter that writes the transcript back into the text box."""
    transcript, status = transcribe_audio(audio_path)
    return transcript, transcript, status


def _stream_agent_execution(
    query: str,
    chat_history: list | None,
    session: AgentSession | None,
    *,
    text_value: Any,
    audio_value: Any,
    transcript_value: Any,
    initial_status: str,
    initial_logs: list[str] | None = None,
    eeg_result_value: Any = gr.skip(),
    eeg_image_value: Any = gr.skip(),
):
    """Stream one agent request to Gradio while forwarding tool and status updates."""
    user_query = (query or "").strip()
    if not user_query:
        raise gr.Error("请输入文本，或使用下方语音输入。")

    session = ensure_session(session)
    history = list(chat_history or [])
    base_history = history + [{"role": "user", "content": user_query}]
    working_history = base_history + [{"role": "assistant", "content": "处理中..."}]

    log_entries = list(initial_logs or [])
    tool_log_text = "\n\n".join(log_entries).strip() if log_entries else "等待工具执行。"
    status_text = initial_status
    todo_text = session.todo_snapshot()
    capture_image = gr.skip()
    detection_image = gr.skip()
    eeg_result_text = eeg_result_value
    eeg_reference_image = eeg_image_value

    working_history[-1] = {"role": "assistant", "content": f"处理中...\n\n{status_text}"}
    yield build_outputs(
        working_history,
        session,
        text_value,
        audio_value,
        transcript_value,
        todo_text,
        tool_log_text,
        status_text,
        capture_image,
        detection_image,
        eeg_result_text,
        eeg_reference_image,
    )

    event_queue: Queue[tuple] = Queue()

    def on_status(text: str) -> None:
        event_queue.put(("status", text))

    def on_tool_start(name: str, payload: dict[str, Any]) -> None:
        event_queue.put(("tool_start", name, payload))

    def on_tool_log(name: str, log_text: str) -> None:
        event_queue.put(("tool_log", name, log_text))

    def on_tool_result(name: str, output: str) -> None:
        event_queue.put(("tool_result", name, output))

    def worker() -> None:
        try:
            reply = session.ask(
                user_query,
                on_status=on_status,
                on_tool_start=on_tool_start,
                on_tool_log=on_tool_log,
                on_tool_result=on_tool_result,
            ).strip()
            event_queue.put(("final", reply))
        except Exception as exc:  # noqa: BLE001
            event_queue.put(("error", str(exc)))

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    while True:
        try:
            event = event_queue.get(timeout=0.1)
        except Empty:
            # The UI loop stays responsive by polling a queue fed by the
            # background worker instead of blocking the Gradio event thread.
            if worker_thread.is_alive():
                continue
            break

        pending_events = [event]
        while True:
            try:
                pending_events.append(event_queue.get_nowait())
            except Empty:
                break

        final_reply = None
        failed_reply = None
        # Collapse bursts of tool/status events into one render pass so the page
        # updates smoothly even when a single request triggers multiple tools.
        for pending_event in pending_events:
            kind = pending_event[0]
            if kind == "status":
                status_text = str(pending_event[1])
            elif kind == "tool_start":
                name, payload = pending_event[1], pending_event[2]
                tool_log_text = append_log(log_entries, f"开始执行工具: {name}", stringify_payload(payload))
                status_text = f"正在执行工具: {name}"
            elif kind == "tool_log":
                name, log_text = pending_event[1], pending_event[2]
                tool_log_text = append_log(log_entries, f"工具日志: {name}", truncate_text(log_text, limit=3000))
            elif kind == "tool_result":
                name, output_text = pending_event[1], pending_event[2]
                tool_log_text = append_log(log_entries, f"工具结果: {name}", truncate_text(output_text, limit=4000))
                if name == "vision_perception":
                    capture_update, detection_update, summary = vision_media_updates(output_text)
                    if capture_update is not None:
                        capture_image = capture_update
                    if detection_update is not None:
                        detection_image = detection_update
                    if summary:
                        status_text = summary
                elif name == "eeg_target_inference":
                    eeg_update, eeg_image_update = eeg_media_updates(output_text)
                    if eeg_update is not None:
                        eeg_result_text = eeg_update
                        status_text = "EEG 识别完成。"
                    if eeg_image_update is not None:
                        eeg_reference_image = eeg_image_update
                todo_text = session.todo_snapshot()
            elif kind == "final":
                final_reply = pending_event[1] or "模型本轮没有返回可显示的文本。"
            elif kind == "error":
                failed_reply = f"执行失败: {pending_event[1]}"

        if failed_reply is not None:
            final_history = base_history + [{"role": "assistant", "content": failed_reply}]
            status_text = "处理失败。"
            yield build_outputs(
                final_history,
                session,
                text_value,
                audio_value,
                transcript_value,
                session.todo_snapshot(),
                tool_log_text,
                status_text,
                capture_image,
                detection_image,
                eeg_result_text,
                eeg_reference_image,
            )
            return

        if final_reply is not None:
            status_text = "处理完成。"
            final_history = base_history + [{"role": "assistant", "content": final_reply}]
            yield build_outputs(
                final_history,
                session,
                text_value,
                audio_value,
                transcript_value,
                session.todo_snapshot(),
                tool_log_text,
                status_text,
                capture_image,
                detection_image,
                eeg_result_text,
                eeg_reference_image,
            )
            return

        working_history[-1] = {"role": "assistant", "content": f"处理中...\n\n{status_text}"}
        yield build_outputs(
            working_history,
            session,
            text_value,
            audio_value,
            transcript_value,
            session.todo_snapshot(),
            tool_log_text,
            status_text,
            capture_image,
            detection_image,
            eeg_result_text,
            eeg_reference_image,
        )


def run_agent_stream(message: str, chat_history: list | None, session: AgentSession | None):
    """Handle the standard text-input workflow."""
    initial_logs = [f"[{_timestamp()}] 用户输入\n{truncate_text(message, limit=1000)}"]
    yield from _stream_agent_execution(
        message,
        chat_history,
        session,
        text_value="",
        audio_value=gr.skip(),
        transcript_value=gr.skip(),
        initial_status="请求已接收，准备执行智能体...",
        initial_logs=initial_logs,
        eeg_result_value=gr.skip(),
        eeg_image_value=gr.skip(),
    )


def send_audio_stream(audio_path: str | None, chat_history: list | None, session: AgentSession | None):
    """Handle the voice-input workflow: ASR first, agent execution second."""
    session = ensure_session(session)
    history = list(chat_history or [])
    todo_text = session.todo_snapshot()
    status_text = "语音转写中..."
    log_entries = [f"[{_timestamp()}] 语音输入\n准备调用端侧 ASR 转写"]
    tool_log_text = "\n\n".join(log_entries)
    yield build_outputs(
        history,
        session,
        "",
        audio_path,
        "",
        todo_text,
        tool_log_text,
        status_text,
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
    )

    transcript, transcribe_status = transcribe_audio(audio_path)
    if not transcript:
        tool_log_text = append_log(log_entries, "语音转写失败", transcribe_status)
        yield build_outputs(
            history,
            session,
            "",
            audio_path,
            "",
            todo_text,
            tool_log_text,
            transcribe_status,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )
        return

    tool_log_text = append_log(log_entries, "语音转写结果", truncate_text(transcript, limit=1000))
    yield from _stream_agent_execution(
        transcript,
        history,
        session,
        text_value="",
        audio_value=None,
        transcript_value=transcript,
        initial_status="语音转写完成，开始执行智能体...",
        initial_logs=log_entries,
        eeg_result_value=gr.skip(),
        eeg_image_value=gr.skip(),
    )


def send_eeg_stream(
    eeg_path: str | None,
    message: str,
    chat_history: list | None,
    session: AgentSession | None,
):
    """Handle the EEG workflow: retrieval first, then compose an agent task."""
    if not eeg_path:
        raise gr.Error("请先上传 EEG .npy 文件。")

    session = ensure_session(session)
    history = list(chat_history or [])
    todo_text = session.todo_snapshot()
    status_text = "EEG QNN 推理中..."
    log_entries = [f"[{_timestamp()}] EEG 输入\n{eeg_path}"]
    tool_log_text = "\n\n".join(log_entries)
    eeg_result_text = gr.skip()
    eeg_reference_image = gr.skip()
    yield build_outputs(
        history,
        session,
        message,
        gr.skip(),
        gr.skip(),
        todo_text,
        tool_log_text,
        status_text,
        gr.skip(),
        gr.skip(),
        eeg_result_text,
        eeg_reference_image,
    )

    eeg_payload = {
        "eeg_file": eeg_path,
        "output_name": "gradio-eeg-qnn",
    }
    tool_log_text = append_log(log_entries, "开始执行工具: eeg_target_inference", stringify_payload(eeg_payload))
    eeg_output, eeg_tool_log = execute_tool_with_capture(
        session,
        name="eeg_target_inference",
        payload=eeg_payload,
    )
    if eeg_tool_log:
        tool_log_text = append_log(log_entries, "工具日志: eeg_target_inference", truncate_text(eeg_tool_log, limit=3000))
    tool_log_text = append_log(log_entries, "工具结果: eeg_target_inference", truncate_text(eeg_output, limit=4000))

    eeg_payload_dict = parse_eeg_output(eeg_output)
    if not eeg_payload_dict or eeg_output.startswith("Error:"):
        failed_reply = eeg_output if eeg_output.startswith("Error:") else "EEG 推理失败。"
        final_history = history + [{"role": "assistant", "content": failed_reply}]
        yield build_outputs(
            final_history,
            session,
            message,
            gr.skip(),
            gr.skip(),
            session.todo_snapshot(),
            tool_log_text,
            "EEG 推理失败。",
            gr.skip(),
            gr.skip(),
            eeg_result_text,
            eeg_reference_image,
        )
        return

    eeg_update, eeg_image_update = eeg_media_updates(eeg_output)
    if eeg_update is not None:
        eeg_result_text = eeg_update
    if eeg_image_update is not None:
        eeg_reference_image = eeg_image_update

    category_name = str(eeg_payload_dict.get("category_name") or "").strip()
    vision_target_label = str(eeg_payload_dict.get("vision_target_label") or category_name).strip()
    score = eeg_payload_dict.get("score")
    score_text = f"{float(score):.4f}" if isinstance(score, (int, float)) else "unknown"

    if not category_name:
        final_history = history + [{"role": "assistant", "content": "EEG 已完成推理，但未返回有效目标类别。"}]
        yield build_outputs(
            final_history,
            session,
            message,
            gr.skip(),
            gr.skip(),
            session.todo_snapshot(),
            tool_log_text,
            "EEG 识别失败。",
            gr.skip(),
            gr.skip(),
            eeg_result_text,
            eeg_reference_image,
        )
        return

    composed_query = (
        f"脑电识别结果显示，用户想抓取的目标类别是 {category_name}，"
        f"可用于视觉检测的标签是 {vision_target_label}，匹配分数为 {score_text}。"
        "请先必要时调用 arm_initialize，然后调用 vision_perception 在当前摄像头画面中查找该目标。"
        "如果识别到目标，则使用返回的 recommended_arm_command 或 world_coordinate_mm 调用 arm_move，"
        "将机械臂移动到目标抓取位姿。"
        "如果视觉检测不到目标，请明确说明。"
    )
    extra_message = (message or "").strip()
    if extra_message:
        composed_query = f"{composed_query}\n额外要求：{extra_message}"

    yield from _stream_agent_execution(
        composed_query,
        history,
        session,
        text_value="",
        audio_value=gr.skip(),
        transcript_value=gr.skip(),
        initial_status="EEG 识别完成，开始执行抓取智能体...",
        initial_logs=log_entries,
        eeg_result_value=eeg_result_text,
        eeg_image_value=eeg_reference_image,
    )


def clear_session():
    """Reset every UI field to its initial state."""
    return [], AgentSession(), "", None, "", "No todos.", "等待输入。", "等待输入。", None, None, "等待 EEG 输入。", None


def build_demo() -> gr.Blocks:
    """Construct the full Gradio interface and wire all event handlers."""
    with gr.Blocks(
        title="Final Robot",
    ) as demo:
        session_state = gr.State(AgentSession())

        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <div class="title-block">
                  <h1>Final Robot 控制台</h1>
                  <p>支持文本、语音和 EEG 输入，实时显示状态、工具日志，并展示摄像头原图、视觉识别结果与 EEG 匹配参考图。</p>
                </div>
                """
            )

            with gr.Row(equal_height=False):
                with gr.Column(scale=7, elem_classes=["glass-panel"]):
                    chatbot = gr.Chatbot(
                        label="对话",
                        height=620,
                        buttons=["copy"],
                    )
                    text_input = gr.Textbox(
                        label="文本输入",
                        placeholder="输入任务，例如：拍一张图并识别猫咪，然后移动机械臂到目标位置",
                        lines=3,
                    )
                    with gr.Row():
                        send_text_btn = gr.Button("发送文本", variant="primary")
                        clear_btn = gr.Button("清空会话")

                    transcript_box = gr.Textbox(
                        label="语音转写结果",
                        placeholder="录音结束后会自动尝试转写，这里显示识别结果",
                        lines=3,
                    )

                    with gr.Row():
                        audio_input = gr.Audio(
                            label="语音输入",
                            type="filepath",
                            sources=["microphone", "upload"],
                            format="wav",
                        )

                    with gr.Row():
                        transcribe_btn = gr.Button("转写到文本框")
                        send_audio_btn = gr.Button("语音转写并发送", variant="secondary")

                    eeg_input = gr.File(
                        label="EEG 输入",
                        file_types=[".npy"],
                        type="filepath",
                    )
                    with gr.Row():
                        send_eeg_btn = gr.Button("EEG识别并抓取", variant="secondary")

                with gr.Column(scale=5):
                    status_box = gr.Textbox(
                        label="当前状态",
                        value="等待输入。",
                        lines=2,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    todo_box = gr.Textbox(
                        label="Todo 状态",
                        value="No todos.",
                        lines=10,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    tool_log_box = gr.Textbox(
                        label="实时日志",
                        value="等待输入。",
                        lines=16,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    capture_image = gr.Image(
                        label="摄像头拍摄图像",
                        type="filepath",
                        height=240,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    detection_image = gr.Image(
                        label="识别结果图像",
                        type="filepath",
                        height=240,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    eeg_result_box = gr.Textbox(
                        label="EEG 识别结果",
                        value="等待 EEG 输入。",
                        lines=8,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )
                    eeg_reference_image = gr.Image(
                        label="EEG 匹配参考图",
                        type="filepath",
                        height=220,
                        interactive=False,
                        elem_classes=["glass-panel"],
                    )

        shared_outputs = [
            chatbot,
            session_state,
            text_input,
            audio_input,
            transcript_box,
            todo_box,
            tool_log_box,
            status_box,
            capture_image,
            detection_image,
            eeg_result_box,
            eeg_reference_image,
        ]

        # Every interaction route returns the same shared output tuple so the
        # page stays synchronized regardless of whether input came from text,
        # audio, or EEG.
        send_text_btn.click(
            run_agent_stream,
            inputs=[text_input, chatbot, session_state],
            outputs=shared_outputs,
        )
        text_input.submit(
            run_agent_stream,
            inputs=[text_input, chatbot, session_state],
            outputs=shared_outputs,
        )
        transcribe_btn.click(
            transcribe_audio_to_text,
            inputs=[audio_input],
            outputs=[text_input, transcript_box, status_box],
        )
        audio_input.change(
            transcribe_audio_to_text,
            inputs=[audio_input],
            outputs=[text_input, transcript_box, status_box],
        )
        send_audio_btn.click(
            send_audio_stream,
            inputs=[audio_input, chatbot, session_state],
            outputs=shared_outputs,
        )
        send_eeg_btn.click(
            send_eeg_stream,
            inputs=[eeg_input, text_input, chatbot, session_state],
            outputs=shared_outputs,
        )
        clear_btn.click(
            clear_session,
            outputs=shared_outputs,
        )

    return demo


def parse_args() -> argparse.Namespace:
    """Parse CLI options for serving the Gradio app."""
    parser = argparse.ArgumentParser(description="Robot Gradio UI")
    parser.add_argument("--host", default="0.0.0.0", help="Gradio 监听地址")
    parser.add_argument("--port", type=int, default=7860, help="Gradio 端口")
    parser.add_argument("--share", action="store_true", help="启用 Gradio share 链接")
    return parser.parse_args()


def main() -> int:
    """Launch the Gradio server."""
    args = parse_args()
    demo = build_demo()
    demo.queue()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=THEME,
        css=CUSTOM_CSS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
