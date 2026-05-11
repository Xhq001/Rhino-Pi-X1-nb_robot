#!/usr/bin/env python3
"""test_asr 端侧语音转写工具。"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ASR_BIN = SCRIPT_DIR / "bin" / "test_asr"
DEFAULT_DEMO_WAV = SCRIPT_DIR.parent.parent / "aidvoice" / "asr" / "wav" / "zh_24s_16k.wav"

PLACEHOLDER_RESULTS = {"", ".", "。"}


def _ensure_file(path: Path | str, desc: str) -> Path:
    """Resolve a filesystem path and fail with a readable description when missing."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{desc}不存在: {resolved}")
    return resolved


def probe_audio(audio_path: Path | str) -> dict[str, str]:
    """Inspect codec, sample rate, channels, and bit depth using `ffprobe`."""
    wav_path = _ensure_file(audio_path, "音频文件")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("未找到 ffprobe，无法探测音频格式")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,bits_per_sample",
        "-of",
        "default=noprint_wrappers=1",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)

    info: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key.strip()] = value.strip()
    return info


def is_test_asr_compatible(audio_path: Path | str) -> bool:
    """Return whether the audio already matches the ASR binary input contract."""
    info = probe_audio(audio_path)
    return (
        info.get("codec_name") == "pcm_s16le"
        and info.get("sample_rate") == "16000"
        and info.get("channels") == "1"
        and info.get("bits_per_sample") in {"16", "0"}
    )


def normalize_audio_for_asr(audio_path: Path | str, output_path: Path | str | None = None) -> Path:
    """Convert arbitrary audio to 16kHz mono PCM WAV for the local ASR binary."""
    source_path = _ensure_file(audio_path, "音频文件")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法转换音频格式")

    if output_path is None:
        fd, temp_path = tempfile.mkstemp(prefix="final_robot_asr_", suffix=".wav")
        os.close(fd)
        Path(temp_path).unlink(missing_ok=True)
        output_path = Path(temp_path)

    target_path = Path(output_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(target_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"音频格式转换失败: {result.stderr.strip() or result.stdout.strip()}")
    return target_path


def extract_asr_text(output: str) -> str:
    """Extract the marked ASR result from mixed stdout/stderr logs."""
    match = re.search(
        r"\[\[ASR_RESULT_BEGIN\]\]\s*(.*?)\s*\[\[ASR_RESULT_END\]\]",
        output,
        re.S,
    )
    if not match:
        raise RuntimeError(f"未提取到 ASR 结果: {output.strip()}")
    return match.group(1).strip()


def transcribe_with_test_asr(
    wav_path: Path | str,
    asr_bin: Path | str | None = None,
    normalize: bool = True,
    reject_placeholder: bool = False,
) -> str:
    """Run the local ASR binary and return the final recognized text."""
    asr_binary = _ensure_file(asr_bin or DEFAULT_ASR_BIN, "ASR 可执行文件")
    source_path = _ensure_file(wav_path, "音频文件")

    temp_path: Path | None = None
    candidate_path = source_path
    if normalize and not is_test_asr_compatible(source_path):
        # The bundled ASR binary accepts only 16kHz mono PCM WAV, so we convert
        # unsupported user recordings on the fly before inference.
        temp_path = normalize_audio_for_asr(source_path)
        candidate_path = temp_path

    try:
        result = subprocess.run(
            [str(asr_binary), "--wav_path", str(candidate_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        combined = f"{result.stdout}\n{result.stderr}"
        text = extract_asr_text(combined)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

    if reject_placeholder and text in PLACEHOLDER_RESULTS:
        raise RuntimeError(
            "ASR 已执行，但结果为空或仅为占位符。请检查录音时长、音量，或确认麦克风输入是否正常。"
        )
    return text


def run_demo(asr_bin: Path | str | None = None, wav_path: Path | str | None = None) -> str:
    """Convenience helper for manually checking the ASR pipeline."""
    text = transcribe_with_test_asr(
        wav_path=wav_path or DEFAULT_DEMO_WAV,
        asr_bin=asr_bin or DEFAULT_ASR_BIN,
        normalize=True,
    )
    print("识别文本:", text)
    return text


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone CLI parser for the ASR helper script."""
    parser = argparse.ArgumentParser(description="test_asr 端侧语音转写")
    parser.add_argument("--wav-path", default=str(DEFAULT_DEMO_WAV), help="待转写音频路径")
    parser.add_argument("--asr-bin", default=str(DEFAULT_ASR_BIN), help="test_asr 可执行文件路径")
    parser.add_argument(
        "--reject-placeholder",
        action="store_true",
        help="当结果为 '.' 或空字符串时返回错误",
    )
    return parser


def main() -> int:
    """CLI entrypoint used for standalone ASR debugging."""
    args = build_parser().parse_args()
    try:
        text = transcribe_with_test_asr(
            wav_path=Path(args.wav_path),
            asr_bin=Path(args.asr_bin),
            normalize=True,
            reject_placeholder=args.reject_placeholder,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"语音转写失败: {exc}")
        return 1

    print("识别文本:", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
