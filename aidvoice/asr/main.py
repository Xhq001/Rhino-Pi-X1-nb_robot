"""Minimal Python driver for validating the local `test_asr` binary."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ASR_BIN = SCRIPT_DIR / "build" / "test_asr"
DEFAULT_WAV = SCRIPT_DIR / "wav" / "zh_15s_16k.wav"


def extract_asr_text(output: str) -> str | None:
    """Extract the marked ASR result from merged stdout/stderr logs."""
    match = re.search(
        r"\[\[ASR_RESULT_BEGIN\]\]\s*(.*?)\s*\[\[ASR_RESULT_END\]\]",
        output,
        re.S,
    )
    if match:
        return match.group(1).strip()
    return None


def run_demo(asr_bin: Path, wav_path: Path) -> int:
    """Run the local ASR binary and print the recognized text."""
    cmd = [str(asr_bin), "--wav_path", str(wav_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    combined = result.stdout + "\n" + result.stderr
    asr_text = extract_asr_text(combined)
    if asr_text is not None:
        print("识别文本:", asr_text)
        return 0

    print("没有提取到识别结果")
    print("returncode:", result.returncode)
    print("stdout:", result.stdout)
    print("stderr:", result.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone CLI parser for the local ASR demo."""
    parser = argparse.ArgumentParser(description="运行本地 test_asr demo")
    parser.add_argument("--asr-bin", default=str(DEFAULT_ASR_BIN), help="test_asr 可执行文件路径")
    parser.add_argument("--wav-path", default=str(DEFAULT_WAV), help="待识别音频路径")
    return parser


def main() -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args()
    asr_bin = Path(args.asr_bin).expanduser().resolve()
    wav_path = Path(args.wav_path).expanduser().resolve()

    if not asr_bin.exists():
        print(f"ASR 可执行文件不存在: {asr_bin}")
        return 1
    if not wav_path.exists():
        print(f"音频文件不存在: {wav_path}")
        return 1

    return run_demo(asr_bin=asr_bin, wav_path=wav_path)


if __name__ == "__main__":
    raise SystemExit(main())
