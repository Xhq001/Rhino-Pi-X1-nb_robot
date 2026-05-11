"""Smoke test that compares ONNX and QNN retrieval top-1 outputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .infer_onnx import ONNXInference
    from .infer_qnn import QNNInference
except ImportError:
    from infer_onnx import ONNXInference
    from infer_qnn import QNNInference

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EEG_FILE = MODULE_ROOT / "assets" / "eeg_samples" / "orange.npy"


def run_test(eeg_file: str | os.PathLike[str] = DEFAULT_EEG_FILE, topk: int = 5):
    """Run both backends on the same EEG file and summarize whether they agree."""
    eeg_path = Path(eeg_file)

    onnx_engine = ONNXInference(topk=topk)
    onnx_final, onnx_pred, onnx_json = onnx_engine.infer_final(
        eeg_file=str(eeg_path),
        output_name="demo-onnx",
    )

    qnn_engine = QNNInference(topk=topk)
    qnn_final, qnn_pred, qnn_json = qnn_engine.infer_final(
        eeg_file=str(eeg_path),
        output_name="demo-qnn",
    )

    final_result = {
        "eeg_file": str(eeg_path.resolve()),
        "onnx_final": onnx_final,
        "qnn_final": qnn_final,
        "top1_consistent": (
            onnx_final["category_id"] == qnn_final["category_id"]
            and onnx_final["category_name"] == qnn_final["category_name"]
        ),
        "onnx_json": onnx_json,
        "qnn_json": qnn_json,
        "onnx_num_queries": int(onnx_pred["num_queries"]),
        "qnn_num_queries": int(qnn_pred["num_queries"]),
    }
    return final_result


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the ONNX/QNN parity smoke test."""
    parser = argparse.ArgumentParser(description="Compare ONNX and QNN EEG retrieval top-1 outputs.")
    parser.add_argument("--eeg-file", default=str(DEFAULT_EEG_FILE), help="Path to the EEG .npy file to test.")
    parser.add_argument("--topk", type=int, default=5, help="How many retrieval candidates to keep.")
    return parser


def main():
    """CLI entrypoint for the ONNX/QNN parity smoke test."""
    args = build_parser().parse_args()
    result = run_test(eeg_file=args.eeg_file, topk=args.topk)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
