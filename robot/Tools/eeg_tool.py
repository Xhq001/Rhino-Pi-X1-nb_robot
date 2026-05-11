"""EEG retrieval tool that bridges the agent to the NB QNN inference stack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registry import ToolDefinition, ToolExecutionContext, ToolRegistry

_INFERENCE_CACHE: dict[tuple[Any, ...], Any] = {}


def _project_root(context: ToolExecutionContext) -> Path:
    """Return the resolved project root for the current tool call."""
    return context.project_root.resolve()


def _nb_root(context: ToolExecutionContext) -> Path:
    """Return the root directory of the EEG retrieval package."""
    return _project_root(context) / "Package" / "NB"


def _resolve_path(context: ToolExecutionContext, raw_path: str) -> Path:
    """Resolve user-provided file paths relative to the active workdir."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (context.workdir / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"EEG 文件不存在: {path}")
    return path


def _configure_infer_qnn_module(context: ToolExecutionContext):
    """Patch NB script globals so the shared inference code uses repo-local paths."""
    from Package.NB.scripts import infer_qnn

    nb_root = _nb_root(context)
    # The original NB scripts are also runnable as standalone demos, so the tool
    # layer rewires their module-level paths to the current repository layout.
    infer_qnn.RUN_DIR = str(nb_root / "models")
    infer_qnn.IMAGE_FEATURE_DIR = str(nb_root / "assets" / "image_features")
    infer_qnn.TEST_IMAGES_DIR = str(nb_root / "assets" / "test_images")
    infer_qnn.OUTPUT_DIR = str(nb_root / "outputs" / "qnn" / "history")
    infer_qnn.CACHE_DIR = str(nb_root / "cache" / "qnn" / "current")
    return infer_qnn


def _normalize_vision_label(category_name: str) -> str | None:
    """Map EEG category names to labels accepted by the vision tool when possible."""
    from .vision_tool import _normalized_label

    normalized = _normalized_label(category_name)
    if not normalized:
        return None
    return str(normalized)


def _tool_output_dir(context: ToolExecutionContext) -> Path:
    """Return the artifact directory used to save the latest EEG result."""
    path = _project_root(context) / "artifacts" / "eeg"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_engine(
    *,
    context: ToolExecutionContext,
    subject_id: int,
    topk: int,
    accelerate_type: str,
    is_quantify_model: int,
    invoke_nums: int,
    eeg_qnn: str | None,
    image_qnn: str | None,
):
    """Create or reuse a cached QNN inference engine for the requested settings."""
    infer_qnn = _configure_infer_qnn_module(context)
    nb_root = _nb_root(context)
    run_dir = str(nb_root / "models")
    eeg_qnn_path = "" if not eeg_qnn else str(_resolve_path(context, eeg_qnn))
    image_qnn_path = "" if not image_qnn else str(_resolve_path(context, image_qnn))

    cache_key = (
        run_dir,
        eeg_qnn_path,
        image_qnn_path,
        int(subject_id),
        int(topk),
        str(accelerate_type).lower(),
        int(is_quantify_model),
        int(invoke_nums),
    )
    # Building the QNN engines is expensive, so identical requests reuse the
    # same backend instance for the lifetime of the process.
    engine = _INFERENCE_CACHE.get(cache_key)
    if engine is None:
        engine = infer_qnn.QNNInference(
            subject_id=int(subject_id),
            topk=int(topk),
            run_dir=run_dir,
            eeg_qnn=eeg_qnn_path,
            image_qnn=image_qnn_path,
            accelerate_type=str(accelerate_type).lower(),
            is_quantify_model=int(is_quantify_model),
            invoke_nums=int(invoke_nums),
            force_rebuild_cache=False,
        )
        _INFERENCE_CACHE[cache_key] = engine
    return engine


def _eeg_target_inference(
    *,
    context: ToolExecutionContext,
    eeg_file: str,
    subject_id: int = 6,
    topk: int = 5,
    accelerate_type: str = "dsp",
    is_quantify_model: int = 0,
    invoke_nums: int = 1,
    output_name: str = "gradio-eeg-qnn",
    eeg_qnn: str | None = None,
    image_qnn: str | None = None,
) -> str:
    """Run EEG retrieval and serialize a UI-friendly summary payload."""
    resolved_eeg = _resolve_path(context, eeg_file)
    engine = _get_engine(
        context=context,
        subject_id=int(subject_id),
        topk=int(topk),
        accelerate_type=str(accelerate_type),
        is_quantify_model=int(is_quantify_model),
        invoke_nums=int(invoke_nums),
        eeg_qnn=eeg_qnn,
        image_qnn=image_qnn,
    )
    final_result, prediction, json_path = engine.infer_final(
        eeg_file=str(resolved_eeg),
        output_name=output_name,
        topk=int(topk),
        query_index=0,
    )

    vision_target_label = _normalize_vision_label(final_result["category_name"])
    topk_items = []
    for item in prediction.get("results", [{}])[0].get("topk", []):
        image_path = Path(item["image_path"])
        if not image_path.is_absolute():
            # NB outputs store relative image paths; resolve them so the UI can
            # display the matched reference image directly.
            image_path = (_nb_root(context) / image_path).resolve()
        topk_items.append(
            {
                "rank": int(item["rank"]),
                "score": round(float(item["score"]), 6),
                "category_id": int(item["category_id"]),
                "category_name": item["category_name"],
                "image_path": str(image_path),
            }
        )

    reference_image = Path(final_result["image_path"])
    if not reference_image.is_absolute():
        reference_image = (_nb_root(context) / reference_image).resolve()

    prediction_artifact = _tool_output_dir(context) / "last_prediction.json"
    prediction_artifact.write_text(json.dumps(prediction, ensure_ascii=False, indent=2))

    payload = {
        "backend": final_result["backend"],
        "eeg_file": str(resolved_eeg),
        "prediction_json_path": str(Path(json_path).resolve()),
        "prediction_artifact_path": str(prediction_artifact),
        "query_index": int(final_result["query_index"]),
        "category_id": int(final_result["category_id"]),
        "category_name": final_result["category_name"],
        "vision_target_label": vision_target_label,
        "score": round(float(final_result["score"]), 6),
        "reference_image_path": str(reference_image),
        "topk": topk_items,
        "notes": [
            "category_name 是脑电视觉匹配得到的目标类别",
            "vision_target_label 会尽量映射到视觉检测 tool 可用的标签；如果为 null，说明未找到可靠映射",
            "当前机械臂 demo 仅支持移动到抓取位姿，不包含独立夹爪开合协议",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def register_eeg_tool(registry: ToolRegistry) -> None:
    """Register the EEG retrieval tool for agent use."""
    registry.register(
        ToolDefinition(
            name="eeg_target_inference",
            description=(
                "Run EEG QNN retrieval on a .npy EEG file and return the inferred target category, "
                "reference image, score, and top-k matches."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "eeg_file": {
                        "type": "string",
                        "description": "Path to an EEG .npy file.",
                    },
                    "subject_id": {
                        "type": "integer",
                        "description": "EEG subject id. Defaults to 6.",
                    },
                    "topk": {
                        "type": "integer",
                        "description": "How many retrieval candidates to return. Defaults to 5.",
                    },
                    "accelerate_type": {
                        "type": "string",
                        "description": "QNN backend accelerate type: dsp, gpu, or cpu.",
                    },
                    "is_quantify_model": {
                        "type": "integer",
                        "description": "Whether the model is quantized. Defaults to 0.",
                    },
                    "invoke_nums": {
                        "type": "integer",
                        "description": "How many QNN invokes to run per sample. Defaults to 1.",
                    },
                    "output_name": {
                        "type": "string",
                        "description": "Optional output folder name under Package/NB/outputs/qnn/history.",
                    },
                    "eeg_qnn": {
                        "type": "string",
                        "description": "Optional override path for the EEG QNN model.",
                    },
                    "image_qnn": {
                        "type": "string",
                        "description": "Optional override path for the image QNN model.",
                    },
                },
                "required": ["eeg_file"],
            },
            handler=_eeg_target_inference,
        )
    )
