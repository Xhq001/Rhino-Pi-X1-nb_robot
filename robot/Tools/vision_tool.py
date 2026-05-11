"""Vision tools for camera capture, YOLO detection, and camera-to-arm projection."""

from __future__ import annotations

import json
import math
import os
from glob import glob
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from .registry import ToolDefinition, ToolExecutionContext, ToolRegistry

_RUNTIME_CACHE: dict[tuple[str, str], "Yolo26Runtime"] = {}
_YOLO26_DEMO = None

LABEL_ALIASES = {
    "人": "person",
    "自行车": "bicycle",
    "汽车": "car",
    "摩托车": "motorbike",
    "公交车": "bus",
    "卡车": "truck",
    "船": "boat",
    "长椅": "bench",
    "鸟": "bird",
    "猫": "cat",
    "猫咪": "cat",
    "小猫": "cat",
    "狗": "dog",
    "狗狗": "dog",
    "小狗": "dog",
    "马": "horse",
    "羊": "sheep",
    "牛": "cow",
    "瓶子": "bottle",
    "杯子": "cup",
    "碗": "bowl",
    "香蕉": "banana",
    "苹果": "apple",
    "橙子": "orange",
    "椅子": "chair",
    "沙发": "sofa",
    "盆栽": "pottedplant",
    "床": "bed",
    "电视": "tvmonitor",
    "笔记本": "laptop",
    "鼠标": "mouse",
    "键盘": "keyboard",
    "手机": "cell phone",
    "书": "book",
    "时钟": "clock",
    "花瓶": "vase",
    "剪刀": "scissors",
    "泰迪熊": "teddy bear",
    "牙刷": "toothbrush",
    "couch": "sofa",
    "tv": "tvmonitor",
    "plant": "pottedplant",
    "potted plant": "pottedplant",
    "motorcycle": "motorbike",
    "motorbike": "motorbike",
}


def _env_first(*names: str, default: str | None = None) -> str | None:
    """Return the first non-empty environment value from a list of aliases."""
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
    return default


@dataclass(slots=True)
class PlanarCalibration:
    """Legacy planar calibration parameters kept for backward-compatible outputs."""

    pixel_origin_x: float
    pixel_origin_y: float
    world_origin_x_mm: float
    world_origin_y_mm: float
    mm_per_pixel_x: float
    mm_per_pixel_y: float
    target_z_mm: float
    default_rotation_rad: float
    calibrated: bool
    missing_keys: list[str]


@dataclass(slots=True)
class CameraExtrinsics:
    """Fixed transform from camera optical frame to arm base frame."""

    base_x_m: float
    base_y_m: float
    base_z_m: float
    default_rotation_rad: float

    def as_matrix(self) -> list[list[float]]:
        """Return the fixed homogeneous transform in 4x4 matrix form."""
        return [
            [0.0, 1.0, 0.0, round(self.base_x_m, 6)],
            [1.0, 0.0, 0.0, round(self.base_y_m, 6)],
            [0.0, 0.0, -1.0, round(self.base_z_m, 6)],
            [0.0, 0.0, 0.0, 1.0],
        ]


@dataclass(slots=True)
class FixedPlaneProjection:
    """Intrinsics and plane parameters used for pixel-to-3D projection."""

    target_z_mm: float
    plane_distance_m: float
    principal_x_px: float
    principal_y_px: float
    focal_x_px: float
    focal_y_px: float
    source: str


class Yolo26Runtime:
    """Thin runtime wrapper that combines QNN backbone inference and ONNX postprocess."""

    def __init__(self, target_model_path: Path, post_model_path: Path) -> None:
        """Load the detection and postprocess models once for repeated use."""
        yolo26_demo = _load_yolo26_demo()
        self.target_model_path = target_model_path
        self.post_model_path = post_model_path
        self.input_shape = (640, 640)
        self.demo = yolo26_demo
        self.qnn_model = yolo26_demo.qnn_yolo26(
            str(target_model_path),
            [[1, 640, 640, 3]],
            [[1, 4, 8400], [1, 80, 8400]],
        )
        self.onnx_model = yolo26_demo.onnx_yolov26(str(post_model_path))
        self.colors = yolo26_demo.Colors()

    def detect(
        self,
        image_bgr: Any,
        score_threshold: float,
        invoke_nums: int,
    ) -> tuple[list[dict[str, Any]], Any]:
        """Run detection and return structured boxes plus an annotated image."""
        yolo26_demo = self.demo
        image_shape = image_bgr.shape[:2]
        blob = yolo26_demo.preprocess(image_bgr, self.input_shape)
        qnn_output = self.qnn_model(blob, max(1, int(invoke_nums)))
        onnx_output = self.onnx_model(qnn_output)[0]
        boxes, scores, labels = yolo26_demo.postprocess(
            onnx_output,
            score_threshold,
            image_shape,
            self.input_shape,
        )

        detections = []
        rendered = image_bgr.copy()
        for label_id, score, box in zip(labels, scores, boxes):
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            label_name = yolo26_demo.classes[int(label_id)]
            detections.append(
                {
                    "label": label_name,
                    "score": round(float(score), 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "center_pixel": {"x": center_x, "y": center_y},
                    "size_pixel": {"width": x2 - x1, "height": y2 - y1},
                }
            )

            color = self.colors(int(label_id), True)
            cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            cv2.putText(
                rendered,
                f"{label_name}: {float(score):.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        return detections, rendered


def _project_root(context: ToolExecutionContext) -> Path:
    """Return the normalized project root."""
    return context.project_root.resolve()


def _artifacts_dir(context: ToolExecutionContext) -> Path:
    """Return the base artifact directory for visual perception outputs."""
    path = _project_root(context) / "artifacts" / "vision"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _timestamp() -> str:
    """Return a filesystem-friendly timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _camera_source(camera_device: str | None, camera_index: int | None) -> str | int | None:
    """Resolve the requested camera source from tool args or environment variables."""
    if camera_device:
        return camera_device
    env_device = _env_first("CAMERA_DEVICE", "ROBOT_CAMERA_DEVICE", "CAMERA_PATH")
    if env_device:
        return env_device
    if camera_index is not None:
        return int(camera_index)
    env_index = _env_first("CAMERA_INDEX", "ROBOT_CAMERA_INDEX", "CAMERA_ID")
    if env_index is None:
        return None
    try:
        return int(str(env_index))
    except ValueError:
        return str(env_index)


def _camera_backend() -> int:
    """Resolve the preferred OpenCV backend from environment variables."""
    backend_name = (_env_first("CAMERA_BACKEND", "ROBOT_CAMERA_BACKEND", default="V4L2") or "V4L2").upper()
    return int(getattr(cv2, f"CAP_{backend_name}", cv2.CAP_ANY))


def _video_device_candidates() -> list[str | int]:
    """Build a candidate list when the caller did not pin a camera source."""
    candidates: list[str | int] = []
    for path in sorted(glob("/dev/video*"), key=lambda item: int(item.replace("/dev/video", ""))):
        candidates.append(path)
    candidates.extend([0, 1, 2, 3])
    deduped = []
    for item in candidates:
        if item not in deduped:
            deduped.append(item)
    return deduped


def _read_frame_from_source(source: str | int, width: int, height: int) -> tuple[bool, Any]:
    """Open one camera source, warm it up briefly, and return one frame."""
    backend = _camera_backend()
    capture = cv2.VideoCapture(source, backend)
    if not capture.isOpened():
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        return False, None

    if width > 0:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    warmup_frames = int(float(_env_first("CAMERA_WARMUP_FRAMES", default="8") or "8"))
    frame = None
    ok = False
    try:
        for _ in range(max(1, warmup_frames)):
            ok, frame = capture.read()
            if ok and frame is not None:
                break
        if not ok or frame is None:
            ok, frame = capture.read()
    finally:
        capture.release()
    return bool(ok and frame is not None), frame


def _capture_from_camera(
    context: ToolExecutionContext,
    camera_device: str | None,
    camera_index: int | None,
) -> tuple[Path, str | int]:
    """Capture an image from the requested or auto-detected camera source."""
    requested_source = _camera_source(camera_device, camera_index)
    width = int(float(_env_first("CAMERA_FRAME_WIDTH", "CAMERA_WIDTH", default="0") or "0"))
    height = int(float(_env_first("CAMERA_FRAME_HEIGHT", "CAMERA_HEIGHT", default="0") or "0"))
    if requested_source is not None:
        ok, frame = _read_frame_from_source(requested_source, width, height)
        if not ok:
            raise RuntimeError(f"无法打开摄像头或读取画面: {requested_source}")
        source = requested_source
    else:
        frame = None
        source = None
        tried_sources = []
        for candidate in _video_device_candidates():
            tried_sources.append(candidate)
            ok, candidate_frame = _read_frame_from_source(candidate, width, height)
            if ok:
                frame = candidate_frame
                source = candidate
                break
        if frame is None or source is None:
            raise RuntimeError(f"未找到可用摄像头，已尝试: {tried_sources}")

    capture_dir = _artifacts_dir(context) / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    image_path = capture_dir / f"capture_{_timestamp()}.jpg"
    cv2.imwrite(str(image_path), frame)
    return image_path, source


def _resolve_image_path(context: ToolExecutionContext, image_path: str | None) -> Path:
    """Resolve an existing image path or fall back to live camera capture."""
    if image_path:
        candidate = Path(image_path).expanduser()
        if not candidate.is_absolute():
            candidate = (context.workdir / candidate).resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"输入图像不存在: {candidate}")
        return candidate
    captured_image, _ = _capture_from_camera(context, camera_device=None, camera_index=None)
    return captured_image


def _normalized_label(value: str | None) -> str | None:
    """Normalize Chinese/English aliases to the detector's canonical labels."""
    if not value:
        return None
    raw = value.strip().lower()
    if not raw:
        return None
    if raw in LABEL_ALIASES:
        return LABEL_ALIASES[raw]
    for alias, label in LABEL_ALIASES.items():
        if alias in raw:
            return label
    yolo26_demo = _load_yolo26_demo()
    # Fall back to fuzzy matching against the detector label list so prompts
    # like "cellphone" and "cell phone" still converge on one canonical label.
    for label in yolo26_demo.classes:
        normalized = label.lower()
        if raw == normalized or raw.replace(" ", "") == normalized.replace(" ", ""):
            return label
        if raw in normalized:
            return label
    return raw


def _load_yolo26_demo():
    """Lazy-load the YOLO demo module so importing the tool stays lightweight."""
    global _YOLO26_DEMO
    if _YOLO26_DEMO is None:
        from Package.yolo26.python import run_test as yolo26_demo

        _YOLO26_DEMO = yolo26_demo
    return _YOLO26_DEMO


def _load_calibration() -> PlanarCalibration:
    """Load optional legacy planar calibration values from the environment."""
    required_keys = [
        "VISION_PIXEL_ORIGIN_X",
        "VISION_PIXEL_ORIGIN_Y",
        "VISION_WORLD_ORIGIN_X_MM",
        "VISION_WORLD_ORIGIN_Y_MM",
        "VISION_MM_PER_PIXEL_X",
        "VISION_MM_PER_PIXEL_Y",
        "VISION_TARGET_Z_MM",
    ]
    missing_keys = [key for key in required_keys if _env_first(key) is None]
    return PlanarCalibration(
        pixel_origin_x=float(_env_first("VISION_PIXEL_ORIGIN_X", default="0") or "0"),
        pixel_origin_y=float(_env_first("VISION_PIXEL_ORIGIN_Y", default="0") or "0"),
        world_origin_x_mm=float(_env_first("VISION_WORLD_ORIGIN_X_MM", default="0") or "0"),
        world_origin_y_mm=float(_env_first("VISION_WORLD_ORIGIN_Y_MM", default="0") or "0"),
        mm_per_pixel_x=float(_env_first("VISION_MM_PER_PIXEL_X", default="1") or "1"),
        mm_per_pixel_y=float(_env_first("VISION_MM_PER_PIXEL_Y", default="1") or "1"),
        target_z_mm=float(_env_first("VISION_TARGET_Z_MM", default="0") or "0"),
        default_rotation_rad=float(_env_first("ARM_DEFAULT_T", "VISION_DEFAULT_T", default="3.14") or "3.14"),
        calibrated=not missing_keys,
        missing_keys=missing_keys,
    )


def _load_camera_extrinsics() -> CameraExtrinsics:
    """Load the fixed camera pose relative to the arm base frame."""
    return CameraExtrinsics(
        base_x_m=float(_env_first("CAMERA_BASE_X_M", default="0.40") or "0.40"),
        base_y_m=float(_env_first("CAMERA_BASE_Y_M", default="0.00") or "0.00"),
        base_z_m=float(_env_first("CAMERA_BASE_Z_M", default="0.50") or "0.50"),
        default_rotation_rad=float(_env_first("ARM_DEFAULT_T", "VISION_DEFAULT_T", default="3.14") or "3.14"),
    )


def _camera_optical_to_arm_base(
    extrinsics: CameraExtrinsics,
    *,
    x_c: float,
    y_c: float,
    z_c: float,
) -> dict[str, float]:
    """Convert a point from camera optical frame to arm base frame."""
    # Camera optical frame:
    # +Xc right, +Yc down, +Zc forward along optical axis.
    # Arm base frame:
    # +X forward, +Y left, +Z up.
    x_b = extrinsics.base_x_m + y_c
    y_b = extrinsics.base_y_m + x_c
    z_b = extrinsics.base_z_m - z_c
    return {
        "x": round(float(x_b), 6),
        "y": round(float(y_b), 6),
        "z": round(float(z_b), 6),
    }


def _base_m_to_command_mm(
    base_point_m: dict[str, float],
    *,
    t_rad: float,
) -> dict[str, float]:
    """Convert a base-frame point in meters to the arm command format in millimeters."""
    return {
        "x": round(base_point_m["x"] * 1000.0, 3),
        "y": round(base_point_m["y"] * 1000.0, 3),
        "z": round(base_point_m["z"] * 1000.0, 3),
        "t": round(float(t_rad), 6),
    }


def _fov_to_focal_pixels(size_px: int, fov_deg: float) -> float:
    """Approximate focal length in pixels from image size and field of view."""
    if size_px <= 0:
        raise ValueError(f"无效图像尺寸: {size_px}")
    if not 0.0 < fov_deg < 179.0:
        raise ValueError(f"视场角必须在 0 到 179 度之间，当前为 {fov_deg}")
    return float(size_px) / (2.0 * math.tan(math.radians(fov_deg) / 2.0))


def _load_fixed_plane_projection(
    *,
    image_shape: tuple[int, ...],
    extrinsics: CameraExtrinsics,
    target_z_mm: float | None,
) -> FixedPlaneProjection:
    """Build the projection model used to cast pixels onto the target plane."""
    image_height, image_width = image_shape[:2]
    if target_z_mm is None:
        resolved_target_z_mm = float(_env_first("VISION_TARGET_Z_MM", default="100.0") or "100.0")
    else:
        resolved_target_z_mm = float(target_z_mm)
    plane_distance_m = extrinsics.base_z_m - (resolved_target_z_mm / 1000.0)
    if plane_distance_m <= 0:
        raise ValueError(
            f"固定抓取平面 z={resolved_target_z_mm}mm 高于或等于摄像头高度 {extrinsics.base_z_m * 1000.0:.1f}mm"
        )

    principal_x_default = (float(image_width) - 1.0) / 2.0
    principal_y_default = (float(image_height) - 1.0) / 2.0
    principal_x_px = float(
        _env_first("CAMERA_CX_PX", "CAMERA_PRINCIPAL_X_PX", default=str(principal_x_default))
        or str(principal_x_default)
    )
    principal_y_px = float(
        _env_first("CAMERA_CY_PX", "CAMERA_PRINCIPAL_Y_PX", default=str(principal_y_default))
        or str(principal_y_default)
    )

    focal_x_raw = _env_first("CAMERA_FX_PX", "CAMERA_FOCAL_X_PX")
    focal_y_raw = _env_first("CAMERA_FY_PX", "CAMERA_FOCAL_Y_PX")
    fov_x_raw = _env_first("CAMERA_FOV_X_DEG", "CAMERA_FOV_DEG")
    fov_y_raw = _env_first("CAMERA_FOV_Y_DEG", "CAMERA_FOV_DEG")

    projection_sources = []
    if focal_x_raw is not None:
        focal_x_px = float(focal_x_raw)
        projection_sources.append("fx_env")
    else:
        fov_x_deg = float("60.0" if fov_x_raw is None else fov_x_raw)
        focal_x_px = _fov_to_focal_pixels(image_width, fov_x_deg)
        projection_sources.append("fov_default" if fov_x_raw is None else "fov_x_env")

    if focal_y_raw is not None:
        focal_y_px = float(focal_y_raw)
        projection_sources.append("fy_env")
    else:
        fov_y_deg = float("60.0" if fov_y_raw is None else fov_y_raw)
        focal_y_px = _fov_to_focal_pixels(image_height, fov_y_deg)
        projection_sources.append("fov_default" if fov_y_raw is None else "fov_y_env")

    if focal_x_px <= 0 or focal_y_px <= 0:
        raise ValueError(f"相机焦距像素值必须大于 0，当前 fx={focal_x_px}, fy={focal_y_px}")

    return FixedPlaneProjection(
        target_z_mm=round(resolved_target_z_mm, 3),
        plane_distance_m=round(plane_distance_m, 6),
        principal_x_px=round(principal_x_px, 6),
        principal_y_px=round(principal_y_px, 6),
        focal_x_px=round(focal_x_px, 6),
        focal_y_px=round(focal_y_px, 6),
        source="+".join(projection_sources),
    )


def _pixel_to_camera_point_m(
    *,
    projection: FixedPlaneProjection,
    pixel_x: float,
    pixel_y: float,
) -> dict[str, float]:
    """Project one image pixel onto the fixed plane in camera optical coordinates."""
    x_c = (float(pixel_x) - projection.principal_x_px) * projection.plane_distance_m / projection.focal_x_px
    y_c = (float(pixel_y) - projection.principal_y_px) * projection.plane_distance_m / projection.focal_y_px
    return {
        "x": round(x_c, 6),
        "y": round(y_c, 6),
        "z": round(projection.plane_distance_m, 6),
    }


def _world_coordinates(calibration: PlanarCalibration, pixel_x: float, pixel_y: float) -> dict[str, float] | None:
    """Compute coordinates using the legacy planar calibration when available."""
    if not calibration.calibrated:
        return None
    world_x = calibration.world_origin_x_mm + (pixel_x - calibration.pixel_origin_x) * calibration.mm_per_pixel_x
    world_y = calibration.world_origin_y_mm + (pixel_y - calibration.pixel_origin_y) * calibration.mm_per_pixel_y
    return {
        "x": round(world_x, 3),
        "y": round(world_y, 3),
        "z": round(calibration.target_z_mm, 3),
        "t": round(calibration.default_rotation_rad, 6),
    }


def _camera_point_payload(
    *,
    extrinsics: CameraExtrinsics,
    camera_point_m: dict[str, Any] | None,
    t_rad: float | None = None,
) -> dict[str, Any] | None:
    """Convert an externally supplied camera-space point to arm-space payload fields."""
    if not isinstance(camera_point_m, dict):
        return None
    required_keys = ("x", "y", "z")
    if any(key not in camera_point_m for key in required_keys):
        missing = [key for key in required_keys if key not in camera_point_m]
        raise ValueError(f"camera_point_m 缺少字段: {missing}")

    optical_point = {
        "x": round(float(camera_point_m["x"]), 6),
        "y": round(float(camera_point_m["y"]), 6),
        "z": round(float(camera_point_m["z"]), 6),
    }
    base_point = _camera_optical_to_arm_base(
        extrinsics,
        x_c=optical_point["x"],
        y_c=optical_point["y"],
        z_c=optical_point["z"],
    )
    command_mm = _base_m_to_command_mm(
        base_point,
        t_rad=float(extrinsics.default_rotation_rad if t_rad is None else t_rad),
    )
    return {
        "camera_optical_point_m": optical_point,
        "arm_base_point_m": base_point,
        "arm_base_point_mm": {
            "x": command_mm["x"],
            "y": command_mm["y"],
            "z": command_mm["z"],
        },
        "recommended_arm_command": command_mm,
    }


def _pixel_projection_payload(
    *,
    extrinsics: CameraExtrinsics,
    projection: FixedPlaneProjection,
    pixel_x: float,
    pixel_y: float,
) -> dict[str, Any]:
    """Project one detection center pixel into camera and arm coordinate outputs."""
    pixel_point = {
        "x": int(round(float(pixel_x))),
        "y": int(round(float(pixel_y))),
    }
    camera_point = _pixel_to_camera_point_m(
        projection=projection,
        pixel_x=float(pixel_x),
        pixel_y=float(pixel_y),
    )
    payload = _camera_point_payload(
        extrinsics=extrinsics,
        camera_point_m=camera_point,
    )
    if payload is None:
        raise RuntimeError("无法根据像素坐标计算相机坐标")
    world_coordinate_mm = {
        "x": payload["arm_base_point_mm"]["x"],
        "y": payload["arm_base_point_mm"]["y"],
        "z": round(projection.target_z_mm, 3),
        "t": payload["recommended_arm_command"]["t"],
    }
    payload.update(
        {
            "image_point": pixel_point,
            "projection_source": projection.source,
            "target_plane_z_mm": round(projection.target_z_mm, 3),
            "world_coordinate_mm": world_coordinate_mm,
        }
    )
    return payload


def _get_runtime(context: ToolExecutionContext) -> Yolo26Runtime:
    """Return a cached YOLO runtime keyed by model path pair."""
    project_root = _project_root(context)
    target_model = Path(
        _env_first(
            "YOLO_TARGET_MODEL",
            "YOLO_MODEL_PATH",
            default=str(project_root / "Package" / "yolo26" / "models" / "cutoff_yolo26n_qcs8550_w8a8.qnn236.ctx.bin"),
        )
    ).expanduser()
    if not target_model.is_absolute():
        target_model = (project_root / target_model).resolve()

    post_model = Path(
        _env_first(
            "YOLO_POST_MODEL",
            "YOLO_POST_MODEL_PATH",
            default=str(project_root / "Package" / "yolo26" / "models" / "post_process.onnx"),
        )
    ).expanduser()
    if not post_model.is_absolute():
        post_model = (project_root / post_model).resolve()

    cache_key = (str(target_model), str(post_model))
    runtime = _RUNTIME_CACHE.get(cache_key)
    if runtime is None:
        # The detector models are large enough that loading them once per
        # request would dominate latency, so we cache them by model-path pair.
        runtime = Yolo26Runtime(target_model, post_model)
        _RUNTIME_CACHE[cache_key] = runtime
    return runtime


def _select_detection(
    detections: list[dict[str, Any]],
    target_label: str | None,
    require_target: bool,
) -> dict[str, Any] | None:
    """Pick the best detection, optionally constrained to a requested label."""
    if not detections:
        if require_target:
            raise RuntimeError("YOLO 未检测到任何目标")
        return None

    if not target_label:
        return max(detections, key=lambda item: item["score"])

    matches = [item for item in detections if item["label"] == target_label]
    if not matches:
        if require_target:
            detected_labels = sorted({item["label"] for item in detections})
            raise RuntimeError(f"未检测到目标 {target_label}。当前检测到: {detected_labels}")
        return None
    return max(matches, key=lambda item: item["score"])


def _vision_perception(
    *,
    context: ToolExecutionContext,
    target_label: str | None = None,
    image_path: str | None = None,
    camera_device: str | None = None,
    camera_index: int | None = None,
    score_threshold: float = 0.25,
    invoke_nums: int = 1,
    max_results: int = 10,
    require_target: bool = True,
    save_debug_image: bool = True,
    camera_point_m: dict[str, Any] | None = None,
    target_z_mm: float | None = 100.0,
) -> str:
    """Run camera capture, detection, and geometric projection in one tool call."""
    requested_label = _normalized_label(target_label)
    runtime = _get_runtime(context)
    used_camera_source = None

    if image_path:
        resolved_image = Path(image_path).expanduser()
        if not resolved_image.is_absolute():
            resolved_image = (context.workdir / resolved_image).resolve()
        if not resolved_image.exists():
            raise FileNotFoundError(f"输入图像不存在: {resolved_image}")
    else:
        resolved_image, used_camera_source = _capture_from_camera(context, camera_device, camera_index)

    image = cv2.imread(str(resolved_image))
    if image is None:
        raise RuntimeError(f"无法读取图像: {resolved_image}")

    detections, rendered = runtime.detect(
        image_bgr=image,
        score_threshold=float(score_threshold),
        invoke_nums=max(1, int(invoke_nums)),
    )

    calibration = _load_calibration()
    extrinsics = _load_camera_extrinsics()
    projection = _load_fixed_plane_projection(
        image_shape=image.shape,
        extrinsics=extrinsics,
        target_z_mm=target_z_mm,
    )
    # Optional external camera-space points use the same fixed extrinsic
    # transform as pixel-derived detections so both paths stay comparable.
    camera_point_info = _camera_point_payload(extrinsics=extrinsics, camera_point_m=camera_point_m)
    detections = sorted(detections, key=lambda item: item["score"], reverse=True)
    enriched = []
    for detection in detections:
        center = detection["center_pixel"]
        # Every detection is enriched with both camera-space and arm-space coordinates
        # so the agent can either explain the geometry or directly call `arm_move`.
        projected = _pixel_projection_payload(
            extrinsics=extrinsics,
            projection=projection,
            pixel_x=center["x"],
            pixel_y=center["y"],
        )
        legacy_planar_world = _world_coordinates(calibration, center["x"], center["y"])
        item = {
            **detection,
            "camera_coordinate_m": projected["camera_optical_point_m"],
            "arm_base_coordinate_m": projected["arm_base_point_m"],
            "arm_base_coordinate_mm": projected["arm_base_point_mm"],
            "world_coordinate_mm": projected["world_coordinate_mm"],
            "target_plane_z_mm": projected["target_plane_z_mm"],
            "projection_source": projected["projection_source"],
            "legacy_planar_world_coordinate_mm": legacy_planar_world,
        }
        item["recommended_arm_command"] = projected["recommended_arm_command"]
        if camera_point_info and requested_label and detection["label"] == requested_label:
            item["camera_transform"] = camera_point_info
        enriched.append(item)

    selected = _select_detection(enriched, requested_label, require_target)
    returned_detections = enriched[: max(1, int(max_results))]

    rendered_path = None
    if save_debug_image:
        result_dir = _artifacts_dir(context) / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        rendered_path = result_dir / f"detection_{_timestamp()}.jpg"
        cv2.imwrite(str(rendered_path), rendered)

    payload = {
        "image_path": str(resolved_image),
        "camera_source": used_camera_source,
        "rendered_image_path": str(rendered_path) if rendered_path else None,
        "target_label": requested_label,
        "selected_detection": selected,
        "detections": returned_detections,
        "fixed_plane_projection": {
            "target_plane_z_mm": projection.target_z_mm,
            "camera_height_m": extrinsics.base_z_m,
            "plane_distance_from_camera_m": projection.plane_distance_m,
            "principal_point_px": {
                "x": projection.principal_x_px,
                "y": projection.principal_y_px,
            },
            "focal_length_px": {
                "x": projection.focal_x_px,
                "y": projection.focal_y_px,
            },
            "source": projection.source,
            "pixel_to_camera_formula": {
                "Xc": "(u - cx) * Zc / fx",
                "Yc": "(v - cy) * Zc / fy",
                "Zc": f"{projection.plane_distance_m}",
            },
        },
        "camera_to_arm_transform": {
            "camera_position_in_arm_base_m": {
                "x": extrinsics.base_x_m,
                "y": extrinsics.base_y_m,
                "z": extrinsics.base_z_m,
            },
            "camera_optical_to_arm_base_formula": {
                "Xb": f"{extrinsics.base_x_m:.6f} + Yc",
                "Yb": f"{extrinsics.base_y_m:.6f} + Xc",
                "Zb": f"{extrinsics.base_z_m:.6f} - Zc",
            },
            "homogeneous_matrix": extrinsics.as_matrix(),
        },
        "camera_point_transform": camera_point_info,
        "calibration": {
            "configured": calibration.calibrated,
            "missing_keys": calibration.missing_keys,
            "pixel_origin": {
                "x": calibration.pixel_origin_x,
                "y": calibration.pixel_origin_y,
            },
            "world_origin_mm": {
                "x": calibration.world_origin_x_mm,
                "y": calibration.world_origin_y_mm,
                "z": calibration.target_z_mm,
            },
            "mm_per_pixel": {
                "x": calibration.mm_per_pixel_x,
                "y": calibration.mm_per_pixel_y,
            },
        },
        "notes": [
            "selected_detection 使用最高置信度的目标",
            "world_coordinate_mm 现在直接基于检测框中心点、固定抓取平面和相机外参计算，默认固定 z=100mm",
            "camera_coordinate_m 是根据像素坐标投影得到的相机 optical frame 坐标",
            "camera_point_transform 是可选附加结果，用于把外部给定的 3D 相机点转换到机械臂基坐标",
            "如果没有配置相机内参，则会回退到默认 60 度视场角估算，坐标可用于联调但精度有限",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _camera_point_to_arm_base_tool(
    *,
    context: ToolExecutionContext,
    x_c: float,
    y_c: float,
    z_c: float,
    t: float | None = None,
) -> str:
    """Expose the fixed camera-to-arm transform as a standalone conversion tool."""
    extrinsics = _load_camera_extrinsics()
    base_point = _camera_optical_to_arm_base(
        extrinsics,
        x_c=float(x_c),
        y_c=float(y_c),
        z_c=float(z_c),
    )
    command_mm = _base_m_to_command_mm(
        base_point,
        t_rad=float(extrinsics.default_rotation_rad if t is None else t),
    )
    payload = {
        "camera_optical_point_m": {
            "x": round(float(x_c), 6),
            "y": round(float(y_c), 6),
            "z": round(float(z_c), 6),
        },
        "arm_base_point_m": base_point,
        "arm_base_point_mm": {
            "x": command_mm["x"],
            "y": command_mm["y"],
            "z": command_mm["z"],
        },
        "recommended_arm_command": command_mm,
        "camera_to_arm_transform": {
            "camera_position_in_arm_base_m": {
                "x": extrinsics.base_x_m,
                "y": extrinsics.base_y_m,
                "z": extrinsics.base_z_m,
            },
            "homogeneous_matrix": extrinsics.as_matrix(),
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def register_vision_tool(registry: ToolRegistry) -> None:
    """Register perception tools used by both text and EEG-driven workflows."""
    registry.register(
        ToolDefinition(
            name="vision_perception",
            description=(
                "Capture an image from the configured camera or use an existing image, "
                "run YOLO26 detection, and return structured detections with pixel coordinates. "
                "It projects each detection center onto a fixed target plane and returns real-world arm coordinates. "
                "The default target plane is z=100mm in the arm base frame. "
                "If you already have a 3D camera point, pass camera_point_m to attach the fixed camera-to-arm transform result."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "target_label": {
                        "type": "string",
                        "description": "Optional target object label in Chinese or English, for example 猫咪 or cat.",
                    },
                    "image_path": {
                        "type": "string",
                        "description": "Optional existing image path. If omitted, capture from camera.",
                    },
                    "camera_device": {
                        "type": "string",
                        "description": "Optional camera device override, for example /dev/video0.",
                    },
                    "camera_index": {
                        "type": "integer",
                        "description": "Optional camera index override.",
                    },
                    "score_threshold": {
                        "type": "number",
                        "description": "Detection confidence threshold.",
                    },
                    "invoke_nums": {
                        "type": "integer",
                        "description": "How many QNN invokes to run. Larger values are slower.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of detections returned.",
                    },
                    "require_target": {
                        "type": "boolean",
                        "description": "If true, fail when target_label is provided but not detected.",
                    },
                    "save_debug_image": {
                        "type": "boolean",
                        "description": "If true, save an annotated detection image.",
                    },
                    "camera_point_m": {
                        "type": "object",
                        "description": "Optional 3D point in camera optical frame meters, for example {x:0.02,y:0.10,z:0.45}.",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "z": {"type": "number"},
                        },
                    },
                    "target_z_mm": {
                        "type": "number",
                        "description": "Optional fixed target plane height in arm base frame millimeters. Defaults to 100.",
                    },
                },
            },
            handler=_vision_perception,
        )
    )
    registry.register(
        ToolDefinition(
            name="camera_point_to_arm_base",
            description=(
                "Convert a 3D point from camera optical frame meters to arm base frame, "
                "using the configured camera extrinsics from CAMERA_BASE_X_M/Y_M/Z_M."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "x_c": {
                        "type": "number",
                        "description": "Camera optical frame Xc in meters, positive to image right.",
                    },
                    "y_c": {
                        "type": "number",
                        "description": "Camera optical frame Yc in meters, positive downward in image.",
                    },
                    "z_c": {
                        "type": "number",
                        "description": "Camera optical frame Zc in meters, positive along optical axis.",
                    },
                    "t": {
                        "type": "number",
                        "description": "Optional end effector rotation in radians.",
                    },
                },
                "required": ["x_c", "y_c", "z_c"],
            },
            handler=_camera_point_to_arm_base_tool,
        )
    )
