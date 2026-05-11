#具体模型文件参考 https://github.com/LinJiang8/SAMGA

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from module.eeg_encoder.model import EEGProject
from module.projector import ProjectorLinear, ShareEncoder


DEFAULT_RUN_DIR = "./results/things_eeg/intra-subjects-EEGProject/20260404-165527-sub-06"


class EEGEmbedModel(nn.Module):
    """EEG [B, C, T] -> embedding [B, D]."""

    def __init__(self, input_channels: int, sample_points: int, eeg_feature_dim: int, feature_dim: int):
        super().__init__()
        self.eeg_encoder = EEGProject(
            feature_dim=eeg_feature_dim,
            eeg_sample_points=sample_points,
            channels_num=input_channels,
        )
        self.eeg_projector = ProjectorLinear(eeg_feature_dim, feature_dim)
        self.share_encoder = ShareEncoder(feature_dim, feature_dim)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        x = self.eeg_encoder(eeg)
        x = self.eeg_projector(x)
        x = self.share_encoder(x)
        return x


class ImageEmbedModel(nn.Module):
    """Image multilevel feature [B, K, Fin] -> embedding [B, D], router weights fixed by subject_id."""

    def __init__(
        self,
        num_layers: int,
        image_input_dim: int,
        image_mid_dim: int,
        feature_dim: int,
        layer_weights: torch.Tensor,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.img_pre_projector = ProjectorLinear(image_input_dim, image_mid_dim)
        self.img_projectors = nn.ModuleList(
            [ProjectorLinear(image_mid_dim, feature_dim) for _ in range(self.num_layers)]
        )
        self.share_encoder = ShareEncoder(feature_dim, feature_dim)
        self.register_buffer("layer_weights", layer_weights.float().view(1, self.num_layers, 1))

    def forward(self, image_feat: torch.Tensor) -> torch.Tensor:
        projected = []
        for i in range(self.num_layers):
            x = self.img_pre_projector(image_feat[:, i, :])
            x = self.img_projectors[i](x)
            projected.append(x)
        projected = torch.stack(projected, dim=1)  # [B, K, D]
        mixed = torch.sum(projected * self.layer_weights, dim=1)
        return self.share_encoder(mixed)


def resolve_checkpoint(checkpoint: str, run_dir: str) -> str:
    if checkpoint:
        ckpt = os.path.abspath(checkpoint)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return ckpt

    run_dir = os.path.abspath(run_dir)
    for name in ("checkpoint_test_best.pth", "checkpoint_last.pth"):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No checkpoint found under: {run_dir}")


def infer_dims_from_state(state: dict) -> dict:
    # EEG
    eeg_in_flat = int(state["model_state_dict"]["model.0.weight"].shape[1])
    eeg_feature_dim = int(state["model_state_dict"]["model.0.weight"].shape[0])

    # EEG projector / shared
    feature_dim = int(state["eeg_projector_state_dict"]["linear.weight"].shape[0])

    # Image
    image_mid_dim = int(state["img_pre_projector_state_dict"]["linear.weight"].shape[0])
    image_input_dim = int(state["img_pre_projector_state_dict"]["linear.weight"].shape[1])

    layer_ids = list(state.get("layer_ids", [20, 24, 28, 32, 36]))
    num_layers = len(layer_ids)

    return {
        "eeg_in_flat": eeg_in_flat,
        "eeg_feature_dim": eeg_feature_dim,
        "feature_dim": feature_dim,
        "image_mid_dim": image_mid_dim,
        "image_input_dim": image_input_dim,
        "layer_ids": layer_ids,
        "num_layers": num_layers,
    }


def build_eeg_model_from_state(
    state: dict,
    input_channels: int,
    sample_points: int,
    device: str,
) -> nn.Module:
    dims = infer_dims_from_state(state)
    expected_flat = input_channels * sample_points
    if expected_flat != dims["eeg_in_flat"]:
        raise RuntimeError(
            f"EEG input mismatch: channels*points={expected_flat}, checkpoint expects {dims['eeg_in_flat']}"
        )

    model = EEGEmbedModel(
        input_channels=input_channels,
        sample_points=sample_points,
        eeg_feature_dim=dims["eeg_feature_dim"],
        feature_dim=dims["feature_dim"],
    )
    model.eeg_encoder.load_state_dict(state["model_state_dict"], strict=True)
    model.eeg_projector.load_state_dict(state["eeg_projector_state_dict"], strict=True)
    model.share_encoder.load_state_dict(state["share_enc_state_dict"], strict=True)
    model.eval()
    return model.to(device), dims


def compute_layer_weights(state: dict, subject_id: int, temperature: float = 1.0) -> torch.Tensor:
    router_state = state["layer_router_state_dict"]
    global_logits = router_state["global_logits"].float()
    subject_bias = router_state["subject_bias.weight"].float()

    if 0 <= subject_id < subject_bias.shape[0]:
        logits = global_logits + subject_bias[subject_id]
    else:
        logits = global_logits

    return torch.softmax(logits / float(temperature), dim=-1)


def build_image_model_from_state(
    state: dict,
    subject_id: int,
    device: str,
    router_temperature: float,
) -> tuple[nn.Module, dict]:
    dims = infer_dims_from_state(state)
    layer_weights = compute_layer_weights(state, subject_id, temperature=router_temperature)
    if layer_weights.numel() != dims["num_layers"]:
        raise RuntimeError(
            f"Router layer count mismatch: weights={layer_weights.numel()}, layers={dims['num_layers']}"
        )

    model = ImageEmbedModel(
        num_layers=dims["num_layers"],
        image_input_dim=dims["image_input_dim"],
        image_mid_dim=dims["image_mid_dim"],
        feature_dim=dims["feature_dim"],
        layer_weights=layer_weights,
    )
    model.img_pre_projector.load_state_dict(state["img_pre_projector_state_dict"], strict=True)
    model.img_projectors.load_state_dict(state["img_projectors_state_dict"], strict=True)
    model.share_encoder.load_state_dict(state["share_enc_state_dict"], strict=True)
    model.eval()
    return model.to(device), dims


def export_model_to_onnx(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_onnx: str,
    input_name: str,
    output_name: str = "embedding",
    opset: int = 12,
):
    os.makedirs(os.path.dirname(os.path.abspath(output_onnx)), exist_ok=True)
    export_kwargs = dict(
        model=model,
        args=dummy_input,
        f=output_onnx,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
    )

    # Prefer legacy exporter for environments without onnxscript.
    try:
        torch.onnx.export(dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(**export_kwargs)


def verify_onnx(
    onnx_path: str,
    model: nn.Module,
    input_name: str,
    input_shape: tuple[int, ...],
    output_name: str = "embedding",
):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[verify] skip: onnxruntime not installed")
        return

    x = np.random.randn(*input_shape).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x).to(next(model.parameters()).device)).cpu().numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = session.run([output_name], {input_name: x})[0]

    max_abs = float(np.max(np.abs(torch_out - onnx_out)))
    mean_abs = float(np.mean(np.abs(torch_out - onnx_out)))
    print(f"[verify] {os.path.basename(onnx_path)} max_abs_diff={max_abs:.6e}, mean_abs_diff={mean_abs:.6e}")


def check_export_dependencies():
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: onnx. Please install first, e.g. `pip install onnx`."
        ) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export checkpoint to two ONNX files: EEG embedding model + image embedding model."
    )
    parser.add_argument("--checkpoint", type=str, default="", help="Explicit .pth path. Empty = auto from run_dir")
    parser.add_argument("--run_dir", type=str, default=DEFAULT_RUN_DIR, help="Run dir used for checkpoint/output default")

    parser.add_argument("--output_eeg_onnx", type=str, default="", help="EEG ONNX path")
    parser.add_argument("--output_image_onnx", type=str, default="", help="Image ONNX path")

    parser.add_argument("--subject_id", type=int, default=6, help="Subject id for fixed image router weights")
    parser.add_argument("--router_temperature", type=float, default=1.0, help="Router temperature for layer weights")

    parser.add_argument("--input_channels", type=int, default=17, help="EEG input channels")
    parser.add_argument("--sample_points", type=int, default=250, help="EEG sample points")
    parser.add_argument("--batch_size", type=int, default=1, help="Dummy batch for export and verify")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    parser.add_argument("--verify", action="store_true", help="Verify ONNX output with onnxruntime")
    return parser.parse_args()


def main():
    args = parse_args()
    check_export_dependencies()

    ckpt_path = resolve_checkpoint(args.checkpoint, args.run_dir)
    state = torch.load(ckpt_path, map_location="cpu")

    run_dir_abs = os.path.abspath(args.run_dir)
    output_eeg_onnx = args.output_eeg_onnx or os.path.join(run_dir_abs, "eeg_embed.onnx")
    output_image_onnx = args.output_image_onnx or os.path.join(
        run_dir_abs, f"image_embed_sub-{args.subject_id:02d}.onnx"
    )

    eeg_model, dims = build_eeg_model_from_state(
        state=state,
        input_channels=args.input_channels,
        sample_points=args.sample_points,
        device=args.device,
    )
    eeg_dummy = torch.randn(
        args.batch_size,
        args.input_channels,
        args.sample_points,
        dtype=torch.float32,
        device=args.device,
    )
    export_model_to_onnx(
        model=eeg_model,
        dummy_input=eeg_dummy,
        output_onnx=output_eeg_onnx,
        input_name="eeg",
        output_name="embedding",
        opset=args.opset,
    )

    image_model, dims2 = build_image_model_from_state(
        state=state,
        subject_id=args.subject_id,
        device=args.device,
        router_temperature=args.router_temperature,
    )
    image_dummy = torch.randn(
        args.batch_size,
        dims2["num_layers"],
        dims2["image_input_dim"],
        dtype=torch.float32,
        device=args.device,
    )
    export_model_to_onnx(
        model=image_model,
        dummy_input=image_dummy,
        output_onnx=output_image_onnx,
        input_name="image_feat",
        output_name="embedding",
        opset=args.opset,
    )

    print("=== ONNX Export Finished ===")
    print(f"Checkpoint: {os.path.abspath(ckpt_path)}")
    print(f"EEG ONNX  : {os.path.abspath(output_eeg_onnx)}")
    print(f"Image ONNX: {os.path.abspath(output_image_onnx)}")
    print(f"EEG input : [batch, {args.input_channels}, {args.sample_points}]")
    print(f"Image input: [batch, {dims2['num_layers']}, {dims2['image_input_dim']}]")
    print(f"Embedding output: [batch, {dims['feature_dim']}]")

    if args.verify:
        verify_onnx(
            onnx_path=output_eeg_onnx,
            model=eeg_model,
            input_name="eeg",
            input_shape=(args.batch_size, args.input_channels, args.sample_points),
            output_name="embedding",
        )
        verify_onnx(
            onnx_path=output_image_onnx,
            model=image_model,
            input_name="image_feat",
            input_shape=(args.batch_size, dims2["num_layers"], dims2["image_input_dim"]),
            output_name="embedding",
        )


if __name__ == "__main__":
    main()
