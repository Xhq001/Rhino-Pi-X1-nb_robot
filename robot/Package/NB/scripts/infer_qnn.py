"""QNN-based EEG-to-image retrieval pipeline used on the target device."""

import argparse
import glob
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import aidlite
except Exception as exc:
    raise RuntimeError("aidlite 未安装，无法执行 QNN 推理") from exc


MODULE_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = str(MODULE_ROOT / "models")
IMAGE_FEATURE_DIR = str(MODULE_ROOT / "assets" / "image_features")
TEST_IMAGES_DIR = str(MODULE_ROOT / "assets" / "test_images")
OUTPUT_DIR = str(MODULE_ROOT / "outputs" / "qnn" / "history")
CACHE_DIR = str(MODULE_ROOT / "cache" / "qnn" / "current")
CACHE_VERSION = "v2_transposed_input"

LAYER_IDS = [20, 24, 28, 32, 36]
TIME_WINDOW = (0, 250)
EEG_SAMPLE_POINTS = TIME_WINDOW[1] - TIME_WINDOW[0]
INPUT_CHANNELS = 63
MODEL_CHANNELS = 17
SELECTED_INDEX = list(range(46, 63))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    """List supported image files in one category folder."""
    files = []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS:
            files.append(p)
    return files


def parse_category(folder_name, fallback_idx):
    """Split `00001_cat` style folder names into numeric id and human label."""
    parts = folder_name.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return int(parts[0]), parts[1]
    return fallback_idx + 1, folder_name


def load_gallery_raw(layer_ids):
    """Load and stack multi-layer image features into one gallery tensor."""
    layer_arrays = []
    base_shape = None
    for lid in layer_ids:
        path = os.path.join(IMAGE_FEATURE_DIR, f"image_test_layer{lid}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing image feature file: {path}")
        arr = np.load(path)
        if arr.ndim != 3:
            raise RuntimeError(f"Expected [Ncat,Nimg,D], got {arr.shape} at {path}")
        if base_shape is None:
            base_shape = arr.shape
        elif arr.shape != base_shape:
            raise RuntimeError(f"Image feature shape mismatch: {base_shape} vs {arr.shape} at {path}")
        layer_arrays.append(arr.astype(np.float32))

    stacked = np.stack(layer_arrays, axis=2)  # [Ncat, Nimg, K, D]
    ncat, nimg, _, _ = stacked.shape
    flat = stacked.reshape(ncat * nimg, stacked.shape[2], stacked.shape[3])
    return np.ascontiguousarray(flat), int(ncat), int(nimg)


def build_category_table(num_categories, num_images_per_category):
    """Build metadata that maps gallery rows back to category folders and images."""
    # The first axis of `image_test_layer*.npy` follows the same sorted folder
    # order as `assets/test_images`, so changing that directory list requires
    # cropping/regenerating the feature tensors as well.
    folders = sorted([d for d in os.listdir(TEST_IMAGES_DIR) if os.path.isdir(os.path.join(TEST_IMAGES_DIR, d))])
    if len(folders) != num_categories:
        raise RuntimeError(
            f"Category mismatch: features={num_categories}, image folders={len(folders)} in {TEST_IMAGES_DIR}"
        )

    table = []
    for idx, folder in enumerate(folders):
        cat_dir = os.path.join(TEST_IMAGES_DIR, folder)
        images = list_images(cat_dir)
        if len(images) < num_images_per_category:
            raise RuntimeError(f"Not enough images in {cat_dir}: need {num_images_per_category}, got {len(images)}")
        category_id, category_name = parse_category(folder, idx)
        table.append(
            {
                "category_index": idx,
                "category_id": category_id,
                "category_name": category_name,
                "folder": folder,
                "image_paths": images[:num_images_per_category],
            }
        )
    return table


def load_eeg_file(eeg_file):
    """Load EEG arrays from several supported shapes and normalize them."""
    if not os.path.exists(eeg_file):
        raise FileNotFoundError(f"EEG file not found: {eeg_file}")

    try:
        eeg = np.load(eeg_file)
    except ValueError:
        eeg = np.load(eeg_file, allow_pickle=True)

    if eeg.ndim == 2:
        eeg = eeg[None, ...]
    elif eeg.ndim == 3:
        pass
    elif eeg.ndim == 4:
        eeg = eeg.mean(axis=1)  # [N, Rep, C, T] -> [N, C, T]
    elif eeg.ndim == 5:
        eeg = eeg.mean(axis=2)  # [Nobj, Nimg, Rep, C, T] -> [Nobj, Nimg, C, T]
        eeg = eeg.reshape(-1, eeg.shape[-2], eeg.shape[-1])
    else:
        raise RuntimeError(f"Unsupported EEG shape: {eeg.shape}")

    if eeg.shape[1] == INPUT_CHANNELS:
        eeg = eeg[:, SELECTED_INDEX, :]
    elif eeg.shape[1] != MODEL_CHANNELS:
        raise RuntimeError(
            f"Channel mismatch: expected {INPUT_CHANNELS} (full) or {MODEL_CHANNELS} (selected), got {eeg.shape[1]}"
        )

    start, end = TIME_WINDOW
    if eeg.shape[-1] < end:
        raise RuntimeError(f"Time length too short: need >= {end}, got {eeg.shape[-1]}")
    eeg = eeg[:, :, start:end]

    if eeg.shape[-1] != EEG_SAMPLE_POINTS:
        raise RuntimeError(f"Time points mismatch: expected {EEG_SAMPLE_POINTS}, got {eeg.shape[-1]}")

    return np.ascontiguousarray(eeg.astype(np.float32))


def cosine_topk(query_emb, gallery_emb, topk):
    """Compute cosine similarity and return top-k indices plus scores."""
    q = query_emb.astype(np.float32)
    g = gallery_emb.astype(np.float32)

    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-8, None)
    g = g / np.clip(np.linalg.norm(g, axis=1, keepdims=True), 1e-8, None)
    sim = q @ g.T

    topk = min(topk, sim.shape[1])
    idx = np.argsort(-sim, axis=1)[:, :topk]
    scores = np.take_along_axis(sim, idx, axis=1)
    return idx, scores


def _accelerate_type_from_name(name):
    """Translate CLI backend names to AidLite accelerate enums."""
    key = name.lower()
    mapping = {
        "dsp": aidlite.AccelerateType.TYPE_DSP,
        "gpu": aidlite.AccelerateType.TYPE_GPU,
        "cpu": aidlite.AccelerateType.TYPE_CPU,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported --accelerate_type={name}, use one of: dsp|gpu|cpu")
    return mapping[key]


class QNNEmbedder:
    """Minimal wrapper around an AidLite QNN model plus timing statistics."""

    def __init__(self, model_path, input_shape, output_shape, accelerate_type="dsp", is_quantify_model=0):
        self.model_path = os.path.abspath(model_path)
        self.input_shape = [list(input_shape)]
        self.output_shape = [list(output_shape)]
        self.input_rank = len(input_shape)
        self.output_shape_flat = tuple(output_shape)
        self.infer_times_ms = []

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"QNN model not found: {self.model_path}")

        self.config = aidlite.Config.create_instance()
        if self.config is None:
            raise RuntimeError("AidLite Config.create_instance() failed")

        self.config.implement_type = aidlite.ImplementType.TYPE_LOCAL
        self.config.framework_type = aidlite.FrameworkType.TYPE_QNN
        self.config.accelerate_type = _accelerate_type_from_name(accelerate_type)
        self.config.is_quantify_model = int(is_quantify_model)

        self.model = aidlite.Model.create_instance(self.model_path)
        if self.model is None:
            raise RuntimeError(f"Create model failed: {self.model_path}")

        self.model.set_model_properties(
            self.input_shape,
            aidlite.DataType.TYPE_FLOAT32,
            self.output_shape,
            aidlite.DataType.TYPE_FLOAT32,
        )

        self.interpreter = aidlite.InterpreterBuilder.build_interpretper_from_model_and_config(self.model, self.config)
        if self.interpreter is None:
            raise RuntimeError("build_interpretper_from_model_and_config failed")

        result = self.interpreter.init()
        if result != 0:
            raise RuntimeError(f"interpreter.init() failed, code={result}")

        result = self.interpreter.load_model()
        if result != 0:
            raise RuntimeError(f"interpreter.load_model() failed, code={result}")

    def __del__(self):
        """Best-effort release of the AidLite interpreter."""
        try:
            if getattr(self, "interpreter", None) is not None:
                self.interpreter.destory()
        except Exception:
            pass

    def _infer_one(self, sample, invoke_nums=1):
        """Run one sample through the QNN interpreter."""
        arr = np.asarray(sample, dtype=np.float32)
        if arr.ndim != self.input_rank - 1:
            raise RuntimeError(f"Input rank mismatch for {self.model_path}: expect {self.input_rank - 1}D, got {arr.ndim}D")

        batched = np.ascontiguousarray(arr[None, ...])
        result = self.interpreter.set_input_tensor(0, batched.data)
        if result != 0:
            raise RuntimeError(f"set_input_tensor failed, code={result}")

        invoke_nums = max(1, int(invoke_nums))
        time_ms = None
        for _ in range(invoke_nums):
            start = time.time()
            result = self.interpreter.invoke()
            if result != 0:
                raise RuntimeError(f"interpreter.invoke failed, code={result}")
            time_ms = (time.time() - start) * 1000

        if time_ms is not None:
            self.infer_times_ms.append(float(time_ms))

        out = self.interpreter.get_output_tensor(0)
        out_arr = np.asarray(out, dtype=np.float32).reshape(self.output_shape_flat)
        return out_arr

    def infer(self, inputs, invoke_nums=1):
        """Run batched inference by iterating over individual samples."""
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim != self.input_rank:
            raise RuntimeError(
                f"Batch input rank mismatch for {self.model_path}: expect {self.input_rank}D, got {x.ndim}D"
            )

        outputs = []
        for i in range(x.shape[0]):
            outputs.append(self._infer_one(x[i], invoke_nums=invoke_nums))
        return np.ascontiguousarray(np.concatenate(outputs, axis=0).astype(np.float32, copy=False))

    def profile(self):
        """Return aggregate timing statistics for previous invocations."""
        if not self.infer_times_ms:
            return None
        arr = np.asarray(self.infer_times_ms, dtype=np.float32)
        return {
            "count": int(arr.size),
            "mean_ms": float(arr.mean()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "var_ms": float(arr.var()),
        }


class QNNRetriever:
    """End-to-end QNN retrieval backend with gallery embedding caching."""

    def __init__(self, args):
        self.args = args
        self.subject_id = int(args.subject_id)

        run_dir = os.path.abspath(args.run_dir)
        self.eeg_qnn = os.path.abspath(args.eeg_qnn or os.path.join(run_dir, "eeg_embed_fix_qcs8550_fp16.qnn236.ctx.bin.amf"))
        self.image_qnn = os.path.abspath(args.image_qnn or os.path.join(run_dir, "image_embed_fix_qcs8550_fp16.qnn236.ctx.bin.amf"))

        self.eeg_runtime = QNNEmbedder(
            model_path=self.eeg_qnn,
            input_shape=(1, EEG_SAMPLE_POINTS, MODEL_CHANNELS),
            output_shape=(1, 512),
            accelerate_type=args.accelerate_type,
            is_quantify_model=args.is_quantify_model,
        )
        self.image_runtime = QNNEmbedder(
            model_path=self.image_qnn,
            input_shape=(1, 3200, len(LAYER_IDS)),
            output_shape=(1, 512),
            accelerate_type=args.accelerate_type,
            is_quantify_model=args.is_quantify_model,
        )

        self.gallery_raw, self.num_categories, self.num_images_per_category = load_gallery_raw(LAYER_IDS)
        self.category_table = build_category_table(self.num_categories, self.num_images_per_category)
        self.gallery_emb = self._load_or_build_gallery_embeddings()

    def _cache_path(self):
        """Return the cache path for the current image encoder/backend combination."""
        os.makedirs(CACHE_DIR, exist_ok=True)
        image_tag = os.path.basename(self.image_qnn).replace(".", "_")
        accel_tag = self.args.accelerate_type.lower()
        quant_tag = f"q{int(self.args.is_quantify_model)}"
        return os.path.join(CACHE_DIR, f"gallery_emb_{image_tag}_{accel_tag}_{quant_tag}_{CACHE_VERSION}.npy")

    def _encode_image_gallery(self):
        """Transpose gallery features into the layout expected by the QNN image model."""
        # QNN image model expects [N, 3200, 5] while source features are [N, 5, 3200].
        qnn_input = np.ascontiguousarray(np.transpose(self.gallery_raw, (0, 2, 1)))
        return self.image_runtime.infer(qnn_input, invoke_nums=self.args.invoke_nums)

    def _load_or_build_gallery_embeddings(self):
        """Reuse cached gallery embeddings unless the caller forces a rebuild."""
        cache_path = self._cache_path()
        expected_n = self.num_categories * self.num_images_per_category

        if (not self.args.force_rebuild_cache) and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == expected_n:
                return np.ascontiguousarray(cached.astype(np.float32))

        emb = self._encode_image_gallery().astype(np.float32)
        np.save(cache_path, emb)
        return np.ascontiguousarray(emb)

    def _encode_eeg(self, eeg):
        """Transpose EEG features into the layout expected by the QNN EEG model."""
        # QNN EEG model expects [N, 250, 17] while source EEG is [N, 17, 250].
        qnn_input = np.ascontiguousarray(np.transpose(eeg, (0, 2, 1)))
        return self.eeg_runtime.infer(qnn_input, invoke_nums=self.args.invoke_nums)

    def _index_to_meta(self, flat_index):
        """Map a flat gallery index back to category and image metadata."""
        cat_idx = int(flat_index // self.num_images_per_category)
        img_idx = int(flat_index % self.num_images_per_category)
        cat = self.category_table[cat_idx]
        image_path = cat["image_paths"][img_idx]
        return {
            "flat_index": int(flat_index),
            "category_index": int(cat_idx),
            "category_id": int(cat["category_id"]),
            "category_name": cat["category_name"],
            "category_folder": cat["folder"],
            "image_index_in_category": int(img_idx),
            "image_path": image_path,
        }

    def predict(self, eeg_file):
        """Run retrieval for one EEG file and return a structured prediction payload."""
        eeg = load_eeg_file(eeg_file)
        eeg_emb = self._encode_eeg(eeg)
        top_idx, top_scores = cosine_topk(eeg_emb, self.gallery_emb, self.args.topk)

        results = []
        for q in range(top_idx.shape[0]):
            topk_items = []
            for rank in range(top_idx.shape[1]):
                idx = int(top_idx[q, rank])
                score = float(top_scores[q, rank])
                topk_items.append({"rank": rank + 1, "score": score, **self._index_to_meta(idx)})
            results.append({"query_index": int(q), "top1": topk_items[0], "topk": topk_items})

        return {
            "backend": "qnn-aidlite",
            "eeg_qnn": self.eeg_qnn,
            "image_qnn": self.image_qnn,
            "accelerate_type": self.args.accelerate_type.lower(),
            "is_quantify_model": int(self.args.is_quantify_model),
            "invoke_nums": int(self.args.invoke_nums),
            "subject_id": self.subject_id,
            "eeg_file": os.path.abspath(eeg_file),
            "num_queries": int(top_idx.shape[0]),
            "topk": int(self.args.topk),
            "eeg_runtime_profile": self.eeg_runtime.profile(),
            "image_runtime_profile": self.image_runtime.profile(),
            "results": results,
        }


def save_prediction(prediction, output_name):
    """Persist one prediction payload under the configured output directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = output_name or f"qnn-retrieval-sub-{prediction['subject_id']:02d}-{ts}"
    out_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "prediction.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(prediction, f, ensure_ascii=False, indent=2)
    return json_path


class QNNInference:
    """
    High-level QNN inference wrapper for direct reuse in other scripts.
    """

    def __init__(
        self,
        subject_id=6,
        topk=5,
        run_dir=RUN_DIR,
        eeg_qnn="",
        image_qnn="",
        accelerate_type="dsp",
        is_quantify_model=0,
        invoke_nums=1,
        force_rebuild_cache=False,
    ):
        args = argparse.Namespace(
            subject_id=int(subject_id),
            topk=int(topk),
            run_dir=run_dir,
            eeg_qnn=eeg_qnn,
            image_qnn=image_qnn,
            accelerate_type=accelerate_type,
            is_quantify_model=int(is_quantify_model),
            invoke_nums=int(invoke_nums),
            force_rebuild_cache=bool(force_rebuild_cache),
            output_name="",
        )
        if args.topk <= 0:
            raise ValueError("topk must be >= 1")
        if args.invoke_nums <= 0:
            raise ValueError("invoke_nums must be >= 1")
        self._args = args
        self._retriever = QNNRetriever(args)

    @classmethod
    def from_args(cls, args):
        return cls(
            subject_id=args.subject_id,
            topk=args.topk,
            run_dir=args.run_dir,
            eeg_qnn=args.eeg_qnn,
            image_qnn=args.image_qnn,
            accelerate_type=args.accelerate_type,
            is_quantify_model=args.is_quantify_model,
            invoke_nums=args.invoke_nums,
            force_rebuild_cache=args.force_rebuild_cache,
        )

    def predict(self, eeg_file, topk=None):
        """Run retrieval and optionally override top-k for this call."""
        if topk is not None:
            topk = int(topk)
            if topk <= 0:
                raise ValueError("topk must be >= 1")
            self._retriever.args.topk = topk
        return self._retriever.predict(eeg_file)

    def infer(self, eeg_file, output_name="", topk=None):
        """Run retrieval and write the full prediction JSON to disk."""
        prediction = self.predict(eeg_file, topk=topk)
        json_path = save_prediction(prediction, output_name)
        return prediction, json_path

    @staticmethod
    def extract_final_result(prediction, query_index=0):
        """Extract the top-1 result for one query from the full prediction payload."""
        results = prediction.get("results", [])
        if not results:
            raise RuntimeError("No retrieval results found in prediction")

        selected = None
        for item in results:
            if int(item.get("query_index", -1)) == int(query_index):
                selected = item
                break
        if selected is None:
            selected = results[0]

        top1 = selected["top1"]
        return {
            "backend": "qnn",
            "query_index": int(selected["query_index"]),
            "category_id": int(top1["category_id"]),
            "category_name": top1["category_name"],
            "image_path": top1["image_path"],
            "score": float(top1["score"]),
        }

    def infer_final(self, eeg_file, output_name="", topk=None, query_index=0):
        """Run retrieval and return both the full payload and the top-1 summary."""
        prediction, json_path = self.infer(eeg_file=eeg_file, output_name=output_name, topk=topk)
        final_result = self.extract_final_result(prediction, query_index=query_index)
        return final_result, prediction, json_path

    @staticmethod
    def print_summary(prediction, json_path):
        """Print a concise CLI summary after QNN retrieval finishes."""
        top1 = prediction["results"][0]["top1"]
        print("=== QNN Retrieval Finished ===")
        print(f"EEG QNN: {prediction['eeg_qnn']}")
        print(f"Image QNN: {prediction['image_qnn']}")
        print(f"Accelerate: {prediction['accelerate_type']}")
        print(f"is_quantify_model: {prediction['is_quantify_model']}")
        print(f"EEG file: {prediction['eeg_file']}")
        print(f"JSON: {json_path}")

        eeg_profile = prediction.get("eeg_runtime_profile")
        img_profile = prediction.get("image_runtime_profile")
        if eeg_profile:
            print(
                "EEG QNN timing(ms): "
                f"mean={eeg_profile['mean_ms']:.3f}, min={eeg_profile['min_ms']:.3f}, max={eeg_profile['max_ms']:.3f}"
            )
        if img_profile:
            print(
                "Image QNN timing(ms): "
                f"mean={img_profile['mean_ms']:.3f}, min={img_profile['min_ms']:.3f}, max={img_profile['max_ms']:.3f}"
            )

        print("Top1:")
        print(f"  category_id: {top1['category_id']}")
        print(f"  category_name: {top1['category_name']}")
        print(f"  image_path: {top1['image_path']}")
        print(f"  score: {top1['score']:.6f}")


def parse_args():
    """Build the CLI parser for standalone QNN retrieval runs."""
    parser = argparse.ArgumentParser(description="QNN EEG->Image retrieval inference")
    parser.add_argument(
        "--eeg_file",
        type=str,
        default=str(MODULE_ROOT / "assets" / "eeg_samples" / "aircraft_carrier.npy"),
        help="Input EEG .npy file",
    )
    parser.add_argument("--subject_id", type=int, default=6, help="Subject id (default: 6)")
    parser.add_argument("--topk", type=int, default=5)

    parser.add_argument("--run_dir", type=str, default=RUN_DIR, help="Directory containing exported QNN files")
    parser.add_argument("--eeg_qnn", type=str, default="", help="Override eeg qnn path")
    parser.add_argument("--image_qnn", type=str, default="", help="Override image qnn path")

    parser.add_argument("--accelerate_type", type=str, default="dsp", help="dsp | gpu | cpu")
    parser.add_argument("--is_quantify_model", type=int, default=0, help="0 or 1")
    parser.add_argument("--invoke_nums", type=int, default=1, help="QNN invoke times per sample")
    parser.add_argument("--force_rebuild_cache", action="store_true", help="Rebuild gallery embedding cache")

    parser.add_argument("--output_name", type=str, default="")
    return parser.parse_args()


def main():
    """CLI entrypoint for the QNN retrieval pipeline."""
    args = parse_args()
    engine = QNNInference.from_args(args)
    pred, json_out = engine.infer(args.eeg_file, output_name=args.output_name)
    engine.print_summary(pred, json_out)


if __name__ == "__main__":
    main()
