"""ONNX-based EEG-to-image retrieval pipeline used by the NB package."""

import argparse
import glob
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort


MODULE_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = str(MODULE_ROOT / "models")
IMAGE_FEATURE_DIR = str(MODULE_ROOT / "assets" / "image_features")
TEST_IMAGES_DIR = str(MODULE_ROOT / "assets" / "test_images")
OUTPUT_DIR = str(MODULE_ROOT / "outputs" / "onnx" / "history")
CACHE_DIR = str(MODULE_ROOT / "cache" / "onnx" / "current")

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


def choose_providers(provider):
    """Resolve the ONNX Runtime execution providers for this run."""
    available = ort.get_available_providers()
    if provider == "auto":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if provider not in available:
        raise RuntimeError(f"Provider {provider} not available. Available: {available}")
    return [provider]


def make_session(onnx_path, providers):
    """Create one ONNX Runtime session after validating model existence."""
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")
    return ort.InferenceSession(onnx_path, providers=providers)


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


class ONNXRetriever:
    """End-to-end ONNX retrieval backend with gallery caching."""

    def __init__(self, args):
        self.args = args
        self.subject_id = int(args.subject_id)

        run_dir = os.path.abspath(args.run_dir)
        self.eeg_onnx = os.path.abspath(args.eeg_onnx or os.path.join(run_dir, "eeg_embed.onnx"))
        self.image_onnx = os.path.abspath(
            args.image_onnx or os.path.join(run_dir, f"image_embed.onnx")
        )

        self.providers = choose_providers(args.provider)
        self.eeg_sess = make_session(self.eeg_onnx, self.providers)
        self.image_sess = make_session(self.image_onnx, self.providers)
        self.eeg_input = self.eeg_sess.get_inputs()[0].name
        self.eeg_output = self.eeg_sess.get_outputs()[0].name
        self.image_input = self.image_sess.get_inputs()[0].name
        self.image_output = self.image_sess.get_outputs()[0].name

        self.gallery_raw, self.num_categories, self.num_images_per_category = load_gallery_raw(LAYER_IDS)
        self.category_table = build_category_table(self.num_categories, self.num_images_per_category)
        self.gallery_emb = self._load_or_build_gallery_embeddings()

    def _cache_path(self):
        """Return the cache path for the current image encoder model."""
        os.makedirs(CACHE_DIR, exist_ok=True)
        image_tag = os.path.splitext(os.path.basename(self.image_onnx))[0]
        return os.path.join(CACHE_DIR, f"gallery_emb_{image_tag}.npy")

    def _encode_image_gallery(self):
        """Encode the image gallery in batches to control memory usage."""
        outputs = []
        for start in range(0, self.gallery_raw.shape[0], self.args.gallery_batch_size):
            end = min(start + self.args.gallery_batch_size, self.gallery_raw.shape[0])
            batch = self.gallery_raw[start:end].astype(np.float32, copy=False)
            emb = self.image_sess.run([self.image_output], {self.image_input: batch})[0]
            outputs.append(emb.astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)

    def _load_or_build_gallery_embeddings(self):
        """Reuse cached gallery embeddings when their shape still matches the dataset."""
        cache_path = self._cache_path()
        expected_n = self.num_categories * self.num_images_per_category
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == expected_n:
                return np.ascontiguousarray(cached.astype(np.float32))

        emb = self._encode_image_gallery().astype(np.float32)
        np.save(cache_path, emb)
        return np.ascontiguousarray(emb)

    def _encode_eeg(self, eeg):
        """Encode EEG queries in batches."""
        outputs = []
        for start in range(0, eeg.shape[0], self.args.eeg_batch_size):
            end = min(start + self.args.eeg_batch_size, eeg.shape[0])
            batch = eeg[start:end].astype(np.float32, copy=False)
            emb = self.eeg_sess.run([self.eeg_output], {self.eeg_input: batch})[0]
            outputs.append(emb.astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)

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
            "eeg_onnx": self.eeg_onnx,
            "image_onnx": self.image_onnx,
            "providers": self.providers,
            "subject_id": self.subject_id,
            "eeg_file": os.path.abspath(eeg_file),
            "num_queries": int(top_idx.shape[0]),
            "topk": int(self.args.topk),
            "results": results,
        }


def save_prediction(prediction, output_name):
    """Persist one prediction payload under the configured output directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = output_name or f"onnx-retrieval-sub-{prediction['subject_id']:02d}-{ts}"
    out_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "prediction.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(prediction, f, ensure_ascii=False, indent=2)
    return json_path


class ONNXInference:
    """
    High-level ONNX inference wrapper for direct reuse in other scripts.
    """

    def __init__(
        self,
        subject_id=6,
        topk=5,
        provider="auto",
        run_dir=RUN_DIR,
        eeg_onnx="",
        image_onnx="",
        eeg_batch_size=256,
        gallery_batch_size=512,
    ):
        args = argparse.Namespace(
            subject_id=int(subject_id),
            topk=int(topk),
            provider=provider,
            run_dir=run_dir,
            eeg_onnx=eeg_onnx,
            image_onnx=image_onnx,
            eeg_batch_size=int(eeg_batch_size),
            gallery_batch_size=int(gallery_batch_size),
            output_name="",
        )
        if args.topk <= 0:
            raise ValueError("topk must be >= 1")
        self._args = args
        self._retriever = ONNXRetriever(args)

    @classmethod
    def from_args(cls, args):
        return cls(
            subject_id=args.subject_id,
            topk=args.topk,
            provider=args.provider,
            run_dir=args.run_dir,
            eeg_onnx=args.eeg_onnx,
            image_onnx=args.image_onnx,
            eeg_batch_size=args.eeg_batch_size,
            gallery_batch_size=args.gallery_batch_size,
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
            "backend": "onnx",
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
        """Print a concise CLI summary after ONNX retrieval finishes."""
        top1 = prediction["results"][0]["top1"]
        print("=== ONNX Retrieval Finished ===")
        print(f"EEG ONNX: {prediction['eeg_onnx']}")
        print(f"Image ONNX: {prediction['image_onnx']}")
        print(f"Providers: {prediction['providers']}")
        print(f"EEG file: {prediction['eeg_file']}")
        print(f"JSON: {json_path}")
        print("Top1:")
        print(f"  category_id: {top1['category_id']}")
        print(f"  category_name: {top1['category_name']}")
        print(f"  image_path: {top1['image_path']}")
        print(f"  score: {top1['score']:.6f}")


def parse_args():
    """Build the CLI parser for standalone ONNX retrieval runs."""
    parser = argparse.ArgumentParser(description="ONNX EEG->Image retrieval inference")
    parser.add_argument(
        "--eeg_file",
        type=str,
        default=str(MODULE_ROOT / "assets" / "eeg_samples" / "aircraft_carrier.npy"),
        help="Input EEG .npy file",
    )
    parser.add_argument("--subject_id", type=int, default=6, help="Subject id (default: 6)")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--provider", type=str, default="auto", help="auto | CPUExecutionProvider | CUDAExecutionProvider")

    parser.add_argument("--run_dir", type=str, default=RUN_DIR, help="Directory containing exported ONNX files")
    parser.add_argument("--eeg_onnx", type=str, default="", help="Override eeg onnx path")
    parser.add_argument("--image_onnx", type=str, default="", help="Override image onnx path")

    parser.add_argument("--eeg_batch_size", type=int, default=256)
    parser.add_argument("--gallery_batch_size", type=int, default=512)
    parser.add_argument("--output_name", type=str, default="")
    return parser.parse_args()


def main():
    """CLI entrypoint for the ONNX retrieval pipeline."""
    args = parse_args()
    engine = ONNXInference.from_args(args)
    pred, json_out = engine.infer(args.eeg_file, output_name=args.output_name)
    engine.print_summary(pred, json_out)


if __name__ == "__main__":
    main()
