# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.6",
#   "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4",
#   "accelerate",
#   "peft>=0.15",
#   "pandas>=2.1",
#   "pillow",
#   "numpy",
#   "kaggle>=2.0",
#   "six",
#   "huggingface_hub",
# ]
# ///
import os

# Before torch loads: avoids fragmentation OOMs on long-sequence batches (run 2B died at 134 GB allocated).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import os
import subprocess
import sys
import zipfile
from pathlib import Path

DATA = Path("/root/galaxus")
if not (DATA / "train.csv").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi

    kaggle_api = KaggleApi()
    kaggle_api.authenticate()
    kaggle_api.competition_download_files("hackapertus-galaxus", path=str(DATA), quiet=True)
    for archive in DATA.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA)
        archive.unlink()
os.environ["GALAXUS_DATA"] = str(DATA)
os.environ.setdefault("GALAXUS_WORK", "/root/work")


"""Shared data loading, image preparation, frozen holdout split and scoring for the Galaxus challenge.

The image preparation and the holdout logic follow the organisers' reference notebook, so our numbers are
comparable with theirs. Paths come from the GALAXUS_DATA environment variable (the unzipped Kaggle folder).
"""

import hashlib
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PillowImage
from PIL import ImageOps

REPO_DIR = Path(__file__).resolve().parent.parent


def find_data_dir():
    """GALAXUS_DATA if set, else the Kaggle input folder that holds metric.py, else data/ in the repo."""
    if os.environ.get("GALAXUS_DATA"):
        return Path(os.environ["GALAXUS_DATA"]).expanduser()
    if Path("/kaggle/input").exists():
        for candidate in sorted(Path("/kaggle/input").rglob("metric.py")):
            if (candidate.parent / "train.csv").exists():
                return candidate.parent
    return REPO_DIR / "data"


DATA_DIR = find_data_dir()
WORK_DIR = Path(os.environ["GALAXUS_WORK"]) if os.environ.get("GALAXUS_WORK") else (
    Path("/kaggle/working") if Path("/kaggle/working").exists() else REPO_DIR / "data")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = WORK_DIR / "runs"
SPLIT_FILE = WORK_DIR / "holdout_products.txt"

HOLDOUT_IMAGES = 600
SEED = 3407
IMAGE_SIZE = 512
JPEG_QUALITY = 92
PATCH_SIZE = 32
MAX_SIDE_FACTOR = 8

sys.path.insert(0, str(DATA_DIR))
import metric  # noqa: E402  the organisers' leaderboard metric, shipped with the Kaggle data

DIMENSIONS = list(metric.DIMENSIONS)
CLASSES = {dimension: sorted(metric.VALID_CLASSES[dimension]) for dimension in DIMENSIONS}

PROMPT = "Classify this product image along six dimensions."

MIRRORED_PERSPECTIVES = {
    "front_angle_left": "front_angle_right",
    "front_angle_right": "front_angle_left",
    "back_angle_left": "back_angle_right",
    "back_angle_right": "back_angle_left",
    "left_side": "right_side",
    "right_side": "left_side",
}


def read_part(csv_path):
    """A competition csv as strings, with the full path of each image."""
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    frame["image_file"] = [str(csv_path.parent / image_path) for image_path in frame["image_path"]]
    return frame


FOLD = int(os.environ.get("FOLD", "-1"))
NFOLDS = int(os.environ.get("NFOLDS", "3"))


def fold_of_products(labeled, holdout_products):
    """Product -> fold for K-fold cross-validation. Fold 0 holds the frozen holdout products (so its scores stay
    comparable with the single-holdout runs); the other products go, in a seeded order, to the fold with the fewest
    images so far. Deterministic: every account computes the same folds."""
    images = labeled["product_id"].value_counts()
    folds, sizes = {}, [0] * NFOLDS
    for product_id in sorted(holdout_products):
        folds[product_id] = 0
        sizes[0] += int(images.get(product_id, 0))
    rest = sorted(set(images.index) - set(holdout_products))
    random.Random(SEED).shuffle(rest)
    for product_id in rest:
        k = min(range(NFOLDS), key=lambda f: sizes[f])
        folds[product_id] = k
        sizes[k] += int(images[product_id])
    return folds


def frozen_split():
    """Train and holdout rows. The holdout products are written once and then always read back, hashed.
    With FOLD=k (0..NFOLDS-1), the "holdout" is fold k of a product-level K-fold split instead."""
    labeled = read_part(DATA_DIR / "train.csv")
    if not SPLIT_FILE.exists():
        images_per_product = labeled["product_id"].value_counts()
        products = sorted(images_per_product.index)
        random.Random(SEED).shuffle(products)
        chosen, count = [], 0
        for product_id in products:
            if count >= HOLDOUT_IMAGES:
                break
            chosen.append(product_id)
            count += images_per_product[product_id]
        SPLIT_FILE.write_text("\n".join(sorted(chosen)) + "\n")
    holdout_products = set(SPLIT_FILE.read_text().split())
    if FOLD >= 0:
        folds = fold_of_products(labeled, holdout_products)
        in_fold = labeled["product_id"].map(folds) == FOLD
        return labeled[~in_fold].reset_index(drop=True), labeled[in_fold].reset_index(drop=True)
    is_holdout = labeled["product_id"].isin(holdout_products)
    if os.environ.get("ALL_DATA") == "1":
        assert FOLD < 0, "ALL_DATA=1 and FOLD are mutually exclusive"
        # Final models: train on every labelled image. The "holdout" returned is then seen in training, so its scores
        # only check that the pipeline runs; real estimates come from the frozen-holdout runs and the 3-fold OOF.
        return labeled.reset_index(drop=True), labeled[is_holdout].reset_index(drop=True)
    return labeled[~is_holdout].reset_index(drop=True), labeled[is_holdout].reset_index(drop=True)


def split_hash():
    """SHA-256 of the frozen holdout product list, printed with every score (with the fold, in K-fold mode)."""
    digest = hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest()[:16]
    return f"{digest} fold {FOLD}/{NFOLDS}" if FOLD >= 0 else digest


def opaque_rgb_on_white(image):
    """RGB, with any transparency composited onto white, as the shop shows it."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    canvas = PillowImage.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


def native_aspect_image(image, image_size=IMAGE_SIZE):
    """Scaled to about image_size squared pixels, aspect ratio kept, sides a multiple of the patch size."""
    scale = image_size / (image.width * image.height) ** 0.5
    scale *= min(1.0, MAX_SIDE_FACTOR * image_size / (max(image.width, image.height) * scale))
    width = max(PATCH_SIZE, round(image.width * scale / PATCH_SIZE) * PATCH_SIZE)
    height = max(PATCH_SIZE, round(image.height * scale / PATCH_SIZE) * PATCH_SIZE)
    return image.resize((width, height), PillowImage.LANCZOS)


def prepared_jpeg(image_file, mirrored=False, image_size=IMAGE_SIZE):
    """The image as the model gets it, as JPEG bytes."""
    with PillowImage.open(image_file) as image:
        rgb = opaque_rgb_on_white(image)
    if mirrored:
        rgb = ImageOps.mirror(rgb)
    buffer = io.BytesIO()
    native_aspect_image(rgb, image_size).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def solution_frame(rows):
    """The scoring solution: the human label of every relevant cell, empty elsewhere (as on Kaggle)."""
    solution = pd.DataFrame({"image_id": rows["image_id"]})
    for dimension in DIMENSIONS:
        scored = (rows[f"{dimension}_source"] == "human") & (rows[f"{dimension}_relevant"] == "true")
        solution[dimension] = rows[dimension].where(scored)
    return solution


def score_predictions(rows, answers, label):
    """Score answers {image_id: {dimension: class}} on rows with the organisers' metric, and log the result."""
    submission = pd.DataFrame(
        [{"image_id": image_id, **(answers.get(image_id) or dict.fromkeys(DIMENSIONS))} for image_id in rows["image_id"]]
    )
    metrics = metric.evaluate(solution_frame(rows), submission, "image_id")
    missing = sum(answers.get(image_id) is None for image_id in rows["image_id"])
    lines = [f"{label} | split {split_hash()} | {len(rows)} images, {missing} without a valid answer"]
    lines.append(f"{'':20} {'F1 macro':>9} {'F1 weighted':>12} {'cells':>6}")
    for dimension in [d for d in DIMENSIONS if d in metrics] + ["overall"]:
        values = metrics[dimension]
        lines.append(f"{dimension:20} {values['f1_macro']:9.3f} {values['f1_weighted']:12.3f} {values['support']:6}")
    text = "\n".join(lines)
    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        with (RUNS_DIR / "scores.log").open("a") as log:
            log.write(text + "\n\n")
    except OSError as error:
        print("score log not written:", error)
    print(text)
    return metrics


def read_jsonl(path):
    """Answers from a predictions file, keyed by image_id."""
    path = Path(path)
    if not path.exists():
        return {}
    return {record["image_id"]: record["answer"] for record in map(json.loads, path.read_text().splitlines())}


"""Encode each image once into Apertus's own image tokens, then train and infer on token ids only.

Apertus v1.5 turns an image into discrete codes with its frozen vision tokenizer (an EMU3.5-style VQ encoder, one
code per 16x16 pixels, run in fp32) and looks those codes up in the shared text vocabulary
(`code + image_token_offset`). The codes are a deterministic argmax, so feeding the language model the cached vocab
ids in place of the image placeholders is exactly what the model does internally. Encoding is therefore done once
per image (and once per mirrored image), not once per epoch, per ablation and per prediction pass.
"""

import numpy as np



SHORT_PROMPT = PROMPT


def load_vision_tokenizer(model_dir, device):
    """Only Apertus's vision tokenizer (0.9 GB, fp32) plus the config, without the 8B language model.

    Codes are an argmax over a 131k codebook, so precision matters: half precision flips ~7% of codes (Apertus 1.5
    report, section 2.3.1). TF32 is switched off so A100/H200 encodings match the strict-fp32 T4 encodings used for
    training, and encoding never runs under autocast.
    """
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5VisionTokenizerModel

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    config = AutoConfig.from_pretrained(model_dir)
    tokenizer = Apertus1p5VisionTokenizerModel(config.vision_tokenizer_config)
    state = load_file(f"{model_dir}/model-vision_tokenizer-model.safetensors")
    state = {k.removeprefix("model.vision_tokenizer."): v for k, v in state.items()}
    missing, unexpected = tokenizer.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"vision tokenizer weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return tokenizer.to(device=device, dtype=torch.float32).eval(), config


def conversation(image_path, context_text):
    return [
        {"role": "system", "content": SHORT_PROMPT},
        {"role": "user", "content": [{"type": "image", "url": image_path}, {"type": "text", "text": context_text}]},
    ]


def encode_row(processor, vision_tokenizer, config, image_path, context_text):
    """The full prompt as token ids, with each image placeholder replaced by the image's own vocab id."""
    import torch

    inputs = processor.apply_chat_template(
        conversation(image_path, context_text), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    device = next(vision_tokenizer.parameters()).device
    pixel_values, sizes = inputs["pixel_values"].to(device), inputs["image_sizes"]
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        codes = []
        for image, size in zip(pixel_values, sizes):
            image = image[None, :, : int(size[0]), : int(size[1])]
            codes.append(vision_tokenizer.encode(image)[0].flatten() + config.image_token_offset)
        vocab = torch.cat(codes).cpu()
    ids = inputs["input_ids"][0].clone()
    mask = ids == config.image_token_id
    if int(mask.sum()) != len(vocab):
        raise RuntimeError(f"{int(mask.sum())} image placeholders but {len(vocab)} image codes")
    ids[mask] = vocab
    return ids.numpy().astype(np.int32)


def save_shard(path, ids, sequences, extra=None):
    """Variable-length token sequences as one flat int32 array plus offsets."""
    lengths = np.array([len(s) for s in sequences], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    np.savez(path, ids=np.array(ids), tokens=np.concatenate(sequences), offsets=offsets, **(extra or {}))


def load_shards(paths, image_size=None):
    """{image_id: int32 token array} from shards; with image_size, only shards encoded at that size."""
    out = {}
    for path in paths:
        shard = np.load(path)
        if image_size is not None and ("image_size" not in shard or int(shard["image_size"]) != image_size):
            continue
        tokens, offsets = shard["tokens"], shard["offsets"]
        for i, image_id in enumerate(shard["ids"].tolist()):
            out[image_id] = tokens[offsets[i] : offsets[i + 1]]
    return out


import time
from huggingface_hub import HfApi, snapshot_download

SIZE = int(os.environ.get("ENC_SIZE", "512"))
SLICE = os.environ.get("ENC_SLICE", "train:0:5500")
REPO = os.environ["TOKENS_REPO"]
STARTED = time.time()
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b",
                              allow_patterns=["*.json", "*.jinja", "*.txt", "model-vision_tokenizer-model.safetensors", "tokenizer*"])
import transformers

processor = transformers.AutoProcessor.from_pretrained(model_dir)
vision_tokenizer, config = load_vision_tokenizer(model_dir, "cuda:0")
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
part, start, stop = SLICE.split(":")
rows = {"train": train_rows, "holdout": holdout_rows, "dev": read_part(DATA_DIR / "dev.csv")}[part].iloc[int(start):int(stop)]


def context(row):
    return (f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
            f"Category: {row['category']} / {row['subcategory']}")


ids, seqs, seconds = [], [], []
for row in rows.to_dict("records"):
    path = "/tmp/enc.jpg"
    open(path, "wb").write(prepared_jpeg(row["image_file"], image_size=SIZE))
    t0 = time.time()
    seqs.append(encode_row(processor, vision_tokenizer, config, path, context(row)))
    seconds.append(time.time() - t0)
    ids.append(row["image_id"])
name = f"/root/{part}_{int(start):05d}_{SIZE}.npz"
save_shard(name, ids, seqs, {"image_size": SIZE, "seconds": np.array(seconds)})
print(f"{len(ids)} images at {SIZE}px, median {np.median(seconds):.3f}s, {len(ids) / sum(seconds):.2f} img/s, total {time.time() - STARTED:.0f}s", flush=True)
api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=name, path_in_repo=f"tokens{SIZE}/{Path(name).name}", repo_id=REPO, repo_type="dataset")
print("uploaded", REPO)
