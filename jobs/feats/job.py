# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.6",
#   "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4",
#   "accelerate",
#   "pandas>=2.1",
#   "pillow",
#   "numpy",
#   "kaggle>=2.0",
#   "six",
#   "huggingface_hub",
# ]
# ///
import os
import subprocess
import sys
import zipfile
from pathlib import Path

DATA = Path("/data/galaxus")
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
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else REPO_DIR / "data"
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


def frozen_split():
    """Train and holdout rows. The holdout products are written once and then always read back, hashed."""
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
    is_holdout = labeled["product_id"].isin(holdout_products)
    return labeled[~is_holdout].reset_index(drop=True), labeled[is_holdout].reset_index(drop=True)


def split_hash():
    """SHA-256 of the frozen holdout product list, printed with every score."""
    return hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest()[:16]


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
    RUNS_DIR.mkdir(exist_ok=True)
    with (RUNS_DIR / "scores.log").open("a") as log:
        log.write(text + "\n\n")
    print(text)
    return metrics


def read_jsonl(path):
    """Answers from a predictions file, keyed by image_id."""
    path = Path(path)
    if not path.exists():
        return {}
    return {record["image_id"]: record["answer"] for record in map(json.loads, path.read_text().splitlines())}


"""Apertus v1.5 8B as a one-pass classifier backbone: one forward pass per image, no text generation.

For each image we run Apertus once on [short task prompt, image, product context] and keep
- the hidden state of the last prompt token at several layers (where Apertus has read everything), and
- the mean hidden state over the whole sequence at a middle layer.
Small heads (heads.py) map these to the 41 classes. This file holds the model loading and the extraction.

Weights: the official gated repo when HF_TOKEN is set; otherwise (Kaggle without secrets) a public mirror whose 21
weight, config and tokenizer files are sha256/blob-identical to the official revision (checked 27 Nov 2026).
"""

import os
import time

import numpy as np

OFFICIAL_REPO = "swiss-ai/Apertus-v1.5-8B"
OFFICIAL_REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
MIRROR_REPO = "cpral/Apertus-V1.5-8B-ungated"
MIRROR_REVISION = "edf1139d1f62a4884604c1333f88e119544bf61a"
if os.environ.get("HF_TOKEN"):
    MODEL_REPO, MODEL_REVISION = OFFICIAL_REPO, OFFICIAL_REVISION
else:
    MODEL_REPO, MODEL_REVISION = MIRROR_REPO, MIRROR_REVISION

TASK_PROMPT = (
    "You classify one product image of an online shop along six dimensions: subject (what the image shows), "
    "background, perspective (where the product's front points, seen from the camera), whether a real person or "
    "animal is present, the kind of text overlay, and the language of the visible text."
)


def load_apertus(model_dir, dtype_name="float16"):
    """The processor and the model, spread over the visible GPUs."""
    import torch
    import transformers

    dtype = getattr(torch, dtype_name)
    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    model = model_class.from_pretrained(model_dir, dtype=dtype, device_map="auto")
    model.eval()
    return processor, model


def model_inputs(processor, model, image_path, context_text):
    """Tokenised chat for one image: system prompt, image, product context, generation prompt."""
    messages = [
        {"role": "system", "content": TASK_PROMPT},
        {"role": "user", "content": [{"type": "image", "url": image_path}, {"type": "text", "text": context_text}]},
    ]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    return inputs.to(model.device)


def layer_indices(num_layers):
    """Which hidden states to keep: last-token at four depths, sequence mean at one middle depth."""
    last = [num_layers // 2, (3 * num_layers) // 4, num_layers - 4, num_layers]
    mean = [num_layers // 2]
    return last, mean


def extract_one(processor, model, image_path, context_text):
    """Feature vector (float16) and the number of input tokens for one image."""
    import torch

    inputs = model_inputs(processor, model, image_path, context_text)
    with torch.inference_mode():
        output = model(**inputs, output_hidden_states=True, use_cache=False)
    states = output.hidden_states
    last_layers, mean_layers = layer_indices(len(states) - 1)
    parts = [states[i][0, -1].float() for i in last_layers] + [states[i][0].float().mean(dim=0) for i in mean_layers]
    vector = torch.cat(parts).cpu().numpy()
    return vector.astype(np.float16), int(inputs["input_ids"].shape[1])


def timed(function, *args):
    """Result and seconds, synchronised on the GPU."""
    import torch

    torch.cuda.synchronize()
    started = time.time()
    result = function(*args)
    torch.cuda.synchronize()
    return result, time.time() - started


import time
from huggingface_hub import HfApi, snapshot_download

PARTS = os.environ.get("PARTS", "holdout,train,trainmirror,dev").split(",")
IMAGE_SIZE_USED = int(os.environ.get("IMAGE_SIZE", "384"))
FEATS_REPO = os.environ.get("FEATS_REPO", "mi11ion/aperture-feats")
OUT = Path("/data/feats")
OUT.mkdir(parents=True, exist_ok=True)
STARTED = time.time()

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b")
processor, model = load_apertus(model_dir, "bfloat16")
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00", split_hash()
dev_rows = read_part(DATA_DIR / "dev.csv")


def mirrorable(row):
    return (row["perspective_source"] == "human" and row["perspective"] in MIRRORED_PERSPECTIVES
            and row["text_classification"] == "none" and row["text_language"] == "none")


def context(row):
    return (f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
            f"Category: {row['category']} / {row['subcategory']}")


parts = {"holdout": holdout_rows, "train": train_rows, "dev": dev_rows,
         "trainmirror": train_rows[[mirrorable(r) for r in train_rows.to_dict("records")]].reset_index(drop=True)}
if (DATA_DIR / "final" / "final.csv").exists():
    parts["final"] = read_part(DATA_DIR / "final" / "final.csv")
api = HfApi()
api.create_repo(FEATS_REPO, repo_type="dataset", private=True, exist_ok=True)
for part in PARTS:
    rows = parts[part].to_dict("records")
    for start in range(0, len(rows), 1000):
        name = OUT / f"{part}_{start:05d}.npz"
        ids, vectors, n_tokens, seconds = [], [], [], []
        for row in rows[start:start + 1000]:
            path = "/tmp/img.jpg"
            open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=(part == "trainmirror"), image_size=IMAGE_SIZE_USED))
            try:
                (vector, count), took = timed(extract_one, processor, model, path, context(row))
            except Exception as error:
                print(row["image_id"], "failed", type(error).__name__, str(error)[:200], flush=True)
                continue
            ids.append(row["image_id"] + ("_m" if part == "trainmirror" else ""))
            vectors.append(vector); n_tokens.append(count); seconds.append(took)
        np.savez(name, ids=np.array(ids), x=np.stack(vectors), tokens=np.array(n_tokens), seconds=np.array(seconds), image_size=IMAGE_SIZE_USED)
        bad = int((~np.isfinite(np.stack(vectors).astype(np.float32))).any(axis=1).sum())
        print(f"{name.name}: {len(ids)} imgs, {np.median(seconds):.3f}s/img, non-finite rows {bad}, elapsed {time.time() - STARTED:.0f}s", flush=True)
        api.upload_file(path_or_fileobj=str(name), path_in_repo=f"{IMAGE_SIZE_USED}/{name.name}", repo_id=FEATS_REPO, repo_type="dataset")
print("done", time.time() - STARTED)
