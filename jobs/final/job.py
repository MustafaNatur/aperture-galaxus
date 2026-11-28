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
#   "py7zr",
#   "easyocr",
#   "scikit-learn",
#   "torchao",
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



TASK_PROMPT = PROMPT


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


"""Synthetic overlays for the rarest text_classification classes (certification_seal, promotional_text, other).

The guideline defines these classes as elements added digitally on top of the photo, so pasting a generated seal,
promo sticker or pictogram onto a text-free product image yields a faithful labelled example. text_language is masked
on these copies (the overlay adds text the original label did not cover).
"""

import math
import random

from PIL import Image, ImageDraw, ImageFont

SEAL_WORDS = ["BIO", "TÜV", "CE", "VEGAN", "FSC", "ECO", "GOTS", "OEKO-TEX", "SWISS MADE", "FAIRTRADE", "TESTSIEGER",
              "GUT", "SEHR GUT", "IP68", "RECYCLED", "GLUTENFREI", "ORGANIC", "MSC", "NATRUE", "100% BIO", "TOP 2026",
              "DERMATEST", "BPA FREE", "EU ECO", "QUALITÄT", "Gold Award", "Best Buy"]
PROMO_WORDS = ["NEU", "NEW", "-20%", "-30%", "SALE", "AKTION", "TOP", "BESTSELLER", "2 für 1", "GRATIS", "NOUVEAU",
               "NUOVO", "LIMITED", "HOT", "%", "-50%", "ONLY TODAY", "NEW LOOK", "XXL PACK", "+25% GRATIS"]
COLORS = [(34, 139, 34), (0, 92, 175), (200, 30, 45), (212, 160, 23), (20, 20, 20), (255, 255, 255), (230, 110, 0),
          (90, 40, 140), (0, 150, 160)]
OVERLAY_CLASSES = ("certification_seal", "promotional_text", "other")


def _font(size):
    try:
        return ImageFont.load_default(size=max(8, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _text(draw, center, words, size, fill):
    font = _font(size)
    lines = words.split(" ") if len(words) > 9 and " " in words else [words]
    heights = [draw.textbbox((0, 0), line, font=font)[3] for line in lines]
    y = center[1] - sum(heights) / 2
    for line, h in zip(lines, heights):
        w = draw.textbbox((0, 0), line, font=font)[2]
        draw.text((center[0] - w / 2, y), line, font=font, fill=fill)
        y += h


def _contrast(color):
    return (255, 255, 255) if sum(color) < 400 else (20, 20, 20)


def draw_overlay(image, kind, seed):
    """A copy of `image` with one synthetic overlay of `kind` near a random corner."""
    rng = random.Random(seed)
    image = image.convert("RGB").copy()
    w, h = image.size
    s = int(min(w, h) * rng.uniform(0.14, 0.3))
    if s < 12:
        return image
    margin = int(min(w, h) * 0.03)
    x = rng.choice([margin, w - s - margin, rng.randint(margin, max(margin, w - s - margin))])
    y = rng.choice([margin, h - s - margin])
    box = (x, y, x + s, y + s)
    draw = ImageDraw.Draw(image)
    color = rng.choice(COLORS)
    ink = _contrast(color)
    center = (x + s / 2, y + s / 2)
    if kind == "certification_seal":
        if rng.random() < 0.6:
            draw.ellipse(box, fill=color, outline=ink, width=max(1, s // 25))
            inner = s * 0.12
            draw.ellipse((x + inner, y + inner, x + s - inner, y + s - inner), outline=ink, width=max(1, s // 40))
        else:
            draw.rounded_rectangle(box, radius=s // 6, fill=color, outline=ink, width=max(1, s // 25))
        if rng.random() < 0.5:  # a leaf/check mark
            draw.line([(x + s * 0.3, y + s * 0.3), (x + s * 0.45, y + s * 0.42), (x + s * 0.7, y + s * 0.22)], fill=ink, width=max(1, s // 18))
            _text(draw, (center[0], y + s * 0.68), rng.choice(SEAL_WORDS), s * 0.16, ink)
        else:
            _text(draw, center, rng.choice(SEAL_WORDS), s * 0.2, ink)
    elif kind == "promotional_text":
        if rng.random() < 0.5:  # starburst
            points = []
            for k in range(24):
                r = s / 2 * (1.0 if k % 2 == 0 else 0.78)
                a = 2 * math.pi * k / 24
                points.append((center[0] + r * math.cos(a), center[1] + r * math.sin(a)))
            draw.polygon(points, fill=color)
        else:
            bh = int(s * rng.uniform(0.35, 0.55))
            draw.rectangle((x, y + (s - bh) // 2, x + s, y + (s + bh) // 2), fill=color)
        _text(draw, center, rng.choice(PROMO_WORDS), s * 0.22, ink)
    else:  # other: a pictogram without words
        draw.ellipse(box, fill=color) if rng.random() < 0.5 else draw.rounded_rectangle(box, radius=s // 5, fill=color)
        shape = rng.randrange(4)
        lw = max(2, s // 12)
        if shape == 0:  # recycling-like triangle of arrows
            pts = [(center[0], y + s * 0.2), (x + s * 0.2, y + s * 0.78), (x + s * 0.8, y + s * 0.78)]
            draw.line(pts + [pts[0]], fill=ink, width=lw)
        elif shape == 1:  # drop
            draw.ellipse((x + s * 0.33, y + s * 0.4, x + s * 0.67, y + s * 0.78), fill=ink)
            draw.polygon([(center[0], y + s * 0.18), (x + s * 0.35, y + s * 0.55), (x + s * 0.65, y + s * 0.55)], fill=ink)
        elif shape == 2:  # snowflake / sun lines
            for k in range(6):
                a = math.pi * k / 3
                draw.line([center, (center[0] + s * 0.35 * math.cos(a), center[1] + s * 0.35 * math.sin(a))], fill=ink, width=lw)
        else:  # check in circle
            draw.line([(x + s * 0.28, y + s * 0.52), (x + s * 0.45, y + s * 0.68), (x + s * 0.74, y + s * 0.32)], fill=ink, width=lw)
    return image


"""LoRA finetune of Apertus v1.5 8B with one-pass classification heads (no text generation).

One forward pass per image reads [task prompt, image, product context]. The final-layer hidden state of the last
prompt token feeds six linear heads, one per dimension. Each head starts as Apertus's own output layer
(lm_head) restricted to the class names, so before training the heads already score classes with Apertus's
vocabulary. LoRA adapts the language model. Loss: cross entropy on human labels only, per dimension.

Environment: GALAXUS_DATA (competition folder), OUT_DIR, EPOCHS, LIMIT (smoke test), IMAGE_SIZE.
"""

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn





SEED = 3407
TRAIN_SEED = SEED + int(os.environ.get("TRAIN_SEED", "0"))  # training randomness only; data splits stay fixed
EPOCHS = float(os.environ.get("EPOCHS", "2"))
LIMIT = int(os.environ.get("LIMIT", "0"))
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "384"))
BATCH = int(os.environ.get("BATCH", "4"))
ACCUM = int(os.environ.get("ACCUM", "4"))
LR_LORA = float(os.environ.get("LR_LORA", "2e-4"))
LR_HEAD = float(os.environ.get("LR_HEAD", "1e-3"))
LORA_R = int(os.environ.get("LORA_R", "16"))
RARE_TARGET = int(os.environ.get("RARE_TARGET", "200"))
MAX_REPEATS = int(os.environ.get("MAX_REPEATS", "3"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "/root/run"))
TOKENS_DIR = os.environ.get("TOKENS_DIR", "")
GRAD_CKPT = os.environ.get("GRAD_CKPT", "1") == "1"
FROZEN_FEATS = os.environ.get("FROZEN_FEATS", "0") == "1"
PRED_BATCH = int(os.environ.get("PRED_BATCH", "16"))
PERSPECTIVE_SMOOTHING = float(os.environ.get("PERSPECTIVE_SMOOTHING", "0.1"))
PERSPECTIVE_WEIGHT = float(os.environ.get("PERSPECTIVE_WEIGHT", "1.0"))  # loss weight of the perspective terms
# SYNTH_RATE: share of text-free train images that also appear with a synthetic overlay (seal / promo sticker /
# pictogram), labelled certification_seal / promotional_text / other; text_language is masked on those copies.
SYNTH_RATE = float(os.environ.get("SYNTH_RATE", "0"))
QUERIES = {d: "\n" + d.replace("_", " ") + ":" for d in DIMENSIONS}
OCR_DIR = os.environ.get("OCR_DIR", "")
SIGLIP = os.environ.get("SIGLIP", "0") == "1"
SIGLIP_MODEL = os.environ.get("SIGLIP_MODEL", "google/siglip2-so400m-patch16-512")
SIGLIP_GRID = int(os.environ.get("SIGLIP_GRID", "6"))
SIGLIP_DENSE = os.environ.get("SIGLIP_DENSE", "0") == "1"
# Dense soft tokens per side for each image stream: 16 -> 256 tokens (2x2 unshuffle of a 32x32 grid); 8 -> 64 tokens
# (2x2 average, then 2x2 unshuffle): a ~2.5x shorter Apertus sequence, the main inference-cost lever.
SOFT_GRID = int(os.environ.get("SOFT_GRID", "16"))
# SIGLIP_PAD: pad to a white square before SigLIP instead of letting its processor stretch the image (keeps shapes and
# angles). SIGLIP_TILES: also encode a 2x2 grid of tiles from the 1024 px image, 64 tokens each, for small text/detail.
SIGLIP_PAD = os.environ.get("SIGLIP_PAD", "0") == "1"
SIGLIP_TILES = os.environ.get("SIGLIP_TILES", "0") == "1"
PROFILE = {"images": 0.0, "encoders": 0.0}
NO_VQ = os.environ.get("NO_VQ", "0") == "1"
SIGLIP_TRAIN_BLOCKS = int(os.environ.get("SIGLIP_TRAIN_BLOCKS", "0"))
LR_SIGLIP = float(os.environ.get("LR_SIGLIP", "2e-5"))
MIRROR_ALL = os.environ.get("MIRROR_ALL", "0") == "1"
DINO = os.environ.get("DINO", "")  # e.g. facebook/dinov2-large: a second, self-supervised image encoder (geometry)
DINO_SIZE = int(os.environ.get("DINO_SIZE", "448"))
DINO_TRAIN_BLOCKS = int(os.environ.get("DINO_TRAIN_BLOCKS", "0"))
# DINO_INIT=repo:file loads other weights into the DINOv2 stream, e.g. Orient Anything (a DINOv2-L fine-tuned for
# object orientation, CC-BY-4.0): "Viglong/Orient-Anything:croplargeEX2/dino_weight.pt", used at DINO_SIZE=224.
DINO_INIT = os.environ.get("DINO_INIT", "")
# PAIR_MIRROR: every training batch holds each image and its mirror; a direction head scores g(x) - g(mirror x)
# (antisymmetric under mirroring by construction) and shifts the left/right perspective logits by it.
PAIR_MIRROR = os.environ.get("PAIR_MIRROR", "0") == "1"
PAIR_SINGLE_WEIGHT = float(os.environ.get("PAIR_SINGLE_WEIGHT", "0.3"))
# Self-training: unlabelled dev images with soft targets from a teacher (npz: ids + one probability array per
# dimension, e.g. the averaged dev predictions of our best models). Cells where the teacher is unsure are skipped.
PSEUDO_FILE = os.environ.get("PSEUDO_FILE", "")
PSEUDO_WEIGHT = float(os.environ.get("PSEUDO_WEIGHT", "0.5"))
PSEUDO_MIN_CONF = float(os.environ.get("PSEUDO_MIN_CONF", "0.5"))
PSEUDO = {}
EPOCH_EVAL = os.environ.get("EPOCH_EVAL", "1") == "1"  # score the holdout after every epoch (0: only at the end)
IMAGE_SPAN = {"boi": None, "eoi": None}
LR_ADAPTER = float(os.environ.get("LR_ADAPTER", "5e-4"))
FLIP_TTA = os.environ.get("FLIP_TTA", "1") == "1"
# ADAPTIVE_TTA=t: the mirrored second view runs only for images whose single-view perspective confidence is below t
# (out-of-fold: t=0.7 mirrors ~37% of images and keeps nearly all of the perspective gain of full flip TTA).
ADAPTIVE_TTA = float(os.environ.get("ADAPTIVE_TTA", "0"))
OCR_LIVE = {"on": False}
USE_OCR = {"on": True}  # per ensemble member: only members trained with the OCR line get it  # inference: OCR runs in a background thread; extra_ids waits for an image's text
ON_CHECKPOINT = []  # callbacks(path) run after each saved checkpoint, e.g. an upload, so a cancelled job keeps its epochs
OCR_TEXT = {}
EXTRA_IDS = {}


def configure(config):
    """Restore the input layout a run was trained with (OCR line, SigLIP soft tokens), before building the Classifier."""
    global SIGLIP, SIGLIP_MODEL, SIGLIP_GRID, SIGLIP_DENSE, NO_VQ, SIGLIP_TRAIN_BLOCKS, DINO, DINO_SIZE, DINO_TRAIN_BLOCKS, DINO_INIT, SOFT_GRID
    global SIGLIP_PAD, SIGLIP_TILES
    USE_OCR["on"] = bool(config.get("ocr"))
    SIGLIP = bool(config.get("siglip"))
    SIGLIP_MODEL = config.get("siglip_model") or SIGLIP_MODEL
    SIGLIP_GRID = int(config.get("siglip_grid") or SIGLIP_GRID)
    SIGLIP_DENSE = bool(config.get("siglip_dense"))
    SOFT_GRID = int(config.get("soft_grid") or 16)
    SIGLIP_PAD = bool(config.get("siglip_pad"))
    SIGLIP_TILES = bool(config.get("siglip_tiles"))
    NO_VQ = bool(config.get("no_vq"))
    SIGLIP_TRAIN_BLOCKS = int(config.get("siglip_train_blocks") or 0)
    DINO = config.get("dino") or ""
    DINO_SIZE = int(config.get("dino_size") or DINO_SIZE)
    DINO_TRAIN_BLOCKS = int(config.get("dino_train_blocks") or 0)
    DINO_INIT = config.get("dino_init") or ""


def ocr_text_from_items(items, min_conf=0.3, max_chars=200):
    return " ".join(i["t"] for i in items if i.get("c", 0) >= min_conf)[:max_chars]


def load_ocr(ocr_dir, min_conf=0.3, max_chars=200):
    """OCR text per image (an open-weights helper reads the visible text; Apertus decides)."""
    succeeded, failed = set(), 0
    for path in sorted(Path(ocr_dir).rglob("*.json")):
        content = json.load(open(path))
        if not isinstance(content, dict):
            continue  # e.g. a kernel's work list ([image_id, path] pairs), not OCR results
        for image_id, items in content.items():
            if isinstance(items, list):
                OCR_TEXT[image_id] = ocr_text_from_items(items, min_conf, max_chars)
                succeeded.add(image_id)
            elif image_id not in succeeded:
                OCR_TEXT[image_id] = ""  # an OCR error never overwrites a successful read from another file
    failed = len(OCR_TEXT) - len(succeeded)
    print(f"OCR text for {len(OCR_TEXT)} images ({sum(bool(t) for t in OCR_TEXT.values())} with text, {failed} OCR failures)", flush=True)


def set_adaptive_tta(threshold):
    global ADAPTIVE_TTA
    ADAPTIVE_TTA = float(threshold)


def set_flip_tta(enabled):
    global FLIP_TTA
    FLIP_TTA = bool(enabled)


def extra_ids(tokenizer, image_id, mirrored):
    """Tokens of the OCR line for an image. Mirrored copies get their original's line, so the layout is identical."""
    if not USE_OCR["on"] or (not OCR_TEXT and not OCR_LIVE["on"]):
        return np.zeros(0, dtype=np.int64)
    if image_id not in OCR_TEXT and OCR_LIVE["on"]:
        deadline = time.time() + 900
        if OCR_LIVE.get("dead"):
            raise RuntimeError("OCR workers died; no text for " + image_id)
        while image_id not in OCR_TEXT and time.time() < deadline and not OCR_LIVE.get("dead"):
            time.sleep(0.005)
    if image_id not in OCR_TEXT:
        raise KeyError(f"no OCR result for {image_id}")
    if image_id not in EXTRA_IDS:
        text = OCR_TEXT[image_id]
        EXTRA_IDS[image_id] = np.array(tokenizer("\nvisible text: " + (text or "none"), add_special_tokens=False)["input_ids"], dtype=np.int64)
    return EXTRA_IDS[image_id]


def square_tiles(image, side=1024, tile=512):
    """The image padded to a white side x side square, cut into a 2x2 grid of tile x tile crops (row-major)."""
    from PIL import ImageOps

    square = ImageOps.pad(image, (side, side), color="white")
    return [square.crop((x, y, x + tile, y + tile)) for y in (0, tile) for x in (0, tile)]


class VisualAdapter(nn.Module):
    """Frozen open-weights image encoder (SigLIP2) + trained projector into Apertus's embedding space.
    It only supplies extra input tokens; Apertus's own layers and heads make the classification."""

    def __init__(self, width, device, embedding_rms=0.02):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(SIGLIP_MODEL)
        # Trainable blocks are kept in fp32 (bf16 weights would round away updates at LR 2e-5) and run under bf16
        # autocast; a fully frozen encoder is simply bf16.
        dtype = torch.float32 if SIGLIP_TRAIN_BLOCKS else torch.bfloat16
        self.encoder = AutoModel.from_pretrained(SIGLIP_MODEL, dtype=dtype).vision_model.to(device).eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.trainable = []
        if SIGLIP_TRAIN_BLOCKS:
            # The last blocks plus the post-norm and the attention-pooling head learn what contrastive pretraining
            # ignores, above all which way the product points (left/right is mirror-chirality, absent from captions).
            modules = list(self.encoder.encoder.layers[-SIGLIP_TRAIN_BLOCKS:]) + [self.encoder.post_layernorm]
            if getattr(self.encoder, "head", None) is not None:
                modules.append(self.encoder.head)
            for module in modules:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            self.trainable = [n for n, q in self.encoder.named_parameters() if q.requires_grad]
        hidden = self.encoder.config.hidden_size
        if SIGLIP_DENSE:
            # 32x32 patch grid -> 2x2 pixel-unshuffle -> 16x16 tokens of 4*hidden (InternVL/Idefics3 style): keeps
            # fine detail (small text, orientation cues) that a 6x6 average pool erases. The pooled token keeps 4*hidden
            # width by repetition so one projector serves both.
            hidden = 4 * hidden
        self.project = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, width),
                                     nn.LayerNorm(width, elementwise_affine=False)).to(device)
        self.gain = nn.Parameter(torch.tensor(float(embedding_rms), device=device))
        self.count = (SOFT_GRID * SOFT_GRID if SIGLIP_DENSE else SIGLIP_GRID * SIGLIP_GRID) + 1
        if SIGLIP_TILES:
            # 4 tiles x 8x8 tokens; a learned embedding per tile tells Apertus which quadrant each token comes from.
            self.tile_position = nn.Parameter(torch.zeros(4, width, device=device))
            self.count += 4 * 64
        self.dino, self.dino_trainable = None, []
        if DINO:
            # Second stream: DINOv2 (self-supervised, no captions) keeps geometry and orientation that SigLIP's
            # caption-contrastive features largely drop. 448 px square -> 32x32 patches -> 2x2 unshuffle -> 256 + CLS.
            from transformers import AutoImageProcessor

            self.dino_processor = AutoImageProcessor.from_pretrained(DINO)
            dino_dtype = torch.float32 if DINO_TRAIN_BLOCKS else torch.bfloat16
            self.dino = AutoModel.from_pretrained(DINO, dtype=dino_dtype)
            if DINO_INIT:
                from huggingface_hub import hf_hub_download

                repo, filename = DINO_INIT.split(":", 1)
                state = torch.load(hf_hub_download(repo, filename), map_location="cpu")
                state = {k[len("dinov2."):]: v for k, v in state.items() if k.startswith("dinov2.")}
                own = self.dino.state_dict()
                missing = [k for k in own if k not in state]
                unexpected = [k for k in state if k not in own]
                if missing and len(missing) == len(unexpected) and all(
                        own[m].shape == state[u].shape for m, u in zip(missing, unexpected)):
                    # Same architecture, keys renamed between transformers versions: pair them in order, by shape.
                    for m, u in zip(missing, unexpected):
                        state[m] = state.pop(u)
                    print(f"DINO_INIT: remapped {len(missing)} renamed keys by shape", flush=True)
                result = self.dino.load_state_dict(state, strict=False)
                print(f"DINO stream initialised from {DINO_INIT}: {len(state)} tensors, missing {len(result.missing_keys)}, "
                      f"unexpected {len(result.unexpected_keys)}", flush=True)
                if len(state) < 100 or len(result.missing_keys) > 2:
                    raise RuntimeError(f"{DINO_INIT} did not load into {DINO}: {result.missing_keys[:5]}")
            self.dino = self.dino.to(device).eval()
            for parameter in self.dino.parameters():
                parameter.requires_grad_(False)
            if DINO_TRAIN_BLOCKS:
                for module in list(self.dino.encoder.layer[-DINO_TRAIN_BLOCKS:]) + [self.dino.layernorm]:
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
                self.dino_trainable = [n for n, q in self.dino.named_parameters() if q.requires_grad]
            dino_hidden = 4 * self.dino.config.hidden_size
            self.dino_side = DINO_SIZE // self.dino.config.patch_size  # native patch grid, unshuffled 2x2 below
            self.dino_project = nn.Sequential(nn.LayerNorm(dino_hidden), nn.Linear(dino_hidden, width), nn.GELU(),
                                              nn.Linear(width, width), nn.LayerNorm(width, elementwise_affine=False)).to(device)
            self.dino_gain = nn.Parameter(torch.tensor(float(embedding_rms), device=device))
            self.dino_grid = min(SOFT_GRID, self.dino_side // 2)
            self.count += self.dino_grid ** 2 + 1

    @staticmethod
    def decode(path, side=None):
        side = side or (1024 if SIGLIP_TILES else 512)
        from PIL import Image as PILImage

        with PILImage.open(path) as image:
            image.draft("RGB", (side * 2, side * 2))
            rgb = opaque_rgb_on_white(image)
        rgb.thumbnail((side, side), PILImage.BICUBIC)
        if min(rgb.size) < 16:
            # A tiny image (dev has a 3x3 one) is otherwise ambiguous to the processor (3x3x3: channels first or last?).
            rgb = rgb.resize((max(16, rgb.width), max(16, rgb.height)), PILImage.NEAREST)
        return rgb

    def images(self, batch):
        """Decode and shrink in parallel CPU threads (serial decoding of full-size originals ran at 1.8 img/s). Each
        file is decoded once per batch; a mirrored view is flipped in memory (TTA batches hold both views)."""
        from PIL import ImageOps

        if not hasattr(self, "_pool"):
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(16)
        paths = list(dict.fromkeys(row["image_file"] for row, _ in batch))
        decoded = dict(zip(paths, self._pool.map(self.decode, paths)))
        out = []
        for row, mirrored in batch:
            image = decoded[row["image_file"]]
            if row.get("synth"):
                image = draw_overlay(image, row["synth"], row["synth_seed"])
            out.append(ImageOps.mirror(image) if mirrored else image)
        return out

    def forward(self, batch):
        device = self.project[0].weight.device
        t0 = time.time()
        images = self.images(batch)
        tiles = [t for image in images for t in square_tiles(image)] if SIGLIP_TILES else []
        if SIGLIP_TILES or SIGLIP_PAD:
            from PIL import ImageOps

            # Global view: padded square (no stretching). Tiles need the full-resolution decode, so shrink here.
            globals_ = [ImageOps.pad(image, (512, 512), color="white") if SIGLIP_PAD else image.resize((512, 512)) if SIGLIP_TILES else image
                        for image in images]
        else:
            globals_ = images
        pixels = self.processor.image_processor(images=globals_, return_tensors="pt")["pixel_values"]
        PROFILE["images"] += time.time() - t0
        torch.cuda.synchronize()
        t1 = time.time()
        grad = bool(self.trainable) and torch.is_grad_enabled() and self.project.training
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(pixel_values=pixels.to(device, next(self.encoder.parameters()).dtype))
        with torch.set_grad_enabled(grad):
            patches = out.last_hidden_state
            side = int(patches.shape[1] ** 0.5)
            grid = patches.transpose(1, 2).reshape(patches.shape[0], -1, side, side).float()
            pooled = out.pooler_output.float().unsqueeze(1)
            if SIGLIP_DENSE:
                grid = F.adaptive_avg_pool2d(grid, 2 * SOFT_GRID) if side != 2 * SOFT_GRID else grid
                grid = F.pixel_unshuffle(grid, 2).flatten(2).transpose(1, 2)
                pooled = pooled.repeat(1, 1, 4)
            else:
                grid = F.adaptive_avg_pool2d(grid, SIGLIP_GRID).flatten(2).transpose(1, 2)
            tokens = torch.cat([grid, pooled], dim=1)
        soft = self.project(tokens) * self.gain
        if SIGLIP_TILES:
            tile_pixels = self.processor.image_processor(images=tiles, return_tensors="pt")["pixel_values"]
            with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
                tile_out = self.encoder(pixel_values=tile_pixels.to(device, next(self.encoder.parameters()).dtype))
            with torch.set_grad_enabled(grad):
                th = tile_out.last_hidden_state
                tside = int(th.shape[1] ** 0.5)
                tgrid = th.transpose(1, 2).reshape(th.shape[0], -1, tside, tside).float()
                tgrid = F.adaptive_avg_pool2d(tgrid, 16)
                tgrid = F.pixel_unshuffle(tgrid, 2).flatten(2).transpose(1, 2)  # (4B, 64, 4*hidden)
            tile_tokens = self.project(tgrid) * self.gain  # (4B, 64, width)
            tile_tokens = tile_tokens.view(len(images), 4, 64, -1) + self.tile_position.view(1, 4, 1, -1).to(tile_tokens.dtype)
            soft = torch.cat([soft, tile_tokens.flatten(1, 2)], dim=1)
        if self.dino is None:
            torch.cuda.synchronize()
            PROFILE["encoders"] += time.time() - t1
            return soft
        from PIL import Image as PILImage

        from PIL import ImageOps

        # Padded to a white square, not squashed: squashing changes apparent angles.
        squares = [ImageOps.pad(image, (DINO_SIZE, DINO_SIZE), color="white") for image in images]
        dino_pixels = self.dino_processor(images=squares, return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values"]
        dino_grad = bool(self.dino_trainable) and torch.is_grad_enabled() and self.project.training
        with torch.set_grad_enabled(dino_grad), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.dino(pixel_values=dino_pixels.to(device, next(self.dino.parameters()).dtype)).last_hidden_state
        with torch.set_grad_enabled(dino_grad):
            hidden = hidden.float()
            cls, patches = hidden[:, :1], hidden[:, 1:]
            side = int(patches.shape[1] ** 0.5)
            grid = patches.transpose(1, 2).reshape(patches.shape[0], -1, side, side)
            if side != self.dino_side:
                raise RuntimeError(f"DINO grid {side} != expected {self.dino_side}")
            if side != 2 * self.dino_grid:
                grid = F.adaptive_avg_pool2d(grid, 2 * self.dino_grid)
            grid = F.pixel_unshuffle(grid, 2).flatten(2).transpose(1, 2)
            dino_tokens = torch.cat([grid, cls.repeat(1, 1, 4)], dim=1)
        out = torch.cat([soft, self.dino_project(dino_tokens) * self.dino_gain], dim=1)
        torch.cuda.synchronize()
        PROFILE["encoders"] += time.time() - t1
        return out
SUFFIX = {"ids": None, "ends": None}


def build_suffix(tokenizer):
    """Token ids of the six dimension queries appended after the prompt, and where each query ends."""
    ids, ends = [], []
    for d in DIMENSIONS:
        ids += tokenizer(QUERIES[d], add_special_tokens=False)["input_ids"]
        ends.append(len(ids) - 1)
    SUFFIX["ids"], SUFFIX["ends"] = np.array(ids, dtype=np.int64), ends
TOKENS = {}
ADAPTER = {"count": 0}


def set_image_span(tokenizer):
    IMAGE_SPAN["boi"] = tokenizer.convert_tokens_to_ids("<|img_start|>")
    IMAGE_SPAN["eoi"] = tokenizer.convert_tokens_to_ids("<|img_end|>")


def split_image_span(ids):
    """(prefix ending with <|img_start|>, rest starting with <|img_end|>): the VQ codes, the H*W header and the row
    separators in between are dropped, so the SigLIP soft tokens take the image's place (NO_VQ)."""
    ids = np.asarray(ids)
    start = int(np.flatnonzero(ids == IMAGE_SPAN["boi"])[0])
    end = int(np.flatnonzero(ids == IMAGE_SPAN["eoi"])[-1])
    return ids[: start + 1], ids[end:]


def context(row):
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


TEXT_DIMENSIONS = {"text_classification", "text_language"}


def has_text(row):
    return not (row["text_classification"] == "none" and row["text_language"] == "none")


def load_pseudo(path):
    teacher = np.load(path)
    for i, image_id in enumerate(teacher["ids"].tolist()):
        PSEUDO[image_id] = {d: teacher[d][i].astype(np.float32) for d in DIMENSIONS}
    print(f"teacher soft targets for {len(PSEUDO)} images from {path}", flush=True)


def soft_targets(batch, dimension):
    """(row positions, target matrix) of the teacher-labelled rows of a batch for one dimension, confident cells only."""
    positions, rows = [], []
    for i, (row, mirrored) in enumerate(batch):
        if not row.get("pseudo") or (mirrored and dimension in TEXT_DIMENSIONS):
            continue
        target = PSEUDO[row["image_id"]][dimension]
        if mirrored and dimension == "perspective":
            target = target[PERSPECTIVE_SWAP]
        if target.max() >= PSEUDO_MIN_CONF:
            positions.append(i)
            rows.append(target)
    return positions, (np.stack(rows) if rows else None)


def targets(row, mirrored=False):
    """Class index per dimension for human labels, -100 elsewhere. A mirrored image with text keeps no text labels."""
    if row.get("pseudo"):
        return [-100] * len(DIMENSIONS)
    out = []
    if row.get("synth"):
        row = dict(row, text_language_source="synthetic")  # the overlay adds text the label did not cover
    for dimension in DIMENSIONS:
        if mirrored and dimension in TEXT_DIMENSIONS and has_text(row):
            out.append(-100)
            continue
        value = row[dimension]
        if mirrored and dimension == "perspective":
            value = MIRRORED_PERSPECTIVES.get(value, value)
        human = row[f"{dimension}_source"] == "human" and value in CLASSES[dimension]
        out.append(CLASSES[dimension].index(value) if human else -100)
    return out


def mirrorable(row):
    return (
        row["perspective_source"] == "human"
        and row["perspective"] in MIRRORED_PERSPECTIVES
        and row["text_classification"] == "none"
        and row["text_language"] == "none"
    )


def synthetic_examples(records):
    """Copies of text-free, human-labelled images with a synthetic overlay; seal-heavy mix (the weakest class)."""
    rng = random.Random(TRAIN_SEED + 7)
    out = []
    for row in records:
        if not (row["text_classification_source"] == "human" and row["text_classification"] == "none"
                and row["text_classification_relevant"] == "true" and row["text_language"] == "none"):
            continue
        if rng.random() >= SYNTH_RATE:
            continue
        kind = rng.choices(["certification_seal", "promotional_text", "other"], weights=[0.5, 0.25, 0.25])[0]
        out.append((dict(row, synth=kind, synth_seed=rng.randrange(1 << 30), text_classification=kind), False))
    return out


def training_examples(rows):
    """(row, mirrored) pairs with repeats of rare classes, as in the organisers' recipe."""
    records = rows.to_dict("records")
    counts = {}
    for row in records:
        for d, t in zip(DIMENSIONS, targets(row)):
            if t >= 0:
                counts[(d, t)] = counts.get((d, t), 0) + 1
    examples = []
    for row in records:
        human = [(d, t) for d, t in zip(DIMENSIONS, targets(row)) if t >= 0]
        rarest = min((counts[k] for k in human), default=RARE_TARGET)
        repeat = min(MAX_REPEATS, max(1, math.ceil(RARE_TARGET / rarest)))
        examples += [(row, False)] * repeat
        left_right = row["perspective_source"] == "human" and row["perspective"] in MIRRORED_PERSPECTIVES
        if NO_VQ:
            # Mirrored copies need no extra tokens here (SigLIP mirrors the image). MIRROR_ALL also mirrors images
            # whose perspective maps to itself (front_head_on, top_down, ...): every human perspective label then
            # comes with its mirror image, which teaches left vs right directly.
            perspective_human = row["perspective_source"] == "human" and row["perspective"] in CLASSES["perspective"]
            if not PAIR_MIRROR and (left_right or (MIRROR_ALL and perspective_human)):
                examples.append((row, True))
        elif TOKENS:
            if left_right and row["image_id"] + "_m" in TOKENS:
                examples.append((row, True))
        elif mirrorable(row):
            examples.append((row, True))
    return examples


def adapter_state(adapter):
    """Projector, gain and any fine-tuned SigLIP blocks: everything inference needs beyond the base encoder."""
    state = {"project": adapter.project.state_dict(), "gain": adapter.gain.detach().cpu()}
    if hasattr(adapter, "tile_position"):
        state["tile_position"] = adapter.tile_position.detach().cpu()
    if adapter.trainable:
        named = dict(adapter.encoder.named_parameters())
        state["encoder"] = {n: named[n].detach().cpu() for n in adapter.trainable}
    if adapter.dino is not None:
        state["dino_project"] = adapter.dino_project.state_dict()
        state["dino_gain"] = adapter.dino_gain.detach().cpu()
        if adapter.dino_trainable:
            named = dict(adapter.dino.named_parameters())
            state["dino_encoder"] = {n: named[n].detach().cpu() for n in adapter.dino_trainable}
    return state


def load_adapter_state(adapter, state):
    adapter.project.load_state_dict(state["project"])
    adapter.gain.data.copy_(state["gain"])
    if hasattr(adapter, "tile_position"):
        adapter.tile_position.data.copy_(state["tile_position"])
    for key, module in (("encoder", adapter.encoder), ("dino_encoder", adapter.dino)):
        if state.get(key):
            named = dict(module.named_parameters())
            with torch.no_grad():
                for n, value in state[key].items():
                    named[n].copy_(value.to(named[n].device, named[n].dtype))
    if adapter.dino is not None:
        adapter.dino_project.load_state_dict(state["dino_project"])
        adapter.dino_gain.data.copy_(state["dino_gain"])


PERSPECTIVE_SWAP = [CLASSES["perspective"].index(MIRRORED_PERSPECTIVES.get(c, c)) for c in CLASSES["perspective"]]
PERSPECTIVE_SIGN = [1.0 if c.endswith("left") or c == "left_side" else -1.0 if c.endswith("right") or c == "right_side" else 0.0
                    for c in CLASSES["perspective"]]


def equivariant_logits(logits, mirror_logits, direction, mirror_direction):
    """Perspective logits that are exactly mirror-equivariant: flip-averaged logits plus a signed direction score
    (g(x) - g(mirror x)) on the left/right classes. Mirroring the input swaps left and right in the output."""
    sign = torch.tensor(PERSPECTIVE_SIGN, device=logits.device)
    swap = torch.tensor(PERSPECTIVE_SWAP, device=logits.device)
    return (logits + mirror_logits[:, swap]) / 2 + (direction - mirror_direction).unsqueeze(1) * sign


def backbone(model):
    """The Apertus transformer without lm_head (LoRA layers stay in place): no 131k-vocab projection per token."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


class Classifier(nn.Module):
    """Apertus (with LoRA) plus six heads initialised from its own lm_head rows for the class names."""

    def __init__(self, model, processor):
        super().__init__()
        self.model = model
        tokenizer = processor.tokenizer
        if SUFFIX["ids"] is None:
            build_suffix(tokenizer)
        lm_head = model.get_output_embeddings().weight.detach().float()
        width = lm_head.shape[1]
        self.query_heads, self.pooled_heads = nn.ModuleList(), nn.ModuleList()
        for dimension in DIMENSIONS:
            rows = []
            for name in CLASSES[dimension]:
                ids = tokenizer(" " + name.replace("_", " "), add_special_tokens=False)["input_ids"]
                rows.append(lm_head[ids].mean(0))
            rows = torch.stack(rows)
            query = nn.Linear(width, len(CLASSES[dimension]), bias=True)
            pooled = nn.Linear(2 * width, len(CLASSES[dimension]), bias=True)
            with torch.no_grad():
                query.weight.copy_(rows)
                query.bias.zero_()
                pooled.weight.zero_()
                pooled.weight[:, :width].copy_(rows)
                pooled.bias.zero_()
            self.query_heads.append(query.to(lm_head.device))
            self.pooled_heads.append(pooled.to(lm_head.device))
        self.direction = nn.Linear(2 * width, 1, bias=False).to(lm_head.device)
        nn.init.zeros_(self.direction.weight)  # starts as a no-op: the equivariant logits equal flip-averaged logits
        self.heads = nn.ModuleList(list(self.query_heads) + list(self.pooled_heads) + [self.direction])
        rms = backbone(model).get_input_embeddings().weight.detach().float().pow(2).mean().sqrt().item()
        self.adapter = VisualAdapter(width, lm_head.device, rms) if SIGLIP else None
        ADAPTER["count"] = self.adapter.count if self.adapter is not None else 0

    def forward(self, inputs, batch=None):
        """{'query': 6 logits read at each dimension's query token, 'pooled': 6 logits from [last, mean]}."""
        inputs = dict(inputs)
        soft_pos = inputs.pop("soft_pos", None)
        if self.adapter is not None and soft_pos is not None:
            embed = backbone(self.model).get_input_embeddings()
            embeds = embed(inputs.pop("input_ids"))
            soft = self.adapter(batch).to(embeds.dtype)
            index = soft_pos.unsqueeze(1) + torch.arange(soft.shape[1], device=embeds.device).unsqueeze(0)
            embeds = embeds.clone()
            embeds[torch.arange(embeds.shape[0], device=embeds.device).unsqueeze(1), index] = soft
            inputs["inputs_embeds"] = embeds
        hidden = backbone(self.model)(**inputs, use_cache=False).last_hidden_state
        mask = inputs["attention_mask"]
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        length = mask.sum(1)
        start = length - len(SUFFIX["ids"])
        device = self.query_heads[0].weight.device
        query = [head(hidden[rows, start + end].float().to(device)) for head, end in zip(self.query_heads, SUFFIX["ends"])]
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        mean_state = (hidden.float() * weights.float()).sum(1) / weights.float().sum(1)
        pooled_state = torch.cat([hidden[rows, length - 1].float(), mean_state], dim=1).to(device)
        return {"query": query, "pooled": [head(pooled_state) for head in self.pooled_heads],
                "direction": self.direction(pooled_state).squeeze(-1)}


def token_batch(device, batch, pad_id, tokenizer=None, soft_count=0):
    """Right-padded batch from cached token ids (image codes already in place): no image work at all.
    Layout per row: cached prompt | OCR line (optional) | soft visual slots (optional) | dimension queries."""
    seqs, soft_pos = [], []
    for row, mirrored in batch:
        ocr = extra_ids(tokenizer, row["image_id"], mirrored) if tokenizer is not None else np.zeros(0, np.int64)
        if NO_VQ:
            before, after = split_image_span(TOKENS[row["image_id"]])
            soft_pos.append(len(before))
            seqs.append(np.concatenate([before, np.full(soft_count, pad_id, dtype=np.int64), after, ocr, SUFFIX["ids"]]).astype(np.int64))
            continue
        head = np.concatenate([TOKENS[row["image_id"] + ("_m" if mirrored else "")], ocr])
        soft_pos.append(len(head))
        seqs.append(np.concatenate([head, np.full(soft_count, pad_id, dtype=np.int64), SUFFIX["ids"]]))
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.from_numpy(s.astype(np.int64))
        mask[i, : len(s)] = 1
    out = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if soft_count:
        out["soft_pos"] = torch.tensor(soft_pos, device=device)
    return out


def batch_inputs(processor, device, batch, image_dir="/tmp/train_imgs"):
    """Tokenised, right-padded batch of chats for (row, mirrored) pairs."""
    if TOKENS:
        pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0
        return token_batch(device, batch, pad_id, processor.tokenizer, ADAPTER["count"])
    os.makedirs(image_dir, exist_ok=True)
    conversations = []
    for i, (row, mirrored) in enumerate(batch):
        path = f"{image_dir}/{os.getpid()}_{i}.jpg"
        open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=IMAGE_SIZE))
        conversations.append([
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": [{"type": "image", "url": path}, {"type": "text", "text": context(row)}]},
        ])
    processor.tokenizer.padding_side = "right"
    inputs = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True
    )
    suffix = torch.from_numpy(SUFFIX["ids"])
    lengths = inputs["attention_mask"].sum(1).tolist()
    width = max(lengths) + len(suffix)
    ids = torch.full((len(lengths), width), processor.tokenizer.pad_token_id or 0, dtype=torch.long)
    mask = torch.zeros((len(lengths), width), dtype=torch.long)
    for i, n in enumerate(lengths):
        ids[i, : n + len(suffix)] = torch.cat([inputs["input_ids"][i, :n], suffix])
        mask[i, : n + len(suffix)] = 1
    inputs["input_ids"], inputs["attention_mask"] = ids, mask
    return inputs.to(device)


def seq_len(row, mirrored=False):
    if NO_VQ:
        return len(TOKENS[row["image_id"]]) if row["image_id"] in TOKENS else 0
    key = row["image_id"] + ("_m" if mirrored else "")
    return len(TOKENS[key]) if key in TOKENS else 0


def length_batches(examples, batch_size, shuffle=True):
    """Batches of similar length (little padding); batch order shuffled for training."""
    if shuffle:
        random.shuffle(examples)
    batches = []
    chunk = batch_size * 64
    for start in range(0, len(examples), chunk):
        group = sorted(examples[start : start + chunk], key=lambda e: seq_len(*e))
        batches += [group[i : i + batch_size] for i in range(0, len(group), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


@torch.no_grad()
def predict(classifier, processor, device, rows, batch_size=PRED_BATCH):
    """Class probabilities per dimension for rows (unmirrored), batched by length, returned in row order."""
    classifier.eval()
    records = rows.to_dict("records")
    order = sorted(range(len(records)), key=lambda i: seq_len(records[i]))
    tta = FLIP_TTA and TOKENS and (NO_VQ or all(r["image_id"] + "_m" in TOKENS for r in records))
    variants = ("query", "pooled") + (("query_flip", "pooled_flip") if tta else ())
    probs = {v: {d: np.zeros((len(records), len(CLASSES[d])), np.float32) for d in DIMENSIONS} for v in variants}
    n_persp = len(CLASSES["perspective"])
    raw = {(v, m): np.zeros((len(records), n_persp), np.float32) for v in ("query", "pooled") for m in (False, True)}
    direction = {m: np.zeros(len(records), np.float32) for m in (False, True)}
    torch.cuda.synchronize()
    PROFILE.update(images=0.0, encoders=0.0)
    started = time.time()
    adaptive = tta and ADAPTIVE_TTA > 0

    def run(order_subset, views):
        for start in range(0, len(order_subset), batch_size):
            index = order_subset[start : start + batch_size]
            batch = [(records[i], mirrored) for mirrored in views for i in index]  # all views in one forward pass
            logits = classifier(batch_inputs(processor, device, batch, "/tmp/pred_imgs"), batch)
            for v, mirrored in enumerate(views):
                part = slice(v * len(index), (v + 1) * len(index))
                for variant in ("query", "pooled"):
                    for d, l in zip(DIMENSIONS, logits[variant]):
                        probs[variant + ("_flip" if mirrored else "")][d][index] = F.softmax(l[part].float(), -1).cpu().numpy()
                    raw[(variant, mirrored)][index] = logits[variant][DIMENSIONS.index("perspective")][part].float().cpu().numpy()
                direction[mirrored][index] = logits["direction"][part].float().cpu().numpy()

    if adaptive:
        run(order, (False,))
        confidence = probs["query"]["perspective"].max(1)
        second = [i for i in order if confidence[i] < ADAPTIVE_TTA]
        run(second, (True,))
        uncertain = np.zeros(len(records), dtype=bool)
        uncertain[second] = True
        print(f"adaptive TTA: mirrored view for {len(second)} of {len(records)} images "
              f"(perspective confidence < {ADAPTIVE_TTA})", flush=True)
    else:
        run(order, (False, True) if tta else (False,))
    torch.cuda.synchronize()
    seconds = time.time() - started
    if classifier.adapter is not None:
        language = seconds - PROFILE["images"] - PROFILE["encoders"]
        print(f"time split: image decode+preprocess {PROFILE['images']:.0f}s, image encoders {PROFILE['encoders']:.0f}s, "
              f"Apertus forward and heads {language:.0f}s", flush=True)
    print(f"predicted {len(records)} images in {seconds:.0f}s = {len(records) / max(seconds, 1e-9):.2f} img/s ({'cached image tokens, language model only' if TOKENS else 'raw images, includes image encoding'})", flush=True)
    probs["avg"] = {d: (probs["query"][d] + probs["pooled"][d]) / 2 for d in DIMENSIONS}
    if tta:
        # Flip test-time augmentation: the mirrored view's perspective is swapped back (left<->right); mirror-invariant
        # dimensions are averaged; text dimensions keep the original view only (mirrored text is garbled).
        swap = [CLASSES["perspective"].index(MIRRORED_PERSPECTIVES.get(c, c)) for c in CLASSES["perspective"]]
        for variant in ("query", "pooled"):
            flip = probs.pop(variant + "_flip")
            merged = {}
            for d in DIMENSIONS:
                if d in TEXT_DIMENSIONS:
                    merged[d] = probs[variant][d]
                elif d == "perspective":
                    merged[d] = (probs[variant][d] + flip[d][:, swap]) / 2
                else:
                    merged[d] = (probs[variant][d] + flip[d]) / 2
            probs[variant + "_tta"] = merged
        probs["avg_tta"] = {d: (probs["query_tta"][d] + probs["pooled_tta"][d]) / 2 for d in DIMENSIONS}
        # Equivariant variants: the TTA variant with perspective from the equivariant logits (direction head).
        for variant in ("query", "pooled"):
            z = equivariant_logits(torch.from_numpy(raw[(variant, False)]), torch.from_numpy(raw[(variant, True)]),
                                   torch.from_numpy(direction[False]), torch.from_numpy(direction[True]))
            eq = dict(probs[variant + "_tta"])
            eq["perspective"] = F.softmax(z, -1).numpy()
            probs[variant + "_eq"] = eq
        if adaptive:
            # Confident images keep their single-view answer in every TTA/equivariant variant.
            for name in ("query_tta", "pooled_tta", "query_eq", "pooled_eq"):
                base = name.split("_")[0]
                probs[name] = {d: np.where(uncertain[:, None], probs[name][d], probs[base][d]) for d in DIMENSIONS}
            probs["avg_tta"] = {d: (probs["query_tta"][d] + probs["pooled_tta"][d]) / 2 for d in DIMENSIONS}
    classifier.train()
    return probs, len(records) / max(seconds, 1e-9)


@torch.no_grad()
def extract_frozen(model, processor, device, rows_by_part, out_dir, batch_size=PRED_BATCH):
    """Frozen Apertus features for the free head experiments: last-token states at 4 depths + sequence mean."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for part, (rows, mirrored) in rows_by_part.items():
        records = rows.to_dict("records")
        order = sorted(range(len(records)), key=lambda i: seq_len(records[i], mirrored))
        feats = None
        started = time.time()
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            inputs = batch_inputs(processor, device, [(records[i], mirrored) for i in index])
            states = backbone(model)(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            n = len(states) - 1
            last = inputs["attention_mask"].sum(1) - 1
            rows_i = torch.arange(len(index), device=last.device)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            parts = [states[k][rows_i, last].float() for k in (n // 2, 3 * n // 4, n - 4, n)]
            parts.append((states[n // 2].float() * mask).sum(1) / mask.sum(1))
            x = torch.cat(parts, dim=1).cpu().numpy().astype(np.float16)
            if feats is None:
                feats = np.zeros((len(records), x.shape[1]), np.float16)
            feats[index] = x
        ids = [r["image_id"] + ("_m" if mirrored else "") for r in records]
        np.savez(out_dir / f"{part}_00000.npz", ids=np.array(ids), x=feats)
        print(f"frozen features {part}: {len(records)} images in {time.time() - started:.0f}s", flush=True)


def answers_from(rows, probs):
    return {
        image_id: {d: CLASSES[d][int(probs[d][i].argmax())] for d in DIMENSIONS}
        for i, image_id in enumerate(rows["image_id"])
    }


def main(model_dir):
    import transformers
    from peft import LoraConfig, get_peft_model

    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, holdout_rows = frozen_split()
    if TOKENS_DIR:
        TOKENS.update(load_shards(sorted(Path(TOKENS_DIR).rglob("*.npz")), IMAGE_SIZE))
        keep = lambda rows: rows[rows["image_id"].isin(TOKENS)].reset_index(drop=True)
        print(f"cached token sequences: {len(TOKENS)}; train {len(train_rows)} -> {len(keep(train_rows))}, holdout {len(holdout_rows)} -> {len(keep(holdout_rows))}")
        train_rows, holdout_rows = keep(train_rows), keep(holdout_rows)
        assert len(TOKENS) and len(train_rows) and len(holdout_rows), f"no token shards at {IMAGE_SIZE}px under {TOKENS_DIR}"
    if LIMIT:
        train_rows, holdout_rows = train_rows.iloc[:LIMIT], holdout_rows.iloc[: max(16, LIMIT // 4)]
    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    build_suffix(processor.tokenizer)
    set_image_span(processor.tokenizer)
    assert not NO_VQ or (SIGLIP and TOKENS), "NO_VQ needs SIGLIP=1 and cached prompt tokens"
    assert not SIGLIP_TILES or SIGLIP_DENSE, "SIGLIP_TILES needs SIGLIP_DENSE=1 (tile tokens share the dense projector)"
    if OCR_DIR:
        load_ocr(OCR_DIR)
    print("dimension queries appended after the prompt:", repr(processor.tokenizer.decode(SUFFIX["ids"])), flush=True)
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    device = torch.device("cuda:0")
    if FROZEN_FEATS:
        dev_rows = read_part(DATA_DIR / "dev.csv")
        dev_rows = dev_rows[dev_rows["image_id"].isin(TOKENS)].reset_index(drop=True) if TOKENS else dev_rows
        mirror_rows = train_rows[[mirrorable(r) and (not TOKENS or r["image_id"] + "_m" in TOKENS) for r in train_rows.to_dict("records")]].reset_index(drop=True)
        extract_frozen(model, processor, device, {"holdout": (holdout_rows, False), "train": (train_rows, False),
                                                  "trainmirror": (mirror_rows, True), "dev": (dev_rows, False)}, OUT_DIR / "frozen_feats")
    if GRAD_CKPT:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    classifier = Classifier(model, processor)

    json.dump({"image_size": IMAGE_SIZE, "lora_r": LORA_R, "lr_lora": LR_LORA, "lr_head": LR_HEAD, "epochs": EPOCHS,
               "batch": BATCH, "accum": ACCUM, "perspective_smoothing": PERSPECTIVE_SMOOTHING, "prompt": PROMPT,
               "queries": QUERIES, "model": MODEL_REPO, "revision": MODEL_REVISION,
               "ocr": bool(OCR_DIR), "siglip": SIGLIP, "siglip_model": SIGLIP_MODEL if SIGLIP else None, "siglip_grid": SIGLIP_GRID,
               "siglip_dense": SIGLIP_DENSE, "soft_grid": SOFT_GRID, "siglip_pad": SIGLIP_PAD, "siglip_tiles": SIGLIP_TILES,
               "rare_target": RARE_TARGET, "max_repeats": MAX_REPEATS, "perspective_weight": PERSPECTIVE_WEIGHT, "synth_rate": SYNTH_RATE, "no_vq": NO_VQ, "siglip_train_blocks": SIGLIP_TRAIN_BLOCKS,
               "lr_siglip": LR_SIGLIP, "mirror_all": MIRROR_ALL,
               "fold": FOLD, "nfolds": NFOLDS, "dino": DINO, "dino_size": DINO_SIZE, "dino_train_blocks": DINO_TRAIN_BLOCKS,
               "dino_init": DINO_INIT, "pair_mirror": PAIR_MIRROR, "pair_single_weight": PAIR_SINGLE_WEIGHT,
               "pseudo_file": PSEUDO_FILE, "pseudo_weight": PSEUDO_WEIGHT, "pseudo_min_conf": PSEUDO_MIN_CONF},
              open(OUT_DIR / "run_config.json", "w"), indent=1)
    examples = training_examples(train_rows)
    if SYNTH_RATE > 0:
        synthetic = synthetic_examples(train_rows.to_dict("records"))
        examples += synthetic
        print(f"synthetic overlays: {len(synthetic)} examples "
              f"({sum(r['synth'] == 'certification_seal' for r, _ in synthetic)} seals)", flush=True)
    if PSEUDO_FILE:
        load_pseudo(PSEUDO_FILE)
        dev = read_part(DATA_DIR / "dev.csv")
        dev = dev[dev["image_id"].isin(PSEUDO) & (dev["image_id"].isin(TOKENS) if TOKENS else True)]
        dev_records = [dict(r, pseudo=True) for r in dev.to_dict("records")]
        examples += [(r, False) for r in dev_records]
        if MIRROR_ALL and not PAIR_MIRROR:
            examples += [(r, True) for r in dev_records if NO_VQ or r["image_id"] + "_m" in TOKENS]
        print(f"self-training: {len(dev_records)} dev images with teacher soft targets (weight {PSEUDO_WEIGHT}, "
              f"min confidence {PSEUDO_MIN_CONF})", flush=True)
    steps_per_epoch = max(1, len(length_batches(list(examples), BATCH, shuffle=False)) // ACCUM)  # what the loop makes
    total_steps = max(1, int(steps_per_epoch * EPOCHS))
    print(f"{len(train_rows)} train images -> {len(examples)} examples/epoch, {total_steps} optimizer steps", flush=True)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "lr": LR_LORA}, {"params": classifier.heads.parameters(), "lr": LR_HEAD}]
    adapter_params = (list(classifier.adapter.project.parameters()) + [classifier.adapter.gain]) if classifier.adapter is not None else []
    if classifier.adapter is not None and hasattr(classifier.adapter, "tile_position"):
        adapter_params.append(classifier.adapter.tile_position)
    if classifier.adapter is not None and classifier.adapter.dino is not None:
        adapter_params += list(classifier.adapter.dino_project.parameters()) + [classifier.adapter.dino_gain]
    if adapter_params:
        groups.append({"params": adapter_params, "lr": LR_ADAPTER})
    siglip_params = [q for q in classifier.adapter.encoder.parameters() if q.requires_grad] if classifier.adapter is not None else []
    if classifier.adapter is not None and classifier.adapter.dino is not None:
        siglip_params += [q for q in classifier.adapter.dino.parameters() if q.requires_grad]
    if siglip_params:
        groups.append({"params": siglip_params, "lr": LR_SIGLIP})
        adapter_params = adapter_params + siglip_params
        print(f"fine-tuning the last {SIGLIP_TRAIN_BLOCKS} SigLIP blocks: {sum(q.numel() for q in siglip_params) / 1e6:.0f}M params at lr {LR_SIGLIP}", flush=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total_steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )
    step, started, running, epoch = 0, time.time(), [], 0
    classifier.train()
    while step < total_steps:
        if epoch > 0:
            checkpoint = OUT_DIR / f"epoch{epoch}"
            model.save_pretrained(checkpoint / "adapter")
            torch.save({"query": {d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.query_heads)},
                        "pooled": {d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.pooled_heads)},
                        "direction": classifier.direction.state_dict()}, checkpoint / "heads.pt")
            if classifier.adapter is not None:
                torch.save(adapter_state(classifier.adapter), checkpoint / "visual_projector.pt")
            json.dump(json.load(open(OUT_DIR / "run_config.json")), open(checkpoint / "run_config.json", "w"), indent=1)
            print(f"checkpoint saved: {checkpoint}", flush=True)
            for callback in ON_CHECKPOINT:
                try:
                    callback(checkpoint)
                except Exception as error:
                    print("checkpoint callback failed:", type(error).__name__, str(error)[:200], flush=True)
            p_epoch, _ = predict(classifier, processor, device, holdout_rows) if EPOCH_EVAL else ({}, 0)
            for variant in p_epoch:
                score_predictions(holdout_rows, answers_from(holdout_rows, p_epoch[variant]),
                                  f"lora after epoch {epoch} of {EPOCHS} heads={variant} img{IMAGE_SIZE} lr{LR_LORA}")
        epoch += 1
        optimizer.zero_grad(set_to_none=True)
        step_before = step
        for batch_index, batch in enumerate(length_batches(examples, BATCH)):
            paired = []
            if PAIR_MIRROR:
                # Mirrors only for images with a human perspective label (the only dimension the pairing serves).
                paired = [i for i, (row, _) in enumerate(batch)
                          if row.get("perspective_source") == "human" and row.get("perspective") in CLASSES["perspective"]]
                batch = list(batch) + [(batch[i][0], True) for i in paired]
            y = torch.tensor([targets(row, mirrored) for row, mirrored in batch], device=device)
            logits = classifier(batch_inputs(processor, device, batch), batch)
            losses = []
            single_weight = PAIR_SINGLE_WEIGHT if PAIR_MIRROR else 1.0
            for variant in ("query", "pooled"):
                for k, l in enumerate(logits[variant]):
                    if (y[:, k] >= 0).any():
                        smoothing = PERSPECTIVE_SMOOTHING if DIMENSIONS[k] == "perspective" else 0.0
                        weight = single_weight * PERSPECTIVE_WEIGHT if DIMENSIONS[k] == "perspective" else 1.0
                        losses.append(weight * F.cross_entropy(l.float(), y[:, k], ignore_index=-100, label_smoothing=smoothing))
            if PSEUDO:
                for k, dimension in enumerate(DIMENSIONS):
                    positions, target = soft_targets(batch, dimension)
                    if positions:
                        index = torch.tensor(positions, device=device)
                        target = torch.from_numpy(target).to(device)
                        for variant in ("query", "pooled"):
                            log_p = F.log_softmax(logits[variant][k].float()[index], -1)
                            losses.append(PSEUDO_WEIGHT * -(target * log_p).sum(-1).mean())
            if paired:
                base = len(batch) - len(paired)
                index = torch.tensor(paired, device=device)
                k = DIMENSIONS.index("perspective")
                yp = y[index, k]
                d = logits["direction"].float()
                for variant in ("query", "pooled"):
                    l = logits[variant][k].float()
                    z = equivariant_logits(l[index], l[base:], d[index], d[base:])
                    losses.append(PERSPECTIVE_WEIGHT * F.cross_entropy(z, yp, ignore_index=-100, label_smoothing=PERSPECTIVE_SMOOTHING))
            loss = torch.stack(losses).mean() / ACCUM
            loss.backward()
            running.append(loss.item() * ACCUM)
            if (batch_index + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(lora_params + list(classifier.heads.parameters()) + adapter_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total_steps:
                    print(f"step {step}/{total_steps} | loss {np.mean(running[-80:]):.4f} | {time.time() - started:.0f}s | "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                if step >= total_steps:
                    break
        if step == step_before:
            raise RuntimeError("an epoch made no optimizer step (fewer batches than ACCUM?)")

    model.save_pretrained(OUT_DIR / "adapter")
    if classifier.adapter is not None:
        torch.save(adapter_state(classifier.adapter), OUT_DIR / "visual_projector.pt")
    torch.save({"query": {d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.query_heads)},
                "pooled": {d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.pooled_heads)},
                "direction": classifier.direction.state_dict()}, OUT_DIR / "heads.pt")
    # Upload the trained model before any prediction, so running out of credit later can never lose it.
    final = OUT_DIR / "final_model"
    final.mkdir(exist_ok=True)
    import shutil

    for name in ("heads.pt", "visual_projector.pt", "run_config.json"):
        if (OUT_DIR / name).exists():
            shutil.copy(OUT_DIR / name, final / name)
    shutil.copytree(OUT_DIR / "adapter", final / "adapter", dirs_exist_ok=True)
    for callback in ON_CHECKPOINT:
        try:
            callback(final)
        except Exception as error:
            print("final model upload failed:", type(error).__name__, str(error)[:200], flush=True)
    probs, speed = predict(classifier, processor, device, holdout_rows)
    ids = np.array(holdout_rows["image_id"].tolist())
    scores = {}
    for variant, p in probs.items():
        np.savez(OUT_DIR / f"holdout_probs_{variant}.npz", ids=ids, **p)
        metrics = score_predictions(holdout_rows, answers_from(holdout_rows, p),
                                    f"lora r{LORA_R} ep{EPOCHS} img{IMAGE_SIZE} lr{LR_LORA} heads={variant} | {speed:.2f} img/s")
        scores[variant] = {d: metrics[d]["f1_macro"] for d in list(DIMENSIONS) + ["overall"] if d in metrics}
    best = max(scores, key=lambda v: scores[v]["overall"])
    np.savez(OUT_DIR / "holdout_probs.npz", ids=ids, **probs[best])
    json.dump({"scores": scores, "best_heads": best, "img_per_s": speed}, open(OUT_DIR / "holdout_score.json", "w"), indent=1)
    print("holdout macro-F1 by head type:", {v: round(s["overall"], 4) for v, s in scores.items()}, "-> using", best, flush=True)
    for part in [p for p in os.environ.get("PREDICT", "dev").split(",") if p]:
        csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
        if not csv.exists():
            continue
        rows = read_part(csv)
        if TOKENS:
            rows = rows[rows["image_id"].isin(TOKENS)].reset_index(drop=True)
        if LIMIT:
            rows = rows.iloc[:LIMIT]
        probs, speed = predict(classifier, processor, device, rows)
        for variant, p in probs.items():
            np.savez(OUT_DIR / f"{part}_probs_{variant}.npz", ids=np.array(rows["image_id"].tolist()), **p)
        np.savez(OUT_DIR / f"{part}_probs.npz", ids=np.array(rows["image_id"].tolist()), **probs[best])
        with open(OUT_DIR / f"{part}.jsonl", "w") as out:
            for image_id, answer in answers_from(rows, probs[best]).items():
                out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")


"""Post-processing shared by calibrate.py (which picks it) and predict.py (which applies exactly the same thing).

A config (postproc.json) holds the method chosen by 2-fold cross-fitting on the holdout:
- "constraints": soft guideline/data constraints (probabilities multiplied by SOFT, not zeroed, so a rare valid
  case can still win when the model is confident);
- "method": "raw", "bias" (one additive log-bias per class) or "tau" (logit adjustment, one strength per dimension);
- the fitted biases or taus, and the train class priors used by "tau".
"""

import numpy as np



SOFT = 0.05
NO_PERSON_SUBJECTS = {"accessories", "logo", "placeholder", "energy_label"}
FOOD_CATEGORY = "Beauty & Supermarket"


def product_pool(probs, product_ids, weights):
    """Blend each image's probabilities with the mean of the OTHER images of the same product (log-linear, weight w
    per dimension). Images of one product share packaging and text language; w is fitted by cross-fit, 0 = off."""
    out = {d: probs[d].copy() for d in DIMENSIONS}
    groups = {}
    for i, pid in enumerate(product_ids):
        groups.setdefault(pid, []).append(i)
    for d in DIMENSIONS:
        w = float(weights.get(d, 0.0))
        if w == 0.0:
            continue
        for members in groups.values():
            if len(members) < 2:
                continue
            block = probs[d][members]
            total = block.sum(0)
            for k, i in enumerate(members):
                others = (total - block[k]) / (len(members) - 1)
                mixed = np.exp(np.log(block[k] + 1e-9) + w * np.log(others + 1e-9))
                out[d][i] = mixed / mixed.sum()
    return out


def constrain(probs, categories):
    """Soft constraints: nutritional_info outside Beauty & Supermarket (0/9,121 human cells in train); text_language
    none under nutritional_info (0/565); a person on accessories/logo/placeholder/energy_label (0 in train)."""
    out = {d: probs[d].copy() for d in DIMENSIONS}
    tc, tl, subj, ind = (CLASSES[d] for d in ("text_classification", "text_language", "subject", "individuals"))
    not_food = np.array([c != FOOD_CATEGORY for c in categories])
    out["text_classification"][not_food, tc.index("nutritional_info")] *= SOFT
    nutrition = out["text_classification"].argmax(1) == tc.index("nutritional_info")
    out["text_language"][nutrition, tl.index("none")] *= SOFT
    no_person = np.isin(np.array(subj)[out["subject"].argmax(1)], list(NO_PERSON_SUBJECTS))
    out["individuals"][no_person, ind.index("individual_present")] *= SOFT
    return out


def scores(probs, config):
    """Per-dimension decision scores after the configured adjustment (argmax gives the class)."""
    out = {}
    for d in DIMENSIONS:
        s = np.log(probs[d] + 1e-9)
        if config.get("method") == "bias":
            s = s + np.array(config["biases"][d])
        elif config.get("method") == "tau":
            s = s - config["taus"][d] * np.log(np.array(config["priors"][d]))
        out[d] = s
    return out


def finalize(ids, probs, categories, config, product_ids=None):
    """{image_id: {dimension: class}} with the configured product pooling, constraints and adjustment."""
    if config.get("pool") and product_ids is not None:
        probs = product_pool(probs, product_ids, config["pool"])
    if config.get("constraints"):
        probs = constrain(probs, categories)
    s = scores(probs, config)
    return {image_id: {d: CLASSES[d][int(s[d][i].argmax())] for d in DIMENSIONS} for i, image_id in enumerate(ids)}


"""OCR helper (open-weights EasyOCR, Latin script DE/FR/IT/EN/NL): reads visible text; Apertus decides the classes."""

import threading

import numpy as np
from PIL import Image as PILImage




def make_readers():
    import easyocr
    import torch

    # One reader on cuda:0 only: EasyOCR wraps its models in DataParallel(device_ids=[0]), so a reader on cuda:1 fails
    # on every image ("module must have its parameters and buffers on device cuda:0"); half the first OCR run was lost.
    return [easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu="cuda:0")]


def ocr_image(reader, path, max_side=1024):
    with PILImage.open(path) as image:
        rgb = opaque_rgb_on_white(image)
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
    results = reader.readtext(np.array(rgb), detail=1, paragraph=False)
    results.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    return [{"t": text, "c": round(float(conf), 3), "h": int(max(p[1] for p in box) - min(p[1] for p in box))}
            for box, text, conf in results]


def ocr_rows(items, readers):
    """{image_id: [ {t, c, h}, ... ]} for (image_id, path) items, one thread per GPU reader."""
    results = {}

    def worker(index, chunk):
        for image_id, path in chunk:
            try:
                results[image_id] = ocr_image(readers[index], path)
            except Exception as error:
                results[image_id] = []
                print(image_id, "OCR failed:", type(error).__name__, str(error)[:100], flush=True)

    threads = [threading.Thread(target=worker, args=(i, items[i::len(readers)])) for i in range(len(readers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# Standalone OCR worker for separate processes (EasyOCR's per-box decoding is Python, so threads serialise on the GIL).
# It repeats ocr_image() exactly: composite on white, cap the longer side at 1024 px, readtext, sort in reading order.
OCR_WORKER = r"""
import json, sys
import numpy as np
from PIL import Image
import easyocr

reader = easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu="cuda:0")
items = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as out:
    for image_id, path in items:
        try:
            with Image.open(path) as image:
                if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
                    rgb = image.convert("RGB")
                else:
                    rgba = image.convert("RGBA")
                    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    canvas.alpha_composite(rgba)
                    rgb = canvas.convert("RGB")
            scale = 1024 / max(rgb.size)
            if scale < 1:
                rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
            results = reader.readtext(np.array(rgb), detail=1, paragraph=False)
            results.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
            items_out = [{"t": t, "c": round(float(c), 3), "h": int(max(p[1] for p in b) - min(p[1] for p in b))} for b, t, c in results]
        except Exception as error:
            items_out = []
            print(image_id, "OCR failed:", type(error).__name__, str(error)[:100], flush=True)
        out.write(json.dumps([image_id, items_out]) + "\n")
        out.flush()
"""


def start_ocr_processes(items, workers, work_dir="/tmp/ocr_workers"):
    """Start `workers` OCR processes over (image_id, path) items (interleaved, so results arrive roughly in item
    order). Returns (processes, result files); each file gets one JSON line [image_id, items] per image."""
    import json
    import os
    import subprocess
    import sys

    os.makedirs(work_dir, exist_ok=True)
    # Download the EasyOCR models once here: parallel workers would race on the same temp file (seen on the L40S).
    import easyocr

    easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu=False, verbose=False)
    script = os.path.join(work_dir, "ocr_worker.py")
    open(script, "w").write(OCR_WORKER)
    processes, files = [], []
    for k in range(workers):
        chunk = os.path.join(work_dir, f"items_{k}.json")
        result = os.path.join(work_dir, f"results_{k}.jsonl")
        json.dump(items[k::workers], open(chunk, "w"))
        open(result, "w").close()
        processes.append(subprocess.Popen([sys.executable, script, chunk, result]))
        files.append(result)
    return processes, files


def collect_ocr(processes, files, sink, to_text, on_dead=None):
    """Tail the workers' result files into sink[image_id] = to_text(items) until every worker has exited."""
    import json
    import time

    handles = [open(f, "rb") for f in files]  # binary: byte offsets are exact, so a half-written line is re-read whole
    while True:
        alive = any(p.poll() is None for p in processes)
        if on_dead is not None and any(p.returncode not in (None, 0) for p in processes):
            on_dead()  # a worker crashed: its images will never get text, so fail now rather than time out
        got = False
        for handle in handles:
            while True:
                position = handle.tell()
                line = handle.readline()
                if not line.endswith(b"\n"):
                    handle.seek(position)
                    break
                image_id, items = json.loads(line.decode("utf-8"))
                sink[image_id] = to_text(items)
                got = True
        if not alive and not got:
            failed = [p.returncode for p in processes if p.returncode]
            if failed:
                print(f"OCR workers exited with errors {failed}", flush=True)
            break
        if not got:
            time.sleep(0.02)


"""Standalone inference: images -> Apertus image tokens -> one forward pass -> 6 heads -> calibrated classes.

Usage (on a GPU):
    python src/predict.py --csv <final.csv or dev.csv> --run <dir with adapter/, heads.pt, biases.json> --out <dir>

Same path as training: each image is encoded once by Apertus's fp32 vision tokenizer into its token ids, then the
LoRA-adapted Apertus reads the prompt once and the heads score all 41 classes. Writes <out>/<part>.jsonl,
<out>/<part>_probs.npz and prints images/s for encoding, for the forward pass and end to end.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch








def to_fp8(model):
    """FP8 (dynamic activation + weight, per-row scales) for the Apertus language model's linear layers only, after the
    LoRA is merged; heads and image encoders stay bf16. Ada/Hopper GPUs (L40S, H100/H200) run these on FP8 cores."""
    from torch import nn
    from torchao.quantization import quantize_

    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
        config = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    except ImportError:
        from torchao.quantization import PerRow, float8_dynamic_activation_float8_weight
        config = float8_dynamic_activation_float8_weight(granularity=PerRow())
    keep = lambda module, name: (isinstance(module, nn.Linear) and "language_model" in name and "lora_" not in name
                                 and "lm_head" not in name and module.in_features % 16 == 0 and module.out_features % 16 == 0)
    quantize_(model, config, filter_fn=keep)
    print("Apertus linear layers quantised to FP8", flush=True)


def chosen_heads(run):
    """The run's selected head variant; an epoch checkpoint (run/epochN) uses its parent run's choice."""
    for folder in (run, run.parent):
        if (folder / "holdout_score.json").exists():
            return json.load(open(folder / "holdout_score.json"))["best_heads"]
    raise FileNotFoundError(f"no holdout_score.json for {run}; set BEST_HEADS")


LAYOUT_KEYS = ("image_size", "ocr", "siglip", "siglip_dense", "no_vq", "dino", "dino_size", "dino_init", "soft_grid", "siglip_pad", "siglip_tiles", "prompt", "queries")


def predict_main(model_dir, csv, run, out, image_size=None, postproc=None):
    """run: one run directory, or a list of them (an ensemble, e.g. the K fold models): inputs (prompt tokens, OCR)
    are built once, the base model is loaded once with each run's LoRA as a named adapter, and the runs' class
    probabilities are averaged."""
    import transformers
    from peft import PeftModel

    runs = [Path(r) for r in (run if isinstance(run, (list, tuple)) else [run])]
    out = Path(out)
    configs = [json.load(open(r / "run_config.json")) if (r / "run_config.json").exists() else {} for r in runs]
    def layout(c):
        """Input-layout keys with the same defaults configure() applies (older runs lack the newer keys)."""
        # Only inputs shared by all members must match: the prompt tokens (NO_VQ) and the query layout. OCR, image
        # streams, padding and tiles are rebuilt per member by configure() (OCR text only for members trained with it).
        return {"siglip": bool(c.get("siglip")), "no_vq": bool(c.get("no_vq")), "prompt": c.get("prompt"),
                "queries": c.get("queries")}

    for r, c in zip(runs[1:], configs[1:]):
        a, b = layout(configs[0]), layout(c)
        differs = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        if differs:
            raise ValueError(f"{r} has a different input layout from {runs[0]}: {differs}")
    run, run_config = runs[0], configs[0]
    configure(run_config)
    if image_size is None:
        image_size = run_config.get("image_size", 384)
    print("image size from run config:", image_size, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_part(csv)
    if int(os.environ.get("PREDICT_LIMIT", "0")):
        rows = rows.iloc[: int(os.environ["PREDICT_LIMIT"])].reset_index(drop=True)  # speed tests only
    part = Path(csv).stem
    started = time.time()
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    set_image_span(processor.tokenizer)
    t0 = time.time()
    if run_config.get("no_vq"):
        # No Apertus VQ codes: only the prompt ids are needed (the image span is replaced by SigLIP tokens), so a
        # placeholder image gives the identical text layout and the fp32 VQ encoder never runs.
        from PIL import Image as PILImage

        dummy = "/tmp/placeholder_image.png"
        PILImage.new("RGB", (128, 128), "white").save(dummy)
        for row in rows.to_dict("records"):
            inputs = processor.apply_chat_template(conversation(dummy, context(row)), add_generation_prompt=True,
                                                   tokenize=True, return_dict=True, return_tensors="pt")
            TOKENS[row["image_id"]] = inputs["input_ids"][0].numpy().astype(np.int32)
        vision_tokenizer = None
    else:
        # With VQ tokens, flip TTA needs each image's mirror encoded too (NO_VQ mirrors on the fly).
        best = os.environ.get("BEST_HEADS") or chosen_heads(run)
        views = (False, True) if best.endswith(("_tta", "_eq")) else (False,)
        vision_tokenizer, config = load_vision_tokenizer(model_dir, "cuda:0")
        for row in rows.to_dict("records"):
            for mirrored in views:
                path = "/tmp/predict_img.jpg"
                open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=image_size))
                TOKENS[row["image_id"] + ("_m" if mirrored else "")] = encode_row(processor, vision_tokenizer, config, path, context(row))
    encode_seconds = time.time() - t0
    ocr_seconds = 0.0
    ocr_thread = None
    if any(c.get("ocr") for c in configs):  # OCR once, if any member was trained with it
        # OCR runs in the background, in the order predict() consumes images (by sequence length), so it overlaps
        # model loading, image encoding and the Apertus pass; each batch waits only for its own images' text.
        import threading

        order = sorted(rows.to_dict("records"), key=seq_len)
        workers = int(os.environ.get("OCR_WORKERS", "3"))
        ocr_timing = {"start": time.time()}
        OCR_LIVE["on"] = True
        # Separate processes (EasyOCR's per-box decoding holds the GIL, so threads barely helped: 4.2 -> 4.8 img/s).
        processes, files = start_ocr_processes([(r["image_id"], r["image_file"]) for r in order], workers)
        def collect():
            collect_ocr(processes, files, OCR_TEXT, ocr_text_from_items, on_dead=lambda: OCR_LIVE.__setitem__("dead", True))
            missing = [r["image_id"] for r in order if r["image_id"] not in OCR_TEXT]
            if missing:  # a crashed worker must fail the run loudly, not leave the model waiting 15 minutes per image
                print(f"OCR missing for {len(missing)} images", flush=True)
                OCR_LIVE["dead"] = True

        collector = threading.Thread(target=collect, daemon=True)
        collector.start()
        ocr_thread = [collector]
    # Mirrored second view only if some run's chosen heads need it (or INFER_TTA forces it on/off).
    wanted = [os.environ.get("BEST_HEADS") or chosen_heads(r) for r in runs]
    infer_tta = {"0": False, "1": True}.get(os.environ.get("INFER_TTA", ""), any(v.endswith(("_tta", "_eq")) for v in wanted))
    # Adaptive TTA threshold: env, else the published run's own setting (holdout_score.json "adaptive_tta").
    if os.environ.get("ADAPTIVE_TTA") is None:
        for r in runs:
            for folder in (r, r.parent):
                if (folder / "holdout_score.json").exists():
                    threshold = json.load(open(folder / "holdout_score.json")).get("adaptive_tta")
                    if threshold:
                        set_adaptive_tta(threshold)
                    break
    else:
        set_adaptive_tta(os.environ["ADAPTIVE_TTA"])
    set_flip_tta(infer_tta)
    del vision_tokenizer
    torch.cuda.empty_cache()

    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    probs, rates = None, []
    for k, (r, c) in enumerate(zip(runs, configs)):
        configure(c)
        name = f"run{k}"
        if k == 0:
            model = PeftModel.from_pretrained(model, str(r / "adapter"), adapter_name=name)
        else:
            model.load_adapter(str(r / "adapter"), adapter_name=name)
        model.set_adapter(name)
        model.eval()
        classifier = Classifier(model, processor)
        state = torch.load(r / "heads.pt", map_location="cuda:0")
        for d, head in zip(DIMENSIONS, classifier.query_heads):
            head.load_state_dict(state["query"][d])
        for d, head in zip(DIMENSIONS, classifier.pooled_heads):
            head.load_state_dict(state["pooled"][d])
        if "direction" in state:
            classifier.direction.load_state_dict(state["direction"])
        if classifier.adapter is not None:
            load_adapter_state(classifier.adapter, torch.load(r / "visual_projector.pt", map_location="cuda:0"))
        single = len(runs) == 1
        if single:
            model.merge_adapter()  # one model: LoRA folded into the weights (measured: 99.72% identical to unmerged)
        use_fp8 = os.environ.get("FP8") == "1" and single  # FP8 weights cannot be unmerged: single model only
        if os.environ.get("FP8") == "1" and not use_fp8:
            print("FP8 ignored for an ensemble (adapters must be unmerged between members)", flush=True)
        if use_fp8:
            to_fp8(model)
        all_probs, rate = predict(classifier, processor, torch.device("cuda:0"), rows)
        # Ensembles never merge (bf16 merge/unmerge would drift the shared base weights across members).
        rates.append(rate)
        # BEST_HEADS overrides the run's own choice: ALL_DATA runs train on their holdout, so their best_heads is picked
        # on training data; use the honest out-of-fold winner instead (e.g. avg_tta for the 4B setup).
        variant = os.environ.get("BEST_HEADS") or chosen_heads(r)
        if not infer_tta and variant not in all_probs:
            variant = variant.split("_")[0]  # same heads, single view (INFER_TTA=0)
        if variant not in all_probs:
            raise KeyError(f"best heads {variant} not produced at inference (variants: {sorted(all_probs)})")
        print(f"{r.name}: heads {variant}, {rate:.2f} img/s", flush=True)
        # Per-dimension member weights (weights.py, fitted on out-of-fold predictions) or a plain average.
        if os.environ.get("ENSEMBLE_WEIGHTS"):
            table = json.load(open(os.environ["ENSEMBLE_WEIGHTS"]))["weights"]
            names = os.environ["ENSEMBLE_NAMES"].split(",")
            assert len(names) == len(runs), f"ENSEMBLE_NAMES has {len(names)} names for {len(runs)} runs"
            member = names[k]
            # A member family with several runs (e.g. 3 fold models) shares its weight, so probabilities sum to 1.
            weight = {d: float(table[d][member]) / names.count(member) for d in DIMENSIONS}
        else:
            weight = {d: 1.0 / len(runs) for d in DIMENSIONS}
        if probs is None:
            probs = {d: all_probs[variant][d] * weight[d] for d in DIMENSIONS}
        else:
            for d in DIMENSIONS:
                probs[d] = probs[d] + all_probs[variant][d] * weight[d]
        del classifier
        torch.cuda.empty_cache()
    forward_rate = 1.0 / sum(1.0 / r for r in rates)
    if ocr_thread is not None:
        for t in ocr_thread:
            t.join()
        OCR_LIVE["on"] = False
        ocr_seconds = time.time() - ocr_timing["start"]
        print(f"OCR on {len(rows)} images finished {ocr_seconds:.0f}s after start "
              f"({os.environ.get('OCR_WORKERS', '3')} worker processes, background)", flush=True)

    # Post-processing: an explicit file, else the run's own (single run), else raw argmax for an ensemble.
    if postproc:
        config = json.load(open(postproc))
    elif len(runs) == 1 and (run / "postproc.json").exists():
        config = json.load(open(run / "postproc.json"))
    else:
        config = {"constraints": False, "method": "raw"}
    print("post-processing:", {k: config.get(k) for k in ("method", "constraints")}, flush=True)
    np.savez(out / f"{part}_probs.npz", ids=np.array(rows["image_id"].tolist()), **probs)
    answers = finalize(rows["image_id"].tolist(), probs, rows["category"].tolist(), config, rows["product_id"].tolist())
    with open(out / f"{part}.jsonl", "w") as handle:
        for image_id, answer in answers.items():
            handle.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
    total = time.time() - started
    print(json.dumps({
        "images": len(rows),
        "encode_img_per_s": round(len(rows) / encode_seconds, 2),
        "ocr_img_per_s": round(len(rows) / ocr_seconds, 2) if ocr_seconds else None,
        "models": len(runs),
        "forward_img_per_s": round(forward_rate, 2),
        "end_to_end_seconds_including_model_load": round(total),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    }))




import json
import py7zr
from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", "ensemble")
# RUNS: comma list of repo/run_name[@TOKEN_ENV] (fold models live in different accounts); default RUN_REPO/RUN_NAME.
RUNS = [item for item in os.environ.get("RUNS", f"{RUN_REPO}/{RUN_NAME}").split(",") if item]
PARTS = os.environ.get("PARTS", "dev").split(",")
OUT = Path("/root/final_out")
OUT.mkdir(parents=True, exist_ok=True)
started_all = time.time()

FINAL_SHA256 = "4b37a260c9fcc0325e8ee43ec5db1519dea7ff6ced0d918fb691c1c563506465"  # from the competition README
archive_path = DATA_DIR / "final_encrypted.bin"
if ("final" in PARTS or os.environ.get("CHECK_FINAL") == "1") and not archive_path.exists():
    raise SystemExit(f"{archive_path} is missing")
if "final" in PARTS and os.environ.get("PREDICT_LIMIT"):
    raise SystemExit("PREDICT_LIMIT is set: it would truncate the final predictions")
if archive_path.exists():
    import hashlib

    digest = hashlib.sha256()
    with open(archive_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    print("final_encrypted.bin sha256", digest.hexdigest(), "OK" if digest.hexdigest() == FINAL_SHA256 else "MISMATCH", flush=True)
    if digest.hexdigest() != FINAL_SHA256:
        raise SystemExit("final_encrypted.bin does not match the published SHA-256")
if os.environ.get("CHECK_FINAL") == "1":
    # Dry check before the passphrase exists: the archive must open and ask for a password.
    try:
        with py7zr.SevenZipFile(archive_path) as archive:
            print("archive opened without a password, entries:", archive.getnames()[:5], flush=True)
    except py7zr.exceptions.PasswordRequired as error:
        print("archive needs the passphrase as expected:", type(error).__name__, flush=True)
    raise SystemExit(0)
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
run_dirs = []
for k, item in enumerate(RUNS):
    path, _, token_env = item.partition("@")
    parts = path.split("/")
    repo, name = "/".join(parts[:2]), "/".join(parts[2:])  # owner/repo, then the run folder (may be nested: run/epoch1)
    local = Path(snapshot_download(repo, allow_patterns=[f"{name}/*"], local_dir=f"/root/runs/{k}",
                                   token=os.environ.get(token_env) if token_env else None)) / name
    run_dirs.append(local)
print("models:", [str(d) for d in run_dirs], flush=True)
if os.environ.get("ENSEMBLE_WEIGHTS_HF"):
    # ENSEMBLE_WEIGHTS_HF=repo:path.json[@TOKEN_ENV] -> per-dimension member weights fitted on out-of-fold predictions
    spec, _, token_env = os.environ["ENSEMBLE_WEIGHTS_HF"].partition("@")
    repo, path_in_repo = spec.split(":", 1)
    from huggingface_hub import hf_hub_download

    os.environ["ENSEMBLE_WEIGHTS"] = hf_hub_download(repo, path_in_repo, token=os.environ.get(token_env) if token_env else None)
    print("ensemble weights:", json.load(open(os.environ["ENSEMBLE_WEIGHTS"]))["weights"], flush=True)
if "final" in PARTS:
    final_dir = DATA_DIR / "final"
    if not (final_dir / "final.csv").exists():
        with py7zr.SevenZipFile(DATA_DIR / "final_encrypted.bin", password=os.environ["PASSPHRASE"]) as archive:
            archive.extractall(final_dir)
    print("final images:", len(read_part(final_dir / "final.csv")), flush=True)

timings = {}
for part in PARTS:
    csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
    t0 = time.time()
    predict_main(model_dir, csv, run_dirs, OUT, postproc=os.environ.get("POSTPROC") or None)
    timings[part] = round(time.time() - t0)
    TOKENS.clear()
    OCR_TEXT.clear()
    EXTRA_IDS.clear()
print("seconds per part (end to end incl. model load):", timings, flush=True)

api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT), repo_id=RUN_REPO, path_in_repo=f"{RUN_NAME}/predictions_{time.strftime('%d%H%M')}")
print("uploaded predictions; total", round(time.time() - started_all), "s")
