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


"""Speed, memory and cost benchmark of the inference pipeline, on one GPU, in under 10 minutes.

Usage:
    python src/bench.py --model-dir <local Apertus-v1.5-8B dir, or a hub id to download> \
        [--run <dir with adapter/ and heads.pt>] [--csv <dev.csv>] [--n 300] [--tokens-dir <cached T4 shards>] \
        [--budget 540] [--out bench.json]

Every experiment runs in its own try/except under one global time budget, and the results file is rewritten after
each experiment, so a crash, an OOM or a timeout keeps everything measured so far. Every encoder variant is checked
code by code against the unbatched strict-fp32 reference, which is the path the training tokens were made with.

  cpu_prep          prepared_jpeg (PIL decode, resize, JPEG encode): serial vs thread pool vs process pool
  shapes            distinct (h, w) after preprocessing, and how full exact-shape encoder batches get
  encode_*          vision tokenizer img/s: unbatched vs batched by exactly equal (h, w), cudnn.benchmark,
                    channels_last, TF32 (expected to flip codes), torch.compile (last, it is slow)
  lm_bs*            Apertus forward img/s and peak memory at batch 1/8/16/32, length-bucketed (and unbucketed at 16)
  end_to_end        threaded prep -> exact-shape batched encode -> bucketed forward, and $ per 100k images
  attn_*            SDPA vs flash-attention, if installed
  lora_merged       LoRA merged into the weights vs unmerged (as predict.py runs it)
"""

import argparse
import importlib.util
import json
import os
import platform
import tempfile
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PillowImage





PRICES = {"H200": 5.00, "A100": 2.50, "L40S": 1.80, "L4": 0.80}  # $ per GPU hour; L40S is matched before L4
FINAL_IMAGES = 5292
RESULTS = {}
DEADLINE = 0.0
TEMPLATE_LOCK = threading.Lock()  # fast tokenizers raise "Already borrowed" when one instance is shared by threads


def remaining():
    return DEADLINE - time.time()


def rate(images, seconds):
    return round(images / max(seconds, 1e-9), 2)


def cost_per_100k(img_per_s, price):
    return None if not img_per_s or price is None else round(100_000 / img_per_s / 3600 * price, 2)


def gpu_price(name):
    return next((price for key, price in PRICES.items() if key in name), None)


def run(name, fn, out, min_seconds=20):
    """Run one experiment; store its dict, or its error, under name. Never raises."""
    if remaining() < min_seconds:
        RESULTS[name] = {"skipped": f"time budget, {remaining():.0f}s left"}
    else:
        started = time.time()
        try:
            RESULTS[name] = fn() or {}
        except Exception as error:  # noqa: BLE001  one failing experiment must not end the job
            RESULTS[name] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}
        RESULTS[name]["seconds"] = round(time.time() - started, 1)
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    print(json.dumps({name: RESULTS[name]}, default=str), flush=True)
    Path(out).write_text(json.dumps(RESULTS, indent=2, default=str))
    return RESULTS[name]


def gb(value):
    return round(value / 2**30, 2)


# ---------------------------------------------------------------- CPU side


def prepared_size(image_file, image_size):
    """(h, w) after common.native_aspect_image, from the file header only (same arithmetic, no resize)."""
    with PillowImage.open(image_file) as image:
        width, height = image.size
    scale = image_size / (width * height) ** 0.5
    scale *= min(1.0, MAX_SIDE_FACTOR * image_size / (max(width, height) * scale))
    side = lambda n: max(PATCH_SIZE, round(n * scale / PATCH_SIZE) * PATCH_SIZE)  # noqa: E731
    return side(height), side(width)


def cpu_prep(rows, image_size):
    files = rows["image_file"].tolist()
    for f in files:  # warm the page cache so that every variant reads from memory
        Path(f).read_bytes()
    job = partial(prepared_jpeg, image_size=image_size)
    workers = min(32, os.cpu_count() or 1)
    out = {"images": len(files), "cpu_count": os.cpu_count(), "workers": workers}
    started = time.perf_counter()
    for f in files:
        job(f)
    out["serial_img_per_s"] = rate(len(files), time.perf_counter() - started)
    for label, pool in (("threads", ThreadPoolExecutor), ("processes", ProcessPoolExecutor)):
        try:
            started = time.perf_counter()
            with pool(workers) as executor:
                list(executor.map(job, files, chunksize=8))
            out[f"{label}_img_per_s"] = rate(len(files), time.perf_counter() - started)
        except Exception as error:  # noqa: BLE001
            out[f"{label}_error"] = f"{type(error).__name__}: {error}"
    return out


def shape_stats(sample_rows, csv, image_size, batch_sizes=(8, 16)):
    """How many exact-shape groups there are, in the sample and in the whole csv (as on Saturday's 5,292 images)."""
    out = {}
    with ThreadPoolExecutor(16) as executor:
        for label, files in (("sample", sample_rows["image_file"].tolist()), ("full_csv", read_part(csv)["image_file"].tolist())):
            counts = Counter(executor.map(lambda f: prepared_size(f, image_size), files))
            stats = {"images": len(files), "distinct_shapes": len(counts), "top_shapes": [[list(s), n] for s, n in counts.most_common(5)]}
            for b in batch_sizes:
                stats[f"frac_in_full_batches_of_{b}"] = round(sum(n // b * b for n in counts.values()) / max(len(files), 1), 3)
                stats[f"encoder_calls_at_{b}"] = sum(-(-n // b) for n in counts.values())
            out[label] = stats
    return out


def prepare(processor, row, path, image_size):
    """encode_row's CPU half: prompt ids with image placeholders, plus the cropped pixel tensor and its (h, w)."""
    with open(path, "wb") as handle:
        handle.write(prepared_jpeg(row["image_file"], image_size=image_size))
    with TEMPLATE_LOCK:
        inputs = processor.apply_chat_template(
            conversation(path, context(row)), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
    if len(inputs["image_sizes"]) != 1:
        raise RuntimeError("expected exactly one image per prompt")
    h, w = (int(v) for v in inputs["image_sizes"][0])
    return inputs["input_ids"][0], inputs["pixel_values"][0, :, :h, :w].contiguous(), (h, w)


def with_codes(ids, codes, config):
    """Prompt ids with each image placeholder replaced by the image's vocab id, as in imagetokens.encode_row."""
    ids = ids.clone()
    mask = ids == config.image_token_id
    if int(mask.sum()) != codes.numel():
        raise RuntimeError(f"{int(mask.sum())} image placeholders but {codes.numel()} image codes")
    ids[mask] = codes.flatten().cpu() + config.image_token_offset
    return ids.numpy().astype(np.int32)


# ---------------------------------------------------------------- vision tokenizer


@torch.no_grad()
def encode_batch(encode, pixels, device, channels_last=False):
    x = torch.stack(pixels).to(device, non_blocking=True)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", enabled=False):
        return encode(x).cpu()


def shape_batches(items, batch_size):
    """Indices grouped by exactly equal (h, w), in chunks of batch_size. No padding, so nothing perturbs the codes:
    GroupNorm, the global attention and the argmax all act per image."""
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item[2]].append(i)
    return [g[s : s + batch_size] for g in groups.values() for s in range(0, len(g), batch_size)]


def encode_all(encode, items, device, batch_size, channels_last=False):
    """Codes per item (None if the budget ran out) and img/s, after one untimed warm-up batch."""
    batches = shape_batches(items, batch_size)
    encode_batch(encode, [items[i][1] for i in batches[0]], device, channels_last)
    codes, done = [None] * len(items), 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    for index in batches:
        if remaining() < 15:
            break
        for i, c in zip(index, encode_batch(encode, [items[i][1] for i in index], device, channels_last)):
            codes[i] = c
        done += len(index)
    torch.cuda.synchronize()
    return codes, rate(done, time.perf_counter() - started), done


def flips(codes, reference):
    pairs = [(c, r) for c, r in zip(codes, reference) if c is not None and r is not None]
    changed = sum(int((c != r).sum()) for c, r in pairs)
    total = sum(r.numel() for _, r in pairs)
    return {
        "images_compared": len(pairs),
        "code_flip_rate": round(changed / max(total, 1), 6),
        "images_with_flips": sum(bool((c != r).any()) for c, r in pairs),
        "identical": changed == 0 and len(pairs) > 0,
    }


def encode_variant(state, encode, batch_size, label, channels_last=False):
    subset = state["variant_idx"]
    items = [state["items"][i] for i in subset]
    codes, img_s, done = encode_all(encode, items, state["device"], batch_size, channels_last)
    out = {"batch_size": batch_size, "images": done, "img_per_s": img_s, **flips(codes, [state["ref"][i] for i in subset])}
    out["speedup_vs_unbatched"] = round(img_s / max(state["ref_rate"], 1e-9), 2)
    out["peak_gb"] = gb(torch.cuda.max_memory_allocated())
    state["variants"][label] = out
    return out


# ---------------------------------------------------------------- language model


def head_logits(output):
    """The classifier's logits as one flat list, whether it returns a list of heads or a dict of head lists."""
    if isinstance(output, dict):
        return [logits for heads in output.values() for logits in heads]
    return list(output)


@torch.no_grad()
def lm_forward(classifier, device, pad_id, records, batch_size, bucketed=True, warmup=True):
    """Timed forward passes (heads, softmax and copy to CPU included, like predict) over cached token ids."""
    examples = [(r, False) for r in records]
    batches = length_batches(list(examples), batch_size, shuffle=False) if bucketed else [
        examples[i : i + batch_size] for i in range(0, len(examples), batch_size)
    ]
    suffix = 0 if SUFFIX.get("ids") is None else len(SUFFIX["ids"])  # dimension queries appended by token_batch
    lengths = {r["image_id"]: len(TOKENS[r["image_id"]]) + suffix for r in records}
    real = sum(lengths.values())
    padded = sum(len(b) * max(lengths[r["image_id"]] for r, _ in b) for b in batches)
    if warmup:
        torch.cuda.reset_peak_memory_stats()
        classifier(token_batch(device, batches[0], pad_id))
    torch.cuda.synchronize()
    started, done, tokens = time.perf_counter(), 0, 0
    for batch in batches:
        if remaining() < 10:
            break
        for logits in head_logits(classifier(token_batch(device, batch, pad_id))):
            logits.float().softmax(-1).cpu()
        done += len(batch)
        tokens += sum(lengths[r["image_id"]] for r, _ in batch)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return {
        "batch_size": batch_size,
        "bucketed": bucketed,
        "images": done,
        "img_per_s": rate(done, seconds),
        "tokens_per_s": round(tokens / max(seconds, 1e-9)),
        "mean_len": round(real / len(records), 1),
        "padding_frac": round(1 - real / padded, 4),
        "peak_gb": gb(torch.cuda.max_memory_allocated()),
        "peak_reserved_gb": gb(torch.cuda.max_memory_reserved()),
    }


@torch.no_grad()
def head_argmax(classifier, device, pad_id, records):
    logits = head_logits(classifier(token_batch(device, [(r, False) for r in records], pad_id)))
    return torch.stack([l.float().argmax(-1).cpu() for l in logits])


def set_attention(model, implementation):
    """Switch the language model's attention kernel; returns the implementation the text config now reports."""
    language_model = backbone(model).language_model
    try:
        language_model.set_attn_implementation(implementation)
    except Exception:  # noqa: BLE001  older transformers: the attention layers read config._attn_implementation
        language_model.config._attn_implementation = implementation
    return language_model.config._attn_implementation


def load_language_model(model_dir, run_dir, processor):
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model

    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if run_dir:
        model = PeftModel.from_pretrained(model, Path(run_dir) / "adapter")
    else:  # same shape and cost as the trained adapter (B starts at zero)
        model = get_peft_model(model, LoraConfig(
            r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, bias="none",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)",
        ))
    model.eval()
    classifier = Classifier(model, processor).eval()
    heads = "initialised from lm_head (speed is the same)"
    if run_dir:
        try:  # heads.pt has been {dimension: state} and may become one heads state_dict; speed does not depend on it
            state = torch.load(Path(run_dir) / "heads.pt", map_location="cuda:0")
            if set(state) == {"query", "pooled"}:
                for kind in ("query", "pooled"):
                    for d, head in zip(DIMENSIONS, getattr(classifier, f"{kind}_heads")):
                        head.load_state_dict(state[kind][d])
            elif set(state) == set(DIMENSIONS) and len(classifier.heads) == len(DIMENSIONS):
                for d, head in zip(DIMENSIONS, classifier.heads):
                    head.load_state_dict(state[d])
            else:
                classifier.heads.load_state_dict(state)
            heads = "trained"
        except Exception as error:  # noqa: BLE001
            heads = f"not loaded ({type(error).__name__}: {error})"[:200]
    return classifier, heads


# ---------------------------------------------------------------- end to end


def end_to_end(state, classifier, encode, lm_batch, enc_cfg, price):
    """Wall clock from image files to class probabilities, models already loaded. CPU prep runs in threads while the
    GPU encodes each exact-shape bucket as soon as it is full; then the length-bucketed forward pass with heads."""
    rows, processor, config, device = state["rows"], state["processor"], state["config"], state["device"]
    records = rows.to_dict("records")
    batch_size, channels_last = enc_cfg["batch_size"], enc_cfg.get("channels_last", False)
    torch.backends.cudnn.benchmark = enc_cfg.get("cudnn_benchmark", False)
    items, codes, buckets = [None] * len(records), [None] * len(records), defaultdict(list)

    def flush(index):
        for i, c in zip(index, encode_batch(encode, [items[i][1] for i in index], device, channels_last)):
            codes[i] = c

    def job(i):
        return i, *prepare(processor, records[i], f"{state['tmp']}/e2e_{i}.jpg", state["image_size"])

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as executor:
        for i, ids, pixels, size in executor.map(job, range(len(records))):
            items[i] = (ids, pixels, size)
            buckets[size].append(i)
            if len(buckets[size]) == batch_size:
                flush(buckets.pop(size))
        for index in buckets.values():
            flush(index)
    for i, record in enumerate(records):
        TOKENS[record["image_id"]] = with_codes(items[i][0], codes[i], config)
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    forward = lm_forward(classifier, device, state["pad_id"], records, lm_batch, warmup=False)
    seconds = time.perf_counter() - started
    if forward["images"] < len(records):
        raise RuntimeError(f"time budget ran out after {forward['images']} of {len(records)} forward passes")
    torch.backends.cudnn.benchmark = False
    img_s = rate(len(records), seconds)
    out = {
        "images": len(records),
        "encoder": enc_cfg,
        "lm_batch": lm_batch,
        "img_per_s": img_s,
        "prep_and_encode_img_per_s": rate(len(records), encoded - started),
        "forward_img_per_s": forward["img_per_s"],
        "peak_gb": gb(torch.cuda.max_memory_allocated()),
        "usd_per_100k": cost_per_100k(img_s, price),
        "minutes_for_final_5292": round(FINAL_IMAGES / max(img_s, 1e-9) / 60, 1),
    }
    if state.get("ref"):
        out["codes_vs_reference"] = flips(codes, state["ref"])
    return out


# ---------------------------------------------------------------- main


def main(args):
    global DEADLINE
    DEADLINE = time.time() + args.budget
    import transformers

    model_dir = args.model_dir
    if not Path(model_dir).is_dir():
        from huggingface_hub import snapshot_download

        started = time.time()
        model_dir = snapshot_download(model_dir)
        RESULTS["download_seconds"] = round(time.time() - started)
    csv = Path(args.csv) if args.csv else DATA_DIR / "dev.csv"
    rows = read_part(csv)
    rows = rows.sample(n=min(args.n, len(rows)), random_state=SEED).reset_index(drop=True)
    records = rows.to_dict("records")
    out = args.out

    # CPU experiments first: the process pool must fork before CUDA is initialised.
    run("cpu_prep", lambda: cpu_prep(rows, args.image_size), out)
    run("shapes", lambda: shape_stats(rows, csv, args.image_size), out)

    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    price = args.price if args.price is not None else gpu_price(name)
    RESULTS["env"] = {
        "gpu": name, "gpu_memory_gb": gb(torch.cuda.get_device_properties(0).total_memory), "usd_per_hour": price,
        "torch": torch.__version__, "transformers": transformers.__version__, "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(), "flash_attn_installed": importlib.util.find_spec("flash_attn") is not None,
        "images": len(rows), "image_size": args.image_size,
    }
    state = {"rows": rows, "device": device, "image_size": args.image_size, "tmp": tempfile.mkdtemp(), "variants": {}}
    state["processor"] = transformers.AutoProcessor.from_pretrained(model_dir)

    # ---- (a) and (b): vision tokenizer
    def load_encoder():
        started = time.time()
        state["vt"], state["config"] = load_vision_tokenizer(model_dir, device)
        torch.backends.cudnn.benchmark = False
        return {"load_seconds": round(time.time() - started, 1), "memory_gb": gb(torch.cuda.memory_allocated()),
                "dtype": str(next(state["vt"].parameters()).dtype)}

    run("encoder_load", load_encoder, out)

    def prepare_items():
        processor = state["processor"]
        job = lambda i: prepare(processor, records[i], f"{state['tmp']}/{i}.jpg", args.image_size)  # noqa: E731
        started = time.perf_counter()
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as executor:
            state["items"] = list(executor.map(job, range(len(records))))
        return {"threaded_prepare_img_per_s": rate(len(records), time.perf_counter() - started)}

    run("cpu_prepare_template", prepare_items, out)

    def unbatched_reference():
        state["ref"], state["ref_rate"], done = encode_all(state["vt"].encode, state["items"], device, 1)
        n = min(args.variant_n, len(state["items"]))
        state["variant_idx"] = [i for i in range(n) if state["ref"][i] is not None]
        result = {"images": done, "img_per_s": state["ref_rate"], "peak_gb": gb(torch.cuda.max_memory_allocated())}
        state["variants"]["b1"] = {"batch_size": 1, "img_per_s": state["ref_rate"], "identical": True}
        if args.tokens_dir:  # do this GPU's strict-fp32 codes match the cached (T4) training-time tokens?
            cache = load_shards(sorted(Path(args.tokens_dir).rglob("*.npz")))
            same, compared, positions, differing = 0, 0, 0, 0
            for record, item, codes in zip(records, state["items"], state["ref"]):
                cached = cache.get(record["image_id"])
                if cached is None or codes is None:
                    continue
                mine = with_codes(item[0], codes, state["config"])
                compared += 1
                same += int(np.array_equal(mine, cached))
                if len(mine) == len(cached):
                    positions += len(mine)
                    differing += int((mine != cached).sum())
            result["vs_cached_tokens"] = {"compared": compared, "identical_sequences": same,
                                          "token_diff_rate": round(differing / max(positions, 1), 6)}
        return result

    run("encode_unbatched", unbatched_reference, out)

    def encode_row_check():
        k = min(32, len(records))
        started = time.perf_counter()
        sequences = [encode_row(state["processor"], state["vt"], state["config"], f"{state['tmp']}/{i}.jpg", context(records[i]))
                     for i in range(k)]
        seconds = time.perf_counter() - started
        same = sum(np.array_equal(s, with_codes(state["items"][i][0], state["ref"][i], state["config"])) for i, s in enumerate(sequences))
        return {"images": k, "img_per_s_current_path": rate(k, seconds), "identical_to_bench_path": f"{same}/{k}"}

    run("encode_row_check", encode_row_check, out)

    for b in args.encode_batches:
        run(f"encode_batched_b{b}", lambda b=b: encode_variant(state, state["vt"].encode, b, f"b{b}"), out)

    def best_exact_batch():
        exact = {k: v for k, v in state["variants"].items() if v.get("identical") and v.get("img_per_s")}
        return max(exact.values(), key=lambda v: v["img_per_s"])["batch_size"] if exact else 1

    def with_flag(label, setter):
        def experiment():
            setter(True)
            try:
                return encode_variant(state, state["vt"].encode, best_exact_batch(), label)
            finally:
                setter(False)
        return experiment

    def cudnn_benchmark(on):
        torch.backends.cudnn.benchmark = on

    def tf32(on):
        torch.backends.cudnn.allow_tf32 = on
        torch.backends.cuda.matmul.allow_tf32 = on

    run("encode_cudnn_benchmark", with_flag("cudnn_benchmark", cudnn_benchmark), out)

    def channels_last():
        vt = state["vt"]
        vt.to(memory_format=torch.channels_last)
        try:
            return encode_variant(state, vt.encode, best_exact_batch(), "channels_last", channels_last=True)
        finally:
            vt.to(memory_format=torch.contiguous_format)

    run("encode_channels_last", channels_last, out)
    run("encode_tf32", with_flag("tf32", tf32), out)

    variants = state["variants"]
    exact = [(label, v) for label, v in variants.items() if v.get("identical") and v.get("img_per_s")]
    label, best = max(exact, key=lambda lv: lv[1]["img_per_s"]) if exact else ("b1", {"batch_size": 1})
    enc_cfg = {"batch_size": best["batch_size"], "cudnn_benchmark": label == "cudnn_benchmark",
               "channels_last": label == "channels_last", "img_per_s": best.get("img_per_s")}
    RESULTS["best_exact_encoder"] = enc_cfg
    state.pop("vt", None)
    torch.cuda.empty_cache()

    # ---- (c), (d): language model
    def load_lm():
        started = time.time()
        state["classifier"], heads = load_language_model(model_dir, args.run, state["processor"])
        tokenizer = state["processor"].tokenizer
        state["pad_id"] = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        state.setdefault("config", state["classifier"].model.config)
        source = "bench encoder"
        for record, item, codes in zip(records, state.get("items") or [], state.get("ref") or []):
            if codes is not None:
                TOKENS[record["image_id"]] = with_codes(item[0], codes, state["config"])
        missing = [r for r in records if r["image_id"] not in TOKENS]
        if missing and args.tokens_dir:
            cache = load_shards(sorted(Path(args.tokens_dir).rglob("*.npz")))
            TOKENS.update({r["image_id"]: cache[r["image_id"]] for r in missing if r["image_id"] in cache})
            source += " + cached shards"
        missing = [r for r in records if r["image_id"] not in TOKENS]
        if missing:  # speed only: random ids of a typical length
            rng = np.random.default_rng(SEED)
            for r in missing:
                TOKENS[r["image_id"]] = rng.integers(1000, 50_000, int(rng.integers(680, 740))).astype(np.int32)
            source += f" + {len(missing)} synthetic"
        return {"load_seconds": round(time.time() - started, 1), "memory_gb": gb(torch.cuda.memory_allocated()),
                "adapter": "trained" if args.run else "fresh LoRA (same cost)", "heads": heads, "token_source": source}

    run("lm_load", load_lm, out)
    lm_rates, lm_batch = {}, None
    if "classifier" in state:
        classifier, pad_id = state["classifier"], state["pad_id"]
        for b in args.lm_batches:
            subset = records[: min(64, len(records))] if b == 1 else records
            result = run(f"lm_bs{b}", lambda b=b, s=subset: lm_forward(classifier, device, pad_id, s, b), out)
            if result.get("img_per_s"):
                lm_rates[b] = result["img_per_s"]
                result["lm_only_usd_per_100k"] = cost_per_100k(result["img_per_s"], price)
        run("lm_bs16_unbucketed", lambda: lm_forward(classifier, device, pad_id, records, 16, bucketed=False), out)
        lm_batch = max(lm_rates, key=lm_rates.get) if lm_rates else 16

        # ---- (e) end to end, with the encoder inside the loaded model
        def e2e():
            vt = backbone(classifier.model).vision_tokenizer
            if next(vt.parameters()).dtype != torch.float32:
                raise RuntimeError("the vision tokenizer inside the loaded model is not fp32")
            return end_to_end(state, classifier, vt.encode, lm_batch, enc_cfg, price)

        run("end_to_end", e2e, out, min_seconds=40)

        # ---- (d) attention kernels
        probe = records[: min(lm_batch, len(records))]
        reference_argmax = None
        try:
            reference_argmax = head_argmax(classifier, device, pad_id, probe)
        except Exception:  # noqa: BLE001
            pass
        candidates = ["sdpa", "flash_attention_2"]
        if importlib.util.find_spec("kernels") is not None:
            candidates.append("kernels-community/flash-attn")
        for implementation in candidates:
            def attention(implementation=implementation):
                if implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
                    return {"skipped": "flash_attn not installed"}
                active = set_attention(classifier.model, implementation)
                try:
                    result = {"active_implementation": active, **lm_forward(classifier, device, pad_id, records, lm_batch)}
                    if reference_argmax is not None:
                        same = head_argmax(classifier, device, pad_id, probe) == reference_argmax
                        result["head_argmax_agreement_vs_sdpa"] = round(same.float().mean().item(), 4)
                    return result
                finally:
                    set_attention(classifier.model, "sdpa")
            run(f"attn_{implementation.replace('/', '_')}", attention, out)

        def lora_merged():
            if not hasattr(classifier.model, "merge_and_unload"):
                return {"skipped": "model is not a PeftModel"}
            before = head_argmax(classifier, device, pad_id, probe)
            classifier.model = classifier.model.merge_and_unload()
            result = lm_forward(classifier, device, pad_id, records, lm_batch)
            result["head_argmax_agreement_vs_unmerged"] = round((head_argmax(classifier, device, pad_id, probe) == before).float().mean().item(), 4)
            if lm_rates.get(lm_batch):
                result["speedup_vs_unmerged"] = round(result["img_per_s"] / lm_rates[lm_batch], 3)
            return result

        run("lora_merged", lora_merged, out)

        # ---- (b) torch.compile of the encoder, last because each new shape compiles anew
        def compiled_encoder():
            items, ref = state.get("items"), state.get("ref")
            if not items or not ref:
                return {"skipped": "no reference codes"}
            vt = backbone(classifier.model).vision_tokenizer
            groups = defaultdict(list)
            for i, item in enumerate(items):
                if ref[i] is not None:
                    groups[item[2]].append(i)
            largest = sorted(groups.values(), key=len, reverse=True)[:2]
            b = max(1, min(enc_cfg["batch_size"], len(largest[0])))
            compiled = torch.compile(vt.encode, dynamic=False)
            result = {"batch_size": b, "shapes": [list(items[g[0]][2]) for g in largest], "compile_seconds": []}
            eager_s = compiled_s = 0.0
            n, codes = 0, [None] * len(items)
            for group in largest:
                batches = [group[s : s + b] for s in range(0, len(group) // b * b, b)] or [group]
                started = time.perf_counter()
                encode_batch(compiled, [items[i][1] for i in batches[0]], device)
                result["compile_seconds"].append(round(time.perf_counter() - started, 1))
                for index in batches:
                    if remaining() < 15:
                        break
                    pixels = [items[i][1] for i in index]
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    encode_batch(vt.encode, pixels, device)
                    t2 = time.perf_counter()
                    for i, c in zip(index, encode_batch(compiled, pixels, device)):
                        codes[i] = c
                    eager_s += t2 - t
                    compiled_s += time.perf_counter() - t2
                    n += len(index)
            result.update({"images": n, "eager_img_per_s": rate(n, eager_s), "compiled_img_per_s": rate(n, compiled_s),
                           **flips(codes, ref)})
            return result

        run("encode_torch_compile", compiled_encoder, out, min_seconds=60)

    # ---- summary
    e2e_result = RESULTS.get("end_to_end", {})
    enc, lm16 = RESULTS.get("encode_row_check", {}).get("img_per_s_current_path"), lm_rates.get(16)
    current = round(1 / (1 / enc + 1 / lm16), 2) if enc and lm16 else None
    RESULTS["summary"] = {
        "gpu": name, "usd_per_hour": price,
        "best_exact_encoder": enc_cfg, "best_lm_batch": lm_batch,
        "lm_img_per_s": lm_rates,
        "end_to_end_img_per_s": e2e_result.get("img_per_s"),
        "end_to_end_usd_per_100k": e2e_result.get("usd_per_100k"),
        "current_predict_py_estimate_img_per_s": current,
        "current_predict_py_usd_per_100k": cost_per_100k(current, price),
        "load_seconds": (RESULTS.get("encoder_load", {}).get("load_seconds"), RESULTS.get("lm_load", {}).get("load_seconds")),
        "peak_gb_end_to_end": e2e_result.get("peak_gb"),
        "total_seconds": round(time.time() - (DEADLINE - args.budget)),
    }
    print(json.dumps({"summary": RESULTS["summary"]}, default=str), flush=True)
    Path(out).write_text(json.dumps(RESULTS, indent=2, default=str))




import argparse as _argparse
from huggingface_hub import HfApi, snapshot_download
from kaggle.api.kaggle_api_extended import KaggleApi

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
os.environ["KAGGLE_API_TOKEN"] = os.environ.get("KAGGLE_TOKEN_ROMANZHUZHGOV", os.environ.get("KAGGLE_API_TOKEN", ""))
kaggle_api = KaggleApi()
kaggle_api.authenticate()
kaggle_api.kernels_output("romanzhuzhgov/aperture-tokens-b", path="/root/tokcheck")
tokens_dir = str(sorted(Path("/root/tokcheck").rglob("*.npz"))[0].parent)
args = _argparse.Namespace(model_dir=model_dir, run="", csv=str(DATA_DIR / "train.csv"), n=300, variant_n=160, image_size=384,
                           encode_batches=[4, 8, 16], lm_batches=[1, 8, 16, 32], tokens_dir=tokens_dir, price=None,
                           budget=float(os.environ.get("BUDGET", "600")), out="/root/bench.json")
try:
    main(args)
finally:
    api = HfApi()
    repo = os.environ.get("RUN_REPO", "krp060/aperture-bench")
    api.create_repo(repo, private=True, exist_ok=True)
    if Path("/root/bench.json").exists():
        api.upload_file(path_or_fileobj="/root/bench.json", path_in_repo=f"bench_{time.strftime('%H%M')}.json", repo_id=repo)
        print(open("/root/bench.json").read())
