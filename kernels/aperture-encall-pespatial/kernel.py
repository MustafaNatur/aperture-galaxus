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


import json
import threading
import time

import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ENCODER, SIZE, KIND = "vit_pe_spatial_large_patch14_448.fb|vit_pe_spatial_large_patch14_448|vit_pe_spatial_base_patch16_512.fb", 448, "timm"
STARTED = time.time()
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
gpus = torch.cuda.device_count()
MEAN, STD = {"timm": ([0.5] * 3, [0.5] * 3), "siglip": ([0.5] * 3, [0.5] * 3), "dino": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
             "internvit": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}[KIND]
models = []
if KIND == "timm":
    import timm
    candidates = [c for c in ENCODER.split("|")]
    available = set(timm.list_pretrained())
    chosen = next((c for c in candidates if c in available), None)
    print("timm candidates", candidates, "->", chosen, flush=True)
    assert chosen, [c for c in available if "pe_" in c][:20]
    ENCODER = chosen
for g in range(gpus):
    if KIND == "timm":
        m = timm.create_model(ENCODER, pretrained=True, num_classes=0).half()
        models.append(m.to(f"cuda:{g}").eval())
        continue
    if KIND == "internvit":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(ENCODER, torch_dtype=torch.float16, trust_remote_code=True)
    else:
        from transformers import AutoModel
        m = AutoModel.from_pretrained(ENCODER, dtype=torch.float16)
        m = m.vision_model if hasattr(m, "vision_model") else m
    models.append(m.to(f"cuda:{g}").eval())
print(ENCODER, "loaded", round(time.time() - STARTED), flush=True)
if KIND == "timm":
    MEAN, STD = list(models[0].pretrained_cfg["mean"]), list(models[0].pretrained_cfg["std"])
mean = torch.tensor(MEAN).view(1, 3, 1, 1); std = torch.tensor(STD).view(1, 3, 1, 1)


def load(path):
    from PIL import ImageOps
    with PILImage.open(path) as image:
        image.draft("RGB", (SIZE * 2, SIZE * 2))
        rgb = opaque_rgb_on_white(image)
    return ImageOps.pad(rgb, (SIZE, SIZE), color="white")


@torch.no_grad()
def embed(g, images):
    x = torch.stack([torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1) for im in images])
    x = ((x - mean) / std).to(f"cuda:{g}", torch.float16)
    if KIND == "timm":
        h = models[g].forward_features(x).float()
        prefix = getattr(models[g], "num_prefix_tokens", 1)
        cls = h[:, 0] if prefix else h.mean(1)
        patches = h[:, prefix:]
        side = int(round(patches.shape[1] ** 0.5))
        grid = patches[:, : side * side].transpose(1, 2).reshape(h.shape[0], -1, side, side)
        grid = F.adaptive_avg_pool2d(grid, 4).flatten(1)
        return torch.cat([cls, grid], 1).cpu().numpy().astype(np.float16)
    out = models[g](pixel_values=x)
    h = out.last_hidden_state.float()
    n = h.shape[1]
    root = int(round((n - 1) ** 0.5))
    if root * root == n - 1:
        cls, patches, side = h[:, 0], h[:, 1:], root
    else:
        side = int(round(n ** 0.5)); patches = h[:, : side * side]
        cls = out.pooler_output.float() if getattr(out, "pooler_output", None) is not None else patches.mean(1)
    grid = patches.transpose(1, 2).reshape(h.shape[0], -1, side, side)
    grid = F.adaptive_avg_pool2d(grid, 4).flatten(1)
    return torch.cat([cls, grid], 1).cpu().numpy().astype(np.float16)


def extract(files):
    feats = [None] * len(files)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(4)

    def worker(g):
        for start in range(g * 16, len(files), 16 * gpus):
            batch = files[start:start + 16]
            x = embed(g, list(pool.map(load, batch)))
            for k in range(len(batch)):
                feats[start + k] = x[k]

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(gpus)]
    for t in threads: t.start()
    for t in threads: t.join()
    return np.stack(feats)


t0 = time.time()
x_tr = extract(train_rows.image_file.tolist()).astype(np.float32)
x_ho = extract(holdout_rows.image_file.tolist()).astype(np.float32)
print(f"features {x_tr.shape} in {time.time() - t0:.0f}s", flush=True)
sc = StandardScaler().fit(x_tr); x_tr, x_ho = sc.transform(x_tr), sc.transform(x_ho)
pca = PCA(min(768, x_tr.shape[1]), random_state=0).fit(x_tr); x_tr, x_ho = pca.transform(x_tr), pca.transform(x_ho)
results = {}
for d in DIMENSIONS:
    mtr = ((train_rows[f"{d}_source"] == "human") & (train_rows[f"{d}_relevant"] == "true")).to_numpy()
    mho = ((holdout_rows[f"{d}_source"] == "human") & (holdout_rows[f"{d}_relevant"] == "true")).to_numpy()
    clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(x_tr[mtr], train_rows[d].to_numpy()[mtr])
    y = holdout_rows[d].to_numpy()[mho]
    results[d] = round(f1_score(y, clf.predict(x_ho[mho]), average="macro", labels=sorted(set(y))), 4)
    print(ENCODER, d, results[d], flush=True)
results["overall"] = round(float(np.mean([results[d] for d in DIMENSIONS])), 4)
print(ENCODER, "overall", results["overall"], flush=True)
json.dump({"encoder": ENCODER, "size": SIZE, "results": results}, open(WORK_DIR / "encall.json", "w"), indent=1)
print("done", round(time.time() - STARTED), flush=True)
