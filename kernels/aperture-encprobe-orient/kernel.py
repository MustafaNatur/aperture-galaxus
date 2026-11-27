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
from PIL import ImageOps
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

ENCODER = "facebook/dinov2-large"
SIZE = 224
INIT = ("Viglong/Orient-Anything", "croplargeEX2/dino_weight.pt")
STARTED = time.time()
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
P = CLASSES["perspective"]
SWAP = [P.index(MIRRORED_PERSPECTIVES.get(c, c)) for c in P]
human = lambda rows: rows[(rows.perspective_source == "human") & (rows.perspective_relevant == "true")].reset_index(drop=True)
tr, ho = human(train_rows), human(holdout_rows)
print("orient-anything", "train", len(tr), "holdout", len(ho), flush=True)
gpus = torch.cuda.device_count()
processor = AutoImageProcessor.from_pretrained(ENCODER)
models = []
for g in range(gpus):
    m = AutoModel.from_pretrained(ENCODER, dtype=torch.float16)
    m = (m.vision_model if hasattr(m, "vision_model") else m).to(f"cuda:{g}").eval()
    models.append(m)
from huggingface_hub import hf_hub_download
sd = torch.load(hf_hub_download(*INIT), map_location="cpu")
sd = {k[len("dinov2."):]: v for k, v in sd.items() if k.startswith("dinov2.")}
own = models[0].state_dict()
missing = [k for k in own if k not in sd]
unexpected = [k for k in sd if k not in own]
print("missing e.g.", missing[:4], "| unexpected e.g.", unexpected[:4], flush=True)
if missing:
    # Same architecture, renamed keys (transformers versions): pair them in order, requiring identical shapes.
    assert len(missing) == len(unexpected), (len(missing), len(unexpected))
    for m_key, u_key in zip(missing, unexpected):
        assert own[m_key].shape == sd[u_key].shape, (m_key, u_key, own[m_key].shape, sd[u_key].shape)
        sd[m_key] = sd.pop(u_key)
for m in models:
    result = m.load_state_dict({k: v.to(torch.float16) for k, v in sd.items()}, strict=False)
print("Orient Anything weights:", len(sd), "tensors; missing", len(result.missing_keys), "unexpected", len(result.unexpected_keys), flush=True)
assert not result.missing_keys, result.missing_keys[:5]
print("loaded", round(time.time() - STARTED), flush=True)


def load(path, mirrored):
    with PILImage.open(path) as image:
        image.draft("RGB", (SIZE * 2, SIZE * 2))
        rgb = opaque_rgb_on_white(image)
    rgb = ImageOps.pad(rgb, (SIZE, SIZE), color="white")  # pad, not squash: squashing changes apparent angles
    return ImageOps.mirror(rgb) if mirrored else rgb


@torch.no_grad()
def embed(g, images):
    extra = {"do_center_crop": False} if "dinov2" in ENCODER else {}
    pixels = processor(images=images, return_tensors="pt", do_resize=False, **extra)["pixel_values"]
    out = models[g](pixel_values=pixels.to(f"cuda:{g}", torch.float16))
    h = out.last_hidden_state.float()
    n = h.shape[1]
    side = int(round((n - 1) ** 0.5)) if int(round((n - 1) ** 0.5)) ** 2 == n - 1 else int(round(n ** 0.5))
    if side * side == n - 1:  # CLS + patches (DINOv2)
        cls, patches = h[:, 0], h[:, 1:]
    else:  # patches only (SigLIP), pooled from the head
        cls, patches = out.pooler_output.float(), h
    grid = patches.transpose(1, 2).reshape(h.shape[0], -1, side, side)
    grid = F.adaptive_avg_pool2d(grid, 4).flatten(1)
    return torch.cat([cls, grid], 1).cpu().numpy().astype(np.float16), cls.shape[1]


def extract(items):
    feats = [None] * len(items)
    dims = {}

    def worker(g):
        for start in range(g * 16, len(items), 16 * gpus):
            batch = items[start:start + 16]
            x, d = embed(g, [load(p, m) for p, m in batch])
            dims["cls"] = d
            for k in range(len(batch)):
                feats[start + k] = x[k]

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return np.stack(feats), dims["cls"]


t0 = time.time()
x_tr, d = extract([(f, False) for f in tr.image_file] + [(f, True) for f in tr.image_file])
y_tr = np.array([P.index(c) for c in tr.perspective] + [SWAP[P.index(c)] for c in tr.perspective])
x_ho, _ = extract([(f, False) for f in ho.image_file])
x_hm, _ = extract([(f, True) for f in ho.image_file])
y_ho = np.array([P.index(c) for c in ho.perspective])
print(f"features {x_tr.shape} in {time.time() - t0:.0f}s", flush=True)

results = {}
for name, cols in (("pooled", slice(0, d)), ("grid", slice(d, None)), ("pooled+grid", slice(0, None))):
    a, b, c = x_tr[:, cols].astype(np.float32), x_ho[:, cols].astype(np.float32), x_hm[:, cols].astype(np.float32)
    sc = StandardScaler().fit(a)
    a, b, c = sc.transform(a), sc.transform(b), sc.transform(c)
    k = min(1024, a.shape[1])
    if k < a.shape[1]:
        pca = PCA(k, random_state=0).fit(a)
        a, b, c = pca.transform(a), pca.transform(b), pca.transform(c)
    for C in (0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(a, y_tr)
        p = np.zeros((len(b), len(P))); p[:, clf.classes_] = clf.predict_proba(b)
        pm = np.zeros((len(c), len(P))); pm[:, clf.classes_] = clf.predict_proba(c)
        tta = (p + pm[:, SWAP]) / 2
        f = f1_score(y_ho, p.argmax(1), average="macro", labels=sorted(set(y_ho)))
        ft = f1_score(y_ho, tta.argmax(1), average="macro", labels=sorted(set(y_ho)))
        lr = [P.index(x) for x in MIRRORED_PERSPECTIVES]
        swaps = sum(1 for yt, yp in zip(y_ho, tta.argmax(1)) if yt in lr and yp == SWAP[yt])
        results[f"{name} C={C}"] = {"macro_f1": round(f, 4), "macro_f1_tta": round(ft, 4), "lr_swaps_tta": swaps}
        print(ENCODER, name, C, results[f"{name} C={C}"], flush=True)
json.dump({"encoder": ENCODER, "size": SIZE, "n_holdout": len(ho), "results": results}, open(WORK_DIR / "encprobe.json", "w"), indent=1)
print("done", round(time.time() - STARTED), flush=True)
