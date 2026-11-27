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
import subprocess
import sys
import zipfile
from pathlib import Path

DATA = Path("/data/galaxus")
if not (DATA / "train.csv").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "competitions", "download", "-c", "hackapertus-galaxus", "-p", str(DATA), "-q"], check=True)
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
"""

import time

import numpy as np

MODEL_REPO = "cpral/Apertus-V1.5-8B-ungated"
MODEL_REVISION = "edf1139d1f62a4884604c1333f88e119544bf61a"
OFFICIAL_REPO = "swiss-ai/Apertus-v1.5-8B"
OFFICIAL_REVISION = "1519de0ae7f3d114879291810a58259966f64c99"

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
EPOCHS = float(os.environ.get("EPOCHS", "2"))
LIMIT = int(os.environ.get("LIMIT", "0"))
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "384"))
BATCH = int(os.environ.get("BATCH", "4"))
ACCUM = int(os.environ.get("ACCUM", "4"))
LR_LORA = float(os.environ.get("LR_LORA", "1e-4"))
LR_HEAD = float(os.environ.get("LR_HEAD", "1e-3"))
LORA_R = int(os.environ.get("LORA_R", "16"))
RARE_TARGET, MAX_REPEATS = 200, 3
OUT_DIR = Path(os.environ.get("OUT_DIR", "/data/run"))


def context(row):
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


def targets(row, mirrored=False):
    """Class index per dimension for human labels, -100 elsewhere."""
    out = []
    for dimension in DIMENSIONS:
        value = row[dimension]
        if mirrored and dimension == "perspective":
            value = MIRRORED_PERSPECTIVES[value]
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
        if mirrorable(row):
            examples.append((row, True))
    return examples


class Classifier(nn.Module):
    """Apertus (with LoRA) plus six heads initialised from its own lm_head rows for the class names."""

    def __init__(self, model, processor):
        super().__init__()
        self.model = model
        tokenizer = processor.tokenizer
        lm_head = model.get_output_embeddings().weight.detach().float()
        self.heads = nn.ModuleList()
        for dimension in DIMENSIONS:
            rows = []
            for name in CLASSES[dimension]:
                ids = tokenizer(" " + name.replace("_", " "), add_special_tokens=False)["input_ids"]
                rows.append(lm_head[ids].mean(0))
            head = nn.Linear(lm_head.shape[1], len(CLASSES[dimension]), bias=True)
            with torch.no_grad():
                head.weight.copy_(torch.stack(rows))
                head.bias.zero_()
            self.heads.append(head.to(lm_head.device))

    def forward(self, inputs):
        output = self.model(**inputs, output_hidden_states=True, use_cache=False)
        hidden = output.hidden_states[-1]
        last = inputs["attention_mask"].sum(1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
        return [head(pooled.to(head.weight.device)) for head in self.heads]


def batch_inputs(processor, device, batch, image_dir="/tmp/train_imgs"):
    """Tokenised, right-padded batch of chats for (row, mirrored) pairs."""
    os.makedirs(image_dir, exist_ok=True)
    conversations = []
    for i, (row, mirrored) in enumerate(batch):
        path = f"{image_dir}/{os.getpid()}_{i}.jpg"
        open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=IMAGE_SIZE))
        conversations.append([
            {"role": "system", "content": TASK_PROMPT},
            {"role": "user", "content": [{"type": "image", "url": path}, {"type": "text", "text": context(row)}]},
        ])
    processor.tokenizer.padding_side = "right"
    inputs = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True
    )
    return inputs.to(device)


@torch.no_grad()
def predict(classifier, processor, device, rows, batch_size=8):
    """Class probabilities per dimension for rows (unmirrored)."""
    classifier.eval()
    records = rows.to_dict("records")
    probs = {d: [] for d in DIMENSIONS}
    started = time.time()
    for start in range(0, len(records), batch_size):
        batch = [(row, False) for row in records[start : start + batch_size]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = classifier(batch_inputs(processor, device, batch, "/tmp/pred_imgs"))
        for d, l in zip(DIMENSIONS, logits):
            probs[d].append(F.softmax(l.float(), -1).cpu().numpy())
    seconds = time.time() - started
    print(f"predicted {len(records)} images in {seconds:.0f}s = {len(records) / max(seconds, 1e-9):.2f} img/s", flush=True)
    classifier.train()
    return {d: np.concatenate(v) for d, v in probs.items()}, len(records) / max(seconds, 1e-9)


def answers_from(rows, probs):
    return {
        image_id: {d: CLASSES[d][int(probs[d][i].argmax())] for d in DIMENSIONS}
        for i, image_id in enumerate(rows["image_id"])
    }


def main(model_dir):
    import transformers
    from peft import LoraConfig, get_peft_model

    random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, holdout_rows = frozen_split()
    if LIMIT:
        train_rows, holdout_rows = train_rows.iloc[:LIMIT], holdout_rows.iloc[: max(16, LIMIT // 4)]
    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    device = torch.device("cuda:0")
    classifier = Classifier(model, processor)

    examples = training_examples(train_rows)
    steps_per_epoch = math.ceil(len(examples) / (BATCH * ACCUM))
    total_steps = max(1, int(steps_per_epoch * EPOCHS))
    print(f"{len(train_rows)} train images -> {len(examples)} examples/epoch, {total_steps} optimizer steps", flush=True)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": LR_LORA}, {"params": classifier.heads.parameters(), "lr": LR_HEAD}], weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total_steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )
    step, started, running = 0, time.time(), []
    classifier.train()
    while step < total_steps:
        random.shuffle(examples)
        for start in range(0, len(examples), BATCH):
            batch = examples[start : start + BATCH]
            y = torch.tensor([targets(row, mirrored) for row, mirrored in batch], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = classifier(batch_inputs(processor, device, batch))
            losses = [F.cross_entropy(l.float(), y[:, k], ignore_index=-100) for k, l in enumerate(logits) if (y[:, k] >= 0).any()]
            loss = torch.stack(losses).mean() / ACCUM
            loss.backward()
            running.append(loss.item() * ACCUM)
            if (start // BATCH + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total_steps:
                    print(f"step {step}/{total_steps} | loss {np.mean(running[-80:]):.4f} | {time.time() - started:.0f}s | "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                if step >= total_steps:
                    break

    model.save_pretrained(OUT_DIR / "adapter")
    torch.save({d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.heads)}, OUT_DIR / "heads.pt")
    probs, speed = predict(classifier, processor, device, holdout_rows)
    np.savez(OUT_DIR / "holdout_probs.npz", ids=np.array(holdout_rows["image_id"].tolist()), **probs)
    metrics = score_predictions(holdout_rows, answers_from(holdout_rows, probs), f"lora r{LORA_R} ep{EPOCHS} img{IMAGE_SIZE} | {speed:.2f} img/s")
    json.dump({"overall": metrics["overall"]["f1_macro"], "img_per_s": speed}, open(OUT_DIR / "holdout_score.json", "w"))
    for part in [p for p in os.environ.get("PREDICT", "dev").split(",") if p]:
        csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
        if not csv.exists():
            continue
        rows = read_part(csv)
        if LIMIT:
            rows = rows.iloc[:LIMIT]
        probs, speed = predict(classifier, processor, device, rows)
        np.savez(OUT_DIR / f"{part}_probs.npz", ids=np.array(rows["image_id"].tolist()), **probs)
        with open(OUT_DIR / f"{part}.jsonl", "w") as out:
            for image_id, answer in answers_from(rows, probs).items():
                out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")


from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", time.strftime("run-%H%M"))
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b")
main(model_dir)
api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT_DIR), repo_id=RUN_REPO, path_in_repo=RUN_NAME)
print("uploaded to", RUN_REPO, RUN_NAME)
