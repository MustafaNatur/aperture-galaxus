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


"""Zero-shot Apertus baseline through the Hack Apertus inference API (OpenAI-style chat, image as data URL).

Usage:
    GALAXUS_DATA=~/galaxus-data LLM_BASE_URL=... LLM_API_KEY=... LLM_NAME=apertus-v1-5-8b \
        python src/zeroshot_api.py --part holdout --limit 200 --workers 8 [--guideline path/to/labeling_guideline.md]

Writes runs/zeroshot_<model>_<part>.jsonl (one answer per image, resumable) and scores the holdout with metric.py.
"""

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed



MEANINGS = {
    "subject": "what the image shows",
    "background": "the physical backdrop behind the product",
    "perspective": "from where the product is seen, judged by where its front points",
    "individuals": "a real person or animal in the photo",
    "text_classification": "text or elements added digitally on top of the photo, or a nutrition label",
    "text_language": "the dominant language of the visible text",
}


def system_prompt(guideline_text):
    """Task framing, the class list per dimension and, optionally, the organisers' labeling guideline."""
    text = (
        "You classify one product image of an online shop along six dimensions. "
        "Answer only with a JSON object that holds exactly one class per dimension, in this order:\n"
        + "\n".join(f"- {d} ({MEANINGS[d]}): {', '.join(CLASSES[d])}" for d in DIMENSIONS)
    )
    if guideline_text:
        text += "\n\nLabeling guideline:\n" + guideline_text
    return text


def user_text(row):
    """The product context of an image."""
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


SCHEMA = {
    "type": "object",
    "properties": {d: {"type": "string", "enum": CLASSES[d]} for d in DIMENSIONS},
    "required": DIMENSIONS,
    "additionalProperties": False,
}


def parse_answer(text):
    """The class per dimension, or None when the answer is not valid."""
    try:
        parsed = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(parsed, dict) or any(parsed.get(d) not in CLASSES[d] for d in DIMENSIONS):
        return None
    return {d: parsed[d] for d in DIMENSIONS}


def call(row, system, args):
    """One chat request; returns (answer or None, raw text, seconds)."""
    image_url = "data:image/jpeg;base64," + base64.b64encode(prepared_jpeg(row["image_file"])).decode()
    body = {
        "model": args.model,
        "temperature": 0,
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": image_url}}, {"type": "text", "text": user_text(row)}],
            },
        ],
    }
    if not args.no_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "labels", "schema": SCHEMA, "strict": True}}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
    )
    started = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"] or ""
            return parse_answer(text), text, time.time() - started
        except (urllib.error.URLError, TimeoutError, KeyError) as error:
            last_error = repr(error)
            if isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429:
                last_error += " " + error.read().decode(errors="replace")[:300]
                break
            time.sleep(2 * (attempt + 1))
    return None, "ERROR " + last_error, time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["holdout", "dev"], default="holdout")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--guideline", default="")
    parser.add_argument("--no-schema", action="store_true")
    parser.add_argument("--model", default=os.environ.get("LLM_NAME", "apertus-v1-5-8b"))
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    args = parser.parse_args()

    _, holdout = frozen_split()
    rows = holdout if args.part == "holdout" else read_part(DATA_DIR / "dev.csv")
    if args.limit:
        rows = rows.iloc[: args.limit]
    guideline = open(args.guideline).read() if args.guideline else ""
    system = system_prompt(guideline)
    tag = f"zeroshot_{args.model}{'_guide' if guideline else ''}{'_noschema' if args.no_schema else ''}_{args.part}"
    out_path = RUNS_DIR / f"{tag}.jsonl"
    done = read_jsonl(out_path)
    todo = [row for row in rows.to_dict("records") if done.get(row["image_id"]) is None]
    print(f"{tag}: {sum(v is not None for v in done.values())} done, {len(todo)} to go")

    seconds, errors = [], 0
    with out_path.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(call, row, system, args): row["image_id"] for row in todo}
        for count, future in enumerate(as_completed(futures), 1):
            answer, raw, took = future.result()
            seconds.append(took)
            errors += raw.startswith("ERROR")
            out.write(json.dumps({"image_id": futures[future], "answer": answer, "raw": raw[:400]}) + "\n")
            out.flush()
            if count % 25 == 0 or count == len(todo):
                print(f"{count}/{len(todo)} | errors {errors} | median {sorted(seconds)[len(seconds) // 2]:.1f}s per call")

    if args.part == "holdout":
        score_predictions(rows, read_jsonl(out_path), tag)




import shutil
import subprocess
import traceback
import types


def shell(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout[-4000:], result.stderr[-2000:])


def stage(name):
    print(f"\n===== {name} | {time.strftime('%H:%M:%S')} =====", flush=True)


EXPECTED_SPLIT = "96b1a7d62230bd00"

stage("environment")
shell("nvidia-smi; df -h /kaggle/working /tmp; free -g; python -V; pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|accelerate|vllm) '")
print(DATA_DIR, sorted(p.name for p in DATA_DIR.iterdir()))

stage("split")
train_rows, holdout_rows = frozen_split()
print(len(train_rows), "train |", len(holdout_rows), "holdout | split", split_hash(), "expected", EXPECTED_SPLIT)
assert split_hash() == EXPECTED_SPLIT, "holdout split differs from the local one"

stage("secrets")
secrets = {}
try:
    from kaggle_secrets import UserSecretsClient

    client = UserSecretsClient()
    for name in ("HF_TOKEN", "KEERA_KEY"):
        try:
            secrets[name] = client.get_secret(name)
            print(name, "present")
        except Exception as error:
            print(name, "missing:", type(error).__name__, str(error)[:200])
except Exception as error:
    print("no secrets client:", error)

stage("zero-shot Apertus 8B via the Hack Apertus API, 200 holdout images")
if "KEERA_KEY" in secrets:
    try:
        guideline = (DATA_DIR / "labeling_guideline.md").read_text()
        args = types.SimpleNamespace(
            model="apertus-v1-5-8b", base_url="https://gateway.keera.ch/api/v1", api_key=secrets["KEERA_KEY"], no_schema=False
        )
        system = system_prompt(guideline)
        rows = holdout_rows.iloc[:200].to_dict("records")
        answers, seconds, errors, samples = {}, [], 0, []
        with ThreadPoolExecutor(8) as pool:
            futures = {pool.submit(call, row, system, args): row["image_id"] for row in rows}
            for future in as_completed(futures):
                answer, raw, took = future.result()
                answers[futures[future]] = answer
                seconds.append(took)
                if raw.startswith("ERROR"):
                    errors += 1
                    if len(samples) < 3:
                        samples.append(raw[:300])
        print(f"errors {errors}, median {sorted(seconds)[len(seconds) // 2]:.2f}s per call, samples: {samples}")
        score_predictions(holdout_rows.iloc[:200], answers, "zeroshot 8B guideline, holdout[:200]")
    except Exception:
        traceback.print_exc()
else:
    print("skipped: KEERA_KEY not attached to this notebook")

stage("Apertus 8B on the Kaggle GPU")
if "HF_TOKEN" in secrets:
    try:
        os.environ["HF_TOKEN"] = secrets["HF_TOKEN"]
        from huggingface_hub import snapshot_download

        started = time.time()
        model_dir = snapshot_download("swiss-ai/Apertus-v1.5-8B", local_dir="/tmp/apertus8b")
        print(f"downloaded in {time.time() - started:.0f}s")
        shell("du -sh /tmp/apertus8b; ls /tmp/apertus8b | head -40; head -c 2500 /tmp/apertus8b/config.json")
        shell("pip install -q -U 'transformers>=5.24' peft accelerate bitsandbytes 2>&1 | tail -3")
        check = "python -c \"from transformers import AutoConfig, AutoProcessor; AutoConfig.from_pretrained('/tmp/apertus8b'); AutoProcessor.from_pretrained('/tmp/apertus8b'); print('apertus1p5 OK')\""
        if subprocess.run(check, shell=True).returncode != 0:
            print("released transformers cannot load it; installing the swiss-ai fork from the model card")
            shell("pip install -q 'transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' 2>&1 | tail -3")
            shell(check)
        shell("pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|accelerate) '")
        import torch
        import transformers

        print("transformers", transformers.__version__)
        model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
        processor = transformers.AutoProcessor.from_pretrained(model_dir)
        started = time.time()
        model = model_class.from_pretrained(model_dir, dtype=torch.float16, device_map="auto")
        print(f"loaded fp16 in {time.time() - started:.0f}s; memory per GPU:",
              [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
        row = holdout_rows.iloc[0]
        image_path = "/tmp/probe.jpg"
        open(image_path, "wb").write(prepared_jpeg(row["image_file"]))
        messages = [
            {"role": "system", "content": system_prompt("")},
            {"role": "user", "content": [{"type": "image", "url": image_path}, {"type": "text", "text": user_text(row)}]},
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        print("input tokens", inputs["input_ids"].shape)
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = time.time()
            model(**inputs)
            torch.cuda.synchronize()
            print(f"one forward pass {time.time() - started:.2f}s")
            output = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        print("generated:", processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        print("truth:", {d: row[d] for d in DIMENSIONS})
    except Exception:
        traceback.print_exc()
else:
    print("skipped: HF_TOKEN not attached to this notebook")

stage("done")
