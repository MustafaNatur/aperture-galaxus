import subprocess
import sys
import traceback

PLAN = [("holdout", 0, 600), ("train", 0, 2000)]
TIME_BUDGET_S = 11 * 3600
SHARD = 500
EXPECTED_SPLIT = "96b1a7d62230bd00"
OUT = WORK_DIR / "feats"
OUT.mkdir(parents=True, exist_ok=True)
STARTED = time.time()


def shell(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout[-3000:], result.stderr[-1500:], flush=True)
    return result.returncode


def stage(name):
    print(f"\n===== {name} | {time.strftime('%H:%M:%S')} | {time.time() - STARTED:.0f}s =====", flush=True)


stage("setup")
shell("nvidia-smi --query-gpu=name,memory.total --format=csv")
shell("pip install -q -U 'transformers>=5.24' accelerate 2>&1 | tail -2")
from huggingface_hub import snapshot_download

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/tmp/apertus8b")
check = "python -c \"from transformers import AutoConfig, AutoProcessor; AutoConfig.from_pretrained('/tmp/apertus8b'); AutoProcessor.from_pretrained('/tmp/apertus8b'); print('apertus1p5 loads')\""
if shell(check) != 0:
    print("installing the swiss-ai transformers fork named in the model card")
    shell("pip install -q 'transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' 2>&1 | tail -2")
    assert shell(check) == 0, "Apertus 1.5 does not load"
shell("pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate) '")

stage("load")
import torch

train_rows, holdout_rows = frozen_split()
assert split_hash() == EXPECTED_SPLIT
dev_rows = read_part(DATA_DIR / "dev.csv")
processor, model = load_apertus(model_dir, "float16")
print("GPU memory GB:", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])


def context(row):
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


def image_file(row, size, mirrored=False):
    path = f"/tmp/img_{size}.jpg"
    open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=size))
    return path


def mirrorable(row):
    """Human left/right perspective without text: a mirrored copy has a known, swapped perspective label."""
    return (
        row["perspective_source"] == "human"
        and row["perspective"] in MIRRORED_PERSPECTIVES
        and row["text_classification"] == "none"
        and row["text_language"] == "none"
    )


stage("sanity: does Apertus see the image? (generation on 3 holdout images)")
for row in holdout_rows.iloc[:3].to_dict("records"):
    try:
        inputs = model_inputs(processor, model, image_file(row, 512), context(row) + "\nDescribe the image in one sentence.")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        print("->", processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True), "| truth:", row["subject"], row["background"], row["perspective"])
    except Exception:
        traceback.print_exc()

stage("speed and numerics by image size")
size_seconds = {}
for size in (512, 384, 256):
    seconds, tokens, bad = [], [], 0
    for row in holdout_rows.iloc[3:13].to_dict("records"):
        (vector, n_tokens), took = timed(extract_one, processor, model, image_file(row, size), context(row))
        seconds.append(took)
        tokens.append(n_tokens)
        bad += int(not np.isfinite(vector.astype(np.float32)).all())
    size_seconds[size] = float(np.median(seconds[1:]))
    print(f"size {size}: median {size_seconds[size]:.2f}s/img, tokens {int(np.median(tokens))}, non-finite vectors {bad}/10", flush=True)
IMAGE_SIZE_USED = 512 if size_seconds[512] <= 1.0 else 384
print("using image size", IMAGE_SIZE_USED)

stage("extraction")
parts = {"holdout": holdout_rows, "train": train_rows, "dev": dev_rows,
         "trainmirror": train_rows[[mirrorable(r) for r in train_rows.to_dict("records")]].reset_index(drop=True)}
print({k: len(v) for k, v in parts.items()})
for part, start, stop in PLAN:
    rows = parts[part].iloc[start:stop].to_dict("records")
    for shard_start in range(0, len(rows), SHARD):
        if time.time() - STARTED > TIME_BUDGET_S:
            print("time budget reached")
            break
        shard = rows[shard_start : shard_start + SHARD]
        name = OUT / f"{part}_{start + shard_start:05d}.npz"
        if name.exists():
            continue
        ids, vectors, n_tokens, seconds = [], [], [], []
        for row in shard:
            try:
                (vector, count), took = timed(
                    extract_one, processor, model, image_file(row, IMAGE_SIZE_USED, part == "trainmirror"), context(row)
                )
            except Exception as error:
                print(row["image_id"], "failed:", type(error).__name__, str(error)[:200])
                continue
            ids.append(row["image_id"] + ("_m" if part == "trainmirror" else ""))
            vectors.append(vector)
            n_tokens.append(count)
            seconds.append(took)
        np.savez(name, ids=np.array(ids), x=np.stack(vectors), tokens=np.array(n_tokens), seconds=np.array(seconds),
                 image_size=IMAGE_SIZE_USED)
        print(f"{name.name}: {len(ids)} images, {np.median(seconds):.2f}s/img median, {np.sum(seconds):.0f}s", flush=True)

stage("done")
shell(f"ls -la {OUT}; du -sh {OUT}")
