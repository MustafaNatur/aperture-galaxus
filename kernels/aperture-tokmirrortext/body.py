import subprocess
import threading
import traceback

STARTED = time.time()
IMAGE_SIZE_USED = 384
TIME_BUDGET_S = 11 * 3600
OUT = WORK_DIR / "tokens"
OUT.mkdir(parents=True, exist_ok=True)


def shell(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout[-2500:], result.stderr[-1500:], flush=True)
    return result.returncode


def stage(name):
    print(f"\n===== {name} | {time.time() - STARTED:.0f}s =====", flush=True)


stage("install fork, download weights")
shell("pip install -q 'transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' accelerate 2>&1 | tail -2")
from huggingface_hub import snapshot_download

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/tmp/apertus8b")
import torch
import transformers

processor = transformers.AutoProcessor.from_pretrained(model_dir)
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
dev_rows = read_part(DATA_DIR / "dev.csv")


def context(row):
    return (f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
            f"Category: {row['category']} / {row['subcategory']}")


def mirrorable(row):
    return (row["perspective_source"] == "human" and row["perspective"] in MIRRORED_PERSPECTIVES
            and row["text_classification"] == "none" and row["text_language"] == "none")


stage("verify: light vision tokenizer == the full model's own image tokens")
tokenizers = [load_vision_tokenizer(model_dir, f"cuda:{i}") for i in range(torch.cuda.device_count())]
config = tokenizers[0][1]
full = transformers.AutoModelForMultimodalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto")
for row in holdout_rows.iloc[:3].to_dict("records"):
    path = "/tmp/verify.jpg"
    open(path, "wb").write(prepared_jpeg(row["image_file"], image_size=IMAGE_SIZE_USED))
    ours = encode_row(processor, tokenizers[0][0], config, path, context(row))
    inputs = processor.apply_chat_template(conversation(path, context(row)), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    with torch.no_grad():
        theirs = full.model.get_image_tokens(inputs["pixel_values"].to(full.device), inputs["image_sizes"]).cpu().numpy()
    image_positions = inputs["input_ids"][0].numpy() == config.image_token_id
    print(f"{row['image_id']}: {image_positions.sum()} image tokens, identical: {np.array_equal(ours[image_positions], theirs)}, text identical: {np.array_equal(ours[~image_positions], inputs['input_ids'][0].numpy()[~image_positions])}")
del full
torch.cuda.empty_cache()

stage("encode")
parts = [("trainmirrortext", train_rows[[r["perspective_source"] == "human" and r["perspective"] in MIRRORED_PERSPECTIVES and not (r["text_classification"] == "none" and r["text_language"] == "none") for r in train_rows.to_dict("records")]].reset_index(drop=True), True, 384), ("trainmirrortext", train_rows[[r["perspective_source"] == "human" and r["perspective"] in MIRRORED_PERSPECTIVES and not (r["text_classification"] == "none" and r["text_language"] == "none") for r in train_rows.to_dict("records")]].reset_index(drop=True), True, 512)]


def worker(gpu, jobs):
    vision_tokenizer, cfg = tokenizers[gpu]
    for name, records, mirrored, size in jobs:
        out_dir = WORK_DIR / f"tokens{size}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ids, seqs, seconds = [], [], []
        for row in records:
            if time.time() - STARTED > TIME_BUDGET_S:
                break
            path = f"/tmp/enc_{gpu}.jpg"
            try:
                open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=size))
                t0 = time.time()
                seqs.append(encode_row(processor, vision_tokenizer, cfg, path, context(row)))
                seconds.append(time.time() - t0)
                ids.append(row["image_id"] + ("_m" if mirrored else ""))
            except Exception as error:
                print(row["image_id"], "failed", type(error).__name__, str(error)[:150], flush=True)
        if ids:
            save_shard(out_dir / f"{name}.npz", ids, seqs, {"image_size": size, "seconds": np.array(seconds)})
            print(f"gpu{gpu} {name} @{size}px: {len(ids)} images, median {np.median(seconds):.3f}s, {time.time() - STARTED:.0f}s elapsed", flush=True)


jobs = {i: [] for i in range(len(tokenizers))}
index = 0
for part, rows, mirrored, size in parts:
    records = rows.to_dict("records")
    for start in range(0, len(records), 250):
        jobs[index % len(tokenizers)].append((f"{part}_{start:05d}", records[start:start + 250], mirrored, size))
        index += 1
threads = [threading.Thread(target=worker, args=(gpu, job_list)) for gpu, job_list in jobs.items()]
for t in threads:
    t.start()
for t in threads:
    t.join()
stage("done")
shell(f"ls {OUT} | wc -l; du -sh {OUT}")
