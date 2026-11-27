import time
from huggingface_hub import HfApi, snapshot_download

SIZE = int(os.environ.get("ENC_SIZE", "512"))
SLICE = os.environ.get("ENC_SLICE", "train:0:5500")
REPO = os.environ["TOKENS_REPO"]
STARTED = time.time()
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b",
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
name = f"/data/{part}_{int(start):05d}_{SIZE}.npz"
save_shard(name, ids, seqs, {"image_size": SIZE, "seconds": np.array(seconds)})
print(f"{len(ids)} images at {SIZE}px, median {np.median(seconds):.3f}s, {len(ids) / sum(seconds):.2f} img/s, total {time.time() - STARTED:.0f}s", flush=True)
api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=name, path_in_repo=f"tokens{SIZE}/{Path(name).name}", repo_id=REPO, repo_type="dataset")
print("uploaded", REPO)
