import time
from huggingface_hub import HfApi, snapshot_download

PARTS = os.environ.get("PARTS", "holdout,train,trainmirror,dev").split(",")
IMAGE_SIZE_USED = int(os.environ.get("IMAGE_SIZE", "384"))
FEATS_REPO = os.environ.get("FEATS_REPO", "mi11ion/aperture-feats")
OUT = Path("/root/feats")
OUT.mkdir(parents=True, exist_ok=True)
STARTED = time.time()

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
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
