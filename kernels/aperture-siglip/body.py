import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image as PILImage
from transformers import AutoModel, AutoProcessor

STARTED = time.time()
MODEL = "google/siglip2-so400m-patch16-512"
OUT = WORK_DIR / "siglip"
OUT.mkdir(parents=True, exist_ok=True)
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
dev_rows = read_part(DATA_DIR / "dev.csv")
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).vision_model.to("cuda").eval()
print("loaded", MODEL, f"{time.time() - STARTED:.0f}s", flush=True)


def load(path):
    with PILImage.open(path) as image:
        return opaque_rgb_on_white(image)


@torch.no_grad()
def embed(images):
    pixels = processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
    out = model(pixel_values=pixels)
    pooled = out.pooler_output.float()
    mean = out.last_hidden_state.float().mean(1)
    return torch.cat([pooled, mean], 1).cpu().numpy().astype(np.float16)


for part, rows in (("holdout", holdout_rows), ("train", train_rows), ("dev", dev_rows)):
    files, ids = rows["image_file"].tolist(), rows["image_id"].tolist()
    feats = []
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(files), 32):
            images = list(pool.map(load, files[start:start + 32]))
            feats.append(embed(images))
    x = np.concatenate(feats)
    np.savez(OUT / f"{part}_00000.npz", ids=np.array(ids), x=x)
    print(f"{part}: {len(ids)} images, {len(ids) / (time.time() - t0):.1f} img/s, dim {x.shape[1]}", flush=True)
print("done", round(time.time() - STARTED))
