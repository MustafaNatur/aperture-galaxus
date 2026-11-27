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
