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
