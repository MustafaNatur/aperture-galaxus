import json

import numpy as np
import subprocess
import threading
import time

subprocess.run("pip install -q easyocr 2>&1 | tail -2", shell=True)
import easyocr
import torch
from PIL import Image as PILImage

STARTED = time.time()
OUT = WORK_DIR / "ocr"
OUT.mkdir(parents=True, exist_ok=True)
train_rows, holdout_rows = frozen_split()
assert split_hash() == "96b1a7d62230bd00"
dev_rows = read_part(DATA_DIR / "dev.csv")
readers = [easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu=f"cuda:{i}") for i in range(torch.cuda.device_count())]
print("readers", len(readers), f"{time.time() - STARTED:.0f}s", flush=True)


def ocr(reader, path):
    with PILImage.open(path) as image:
        rgb = opaque_rgb_on_white(image)
    scale = 1024 / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
    results = reader.readtext(np.array(rgb), detail=1, paragraph=False)
    results.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    return [{"t": text, "c": round(float(conf), 3), "h": int(max(p[1] for p in box) - min(p[1] for p in box))} for box, text, conf in results]


def worker(gpu, items, results):
    for image_id, path in items:
        try:
            results[image_id] = ocr(readers[gpu], path)
        except Exception as error:
            results[image_id] = {"error": str(error)[:100]}


for part, rows in (("holdout", holdout_rows), ("train", train_rows), ("dev", dev_rows)):
    items = list(zip(rows["image_id"], rows["image_file"]))
    results = {}
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(g, items[g::len(readers)], results)) for g in range(len(readers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    json.dump(results, open(OUT / f"{part}.json", "w"))
    print(f"{part}: {len(results)} images, {len(results) / (time.time() - t0):.2f} img/s", flush=True)
print("done", round(time.time() - STARTED))
