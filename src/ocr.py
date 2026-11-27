"""OCR helper (open-weights EasyOCR, Latin script DE/FR/IT/EN/NL): reads visible text; Apertus decides the classes."""

import threading

import numpy as np
from PIL import Image as PILImage

from common import opaque_rgb_on_white


def make_readers():
    import easyocr
    import torch

    # One reader on cuda:0 only: EasyOCR wraps its models in DataParallel(device_ids=[0]), so a reader on cuda:1 fails
    # on every image ("module must have its parameters and buffers on device cuda:0"); half the first OCR run was lost.
    return [easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu="cuda:0")]


def ocr_image(reader, path, max_side=1024):
    with PILImage.open(path) as image:
        rgb = opaque_rgb_on_white(image)
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
    results = reader.readtext(np.array(rgb), detail=1, paragraph=False)
    results.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    return [{"t": text, "c": round(float(conf), 3), "h": int(max(p[1] for p in box) - min(p[1] for p in box))}
            for box, text, conf in results]


def ocr_rows(items, readers):
    """{image_id: [ {t, c, h}, ... ]} for (image_id, path) items, one thread per GPU reader."""
    results = {}

    def worker(index, chunk):
        for image_id, path in chunk:
            try:
                results[image_id] = ocr_image(readers[index], path)
            except Exception as error:
                results[image_id] = []
                print(image_id, "OCR failed:", type(error).__name__, str(error)[:100], flush=True)

    threads = [threading.Thread(target=worker, args=(i, items[i::len(readers)])) for i in range(len(readers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results
