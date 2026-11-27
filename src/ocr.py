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


# Standalone OCR worker for separate processes (EasyOCR's per-box decoding is Python, so threads serialise on the GIL).
# It repeats ocr_image() exactly: composite on white, cap the longer side at 1024 px, readtext, sort in reading order.
OCR_WORKER = r"""
import json, sys
import numpy as np
from PIL import Image
import easyocr

reader = easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu="cuda:0")
items = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as out:
    for image_id, path in items:
        try:
            with Image.open(path) as image:
                if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
                    rgb = image.convert("RGB")
                else:
                    rgba = image.convert("RGBA")
                    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    canvas.alpha_composite(rgba)
                    rgb = canvas.convert("RGB")
            scale = 1024 / max(rgb.size)
            if scale < 1:
                rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
            results = reader.readtext(np.array(rgb), detail=1, paragraph=False)
            results.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
            items_out = [{"t": t, "c": round(float(c), 3), "h": int(max(p[1] for p in b) - min(p[1] for p in b))} for b, t, c in results]
        except Exception as error:
            items_out = []
            print(image_id, "OCR failed:", type(error).__name__, str(error)[:100], flush=True)
        out.write(json.dumps([image_id, items_out]) + "\n")
        out.flush()
"""


def start_ocr_processes(items, workers, work_dir="/tmp/ocr_workers"):
    """Start `workers` OCR processes over (image_id, path) items (interleaved, so results arrive roughly in item
    order). Returns (processes, result files); each file gets one JSON line [image_id, items] per image."""
    import json
    import os
    import subprocess
    import sys

    os.makedirs(work_dir, exist_ok=True)
    # Download the EasyOCR models once here: parallel workers would race on the same temp file (seen on the L40S).
    import easyocr

    easyocr.Reader(["en", "de", "fr", "it", "nl"], gpu=False, verbose=False)
    script = os.path.join(work_dir, "ocr_worker.py")
    open(script, "w").write(OCR_WORKER)
    processes, files = [], []
    for k in range(workers):
        chunk = os.path.join(work_dir, f"items_{k}.json")
        result = os.path.join(work_dir, f"results_{k}.jsonl")
        json.dump(items[k::workers], open(chunk, "w"))
        open(result, "w").close()
        processes.append(subprocess.Popen([sys.executable, script, chunk, result]))
        files.append(result)
    return processes, files


def collect_ocr(processes, files, sink, to_text, on_dead=None):
    """Tail the workers' result files into sink[image_id] = to_text(items) until every worker has exited."""
    import json
    import time

    handles = [open(f, "rb") for f in files]  # binary: byte offsets are exact, so a half-written line is re-read whole
    while True:
        alive = any(p.poll() is None for p in processes)
        if on_dead is not None and any(p.returncode not in (None, 0) for p in processes):
            on_dead()  # a worker crashed: its images will never get text, so fail now rather than time out
        got = False
        for handle in handles:
            while True:
                position = handle.tell()
                line = handle.readline()
                if not line.endswith(b"\n"):
                    handle.seek(position)
                    break
                image_id, items = json.loads(line.decode("utf-8"))
                sink[image_id] = to_text(items)
                got = True
        if not alive and not got:
            failed = [p.returncode for p in processes if p.returncode]
            if failed:
                print(f"OCR workers exited with errors {failed}", flush=True)
            break
        if not got:
            time.sleep(0.02)
