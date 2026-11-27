"""Standalone inference: images -> Apertus image tokens -> one forward pass -> 6 heads -> calibrated classes.

Usage (on a GPU):
    python src/predict.py --csv <final.csv or dev.csv> --run <dir with adapter/, heads.pt, biases.json> --out <dir>

Same path as training: each image is encoded once by Apertus's fp32 vision tokenizer into its token ids, then the
LoRA-adapted Apertus reads the prompt once and the heads score all 41 classes. Writes <out>/<part>.jsonl,
<out>/<part>_probs.npz and prints images/s for encoding, for the forward pass and end to end.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import CLASSES, DIMENSIONS, prepared_jpeg, read_part
from imagetokens import conversation, encode_row, load_vision_tokenizer
from postprocess import finalize
from train_lora import OCR_TEXT, TOKENS, Classifier, configure, context, ocr_text_from_items, predict, set_image_span, load_adapter_state
from ocr import make_readers, ocr_rows


def predict_main(model_dir, csv, run, out, image_size=None):
    import transformers
    from peft import PeftModel

    run, out = Path(run), Path(out)
    run_config = json.load(open(run / "run_config.json")) if (run / "run_config.json").exists() else {}
    configure(run_config)
    if image_size is None:
        image_size = run_config.get("image_size", 384)
    print("image size from run config:", image_size, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_part(csv)
    part = Path(csv).stem
    started = time.time()
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    set_image_span(processor.tokenizer)
    t0 = time.time()
    if run_config.get("no_vq"):
        # No Apertus VQ codes: only the prompt ids are needed (the image span is replaced by SigLIP tokens), so a
        # placeholder image gives the identical text layout and the fp32 VQ encoder never runs.
        from PIL import Image as PILImage

        dummy = "/tmp/placeholder_image.png"
        PILImage.new("RGB", (128, 128), "white").save(dummy)
        for row in rows.to_dict("records"):
            inputs = processor.apply_chat_template(conversation(dummy, context(row)), add_generation_prompt=True,
                                                   tokenize=True, return_dict=True, return_tensors="pt")
            TOKENS[row["image_id"]] = inputs["input_ids"][0].numpy().astype(np.int32)
        vision_tokenizer = None
    else:
        # With VQ tokens, flip TTA needs each image's mirror encoded too (NO_VQ mirrors on the fly).
        best = json.load(open(run / "holdout_score.json"))["best_heads"] if (run / "holdout_score.json").exists() else "query"
        views = (False, True) if best.endswith("_tta") else (False,)
        vision_tokenizer, config = load_vision_tokenizer(model_dir, "cuda:0")
        for row in rows.to_dict("records"):
            for mirrored in views:
                path = "/tmp/predict_img.jpg"
                open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=image_size))
                TOKENS[row["image_id"] + ("_m" if mirrored else "")] = encode_row(processor, vision_tokenizer, config, path, context(row))
    encode_seconds = time.time() - t0
    ocr_seconds = 0.0
    if run_config.get("ocr"):
        t1 = time.time()
        found = ocr_rows(list(zip(rows["image_id"], rows["image_file"])), make_readers())
        OCR_TEXT.update({image_id: ocr_text_from_items(items) for image_id, items in found.items()})
        ocr_seconds = time.time() - t1
        print(f"OCR on {len(found)} images in {ocr_seconds:.0f}s", flush=True)
    del vision_tokenizer
    torch.cuda.empty_cache()

    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, run / "adapter")
    model.eval()
    classifier = Classifier(model, processor)
    state = torch.load(run / "heads.pt", map_location="cuda:0")
    for d, head in zip(DIMENSIONS, classifier.query_heads):
        head.load_state_dict(state["query"][d])
    for d, head in zip(DIMENSIONS, classifier.pooled_heads):
        head.load_state_dict(state["pooled"][d])
    if classifier.adapter is not None:
        load_adapter_state(classifier.adapter, torch.load(run / "visual_projector.pt", map_location="cuda:0"))
    all_probs, forward_rate = predict(classifier, processor, torch.device("cuda:0"), rows)
    variant = json.load(open(run / "holdout_score.json"))["best_heads"] if (run / "holdout_score.json").exists() else "query"
    if variant not in all_probs:
        raise KeyError(f"best heads {variant} not produced at inference (variants: {sorted(all_probs)})")
    probs = all_probs[variant]
    print("heads used:", variant)

    config = json.load(open(run / "postproc.json")) if (run / "postproc.json").exists() else {"constraints": False, "method": "raw"}
    print("post-processing:", {k: config.get(k) for k in ("method", "constraints")}, flush=True)
    np.savez(out / f"{part}_probs.npz", ids=np.array(rows["image_id"].tolist()), **probs)
    answers = finalize(rows["image_id"].tolist(), probs, rows["category"].tolist(), config, rows["product_id"].tolist())
    with open(out / f"{part}.jsonl", "w") as handle:
        for image_id, answer in answers.items():
            handle.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
    total = time.time() - started
    print(json.dumps({
        "images": len(rows),
        "encode_img_per_s": round(len(rows) / encode_seconds, 2),
        "ocr_img_per_s": round(len(rows) / ocr_seconds, 2) if ocr_seconds else None,
        "forward_img_per_s": round(forward_rate, 2),
        "end_to_end_seconds_including_model_load": round(total),
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    predict_main(args.model_dir, args.csv, args.run, args.out)
