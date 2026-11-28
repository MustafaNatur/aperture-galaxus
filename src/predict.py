"""Standalone inference: images -> Apertus image tokens -> one forward pass -> 6 heads -> calibrated classes.

Usage (on a GPU):
    python src/predict.py --csv <final.csv or dev.csv> --run <dir with adapter/, heads.pt, biases.json> --out <dir>

Same path as training: each image is encoded once by Apertus's fp32 vision tokenizer into its token ids, then the
LoRA-adapted Apertus reads the prompt once and the heads score all 41 classes. Writes <out>/<part>.jsonl,
<out>/<part>_probs.npz and prints images/s for encoding, for the forward pass and end to end.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from common import CLASSES, DIMENSIONS, prepared_jpeg, read_part
from imagetokens import conversation, encode_row, load_vision_tokenizer
from postprocess import finalize
from train_lora import OCR_LIVE, OCR_TEXT, TOKENS, Classifier, configure, context, load_adapter_state, ocr_text_from_items, predict, seq_len, set_adaptive_tta, set_flip_tta, set_image_span  # noqa: E501
from ocr import collect_ocr, make_readers, ocr_image, start_ocr_processes


def to_fp8(model):
    """FP8 (dynamic activation + weight, per-row scales) for the Apertus language model's linear layers only, after the
    LoRA is merged; heads and image encoders stay bf16. Ada/Hopper GPUs (L40S, H100/H200) run these on FP8 cores."""
    from torch import nn
    from torchao.quantization import quantize_

    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
        config = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    except ImportError:
        from torchao.quantization import PerRow, float8_dynamic_activation_float8_weight
        config = float8_dynamic_activation_float8_weight(granularity=PerRow())
    keep = lambda module, name: (isinstance(module, nn.Linear) and "language_model" in name and "lora_" not in name
                                 and "lm_head" not in name and module.in_features % 16 == 0 and module.out_features % 16 == 0)
    quantize_(model, config, filter_fn=keep)
    print("Apertus linear layers quantised to FP8", flush=True)


def chosen_heads(run):
    """The run's selected head variant; an epoch checkpoint (run/epochN) uses its parent run's choice."""
    for folder in (run, run.parent):
        if (folder / "holdout_score.json").exists():
            return json.load(open(folder / "holdout_score.json"))["best_heads"]
    raise FileNotFoundError(f"no holdout_score.json for {run}; set BEST_HEADS")


LAYOUT_KEYS = ("image_size", "ocr", "siglip", "siglip_dense", "no_vq", "dino", "dino_size", "dino_init", "soft_grid", "siglip_pad", "siglip_tiles", "prompt", "queries")


def predict_main(model_dir, csv, run, out, image_size=None, postproc=None):
    """run: one run directory, or a list of them (an ensemble, e.g. the K fold models): inputs (prompt tokens, OCR)
    are built once, the base model is loaded once with each run's LoRA as a named adapter, and the runs' class
    probabilities are averaged."""
    import transformers
    from peft import PeftModel

    runs = [Path(r) for r in (run if isinstance(run, (list, tuple)) else [run])]
    out = Path(out)
    configs = [json.load(open(r / "run_config.json")) if (r / "run_config.json").exists() else {} for r in runs]
    def layout(c):
        """Input-layout keys with the same defaults configure() applies (older runs lack the newer keys)."""
        # Only inputs shared by all members must match: the prompt tokens (NO_VQ) and the query layout. OCR, image
        # streams, padding and tiles are rebuilt per member by configure() (OCR text only for members trained with it).
        return {"siglip": bool(c.get("siglip")), "no_vq": bool(c.get("no_vq")), "prompt": c.get("prompt"),
                "queries": c.get("queries")}

    for r, c in zip(runs[1:], configs[1:]):
        a, b = layout(configs[0]), layout(c)
        differs = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        if differs:
            raise ValueError(f"{r} has a different input layout from {runs[0]}: {differs}")
    run, run_config = runs[0], configs[0]
    configure(run_config)
    if image_size is None:
        image_size = run_config.get("image_size", 384)
    print("image size from run config:", image_size, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_part(csv)
    if int(os.environ.get("PREDICT_LIMIT", "0")):
        rows = rows.iloc[: int(os.environ["PREDICT_LIMIT"])].reset_index(drop=True)  # speed tests only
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
        best = os.environ.get("BEST_HEADS") or chosen_heads(run)
        views = (False, True) if best.endswith(("_tta", "_eq")) else (False,)
        vision_tokenizer, config = load_vision_tokenizer(model_dir, "cuda:0")
        for row in rows.to_dict("records"):
            for mirrored in views:
                path = "/tmp/predict_img.jpg"
                open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=image_size))
                TOKENS[row["image_id"] + ("_m" if mirrored else "")] = encode_row(processor, vision_tokenizer, config, path, context(row))
    encode_seconds = time.time() - t0
    ocr_seconds = 0.0
    ocr_thread = None
    if any(c.get("ocr") for c in configs):  # OCR once, if any member was trained with it
        # OCR runs in the background, in the order predict() consumes images (by sequence length), so it overlaps
        # model loading, image encoding and the Apertus pass; each batch waits only for its own images' text.
        import threading

        order = sorted(rows.to_dict("records"), key=seq_len)
        workers = int(os.environ.get("OCR_WORKERS", "3"))
        ocr_timing = {"start": time.time()}
        OCR_LIVE["on"] = True
        # Separate processes (EasyOCR's per-box decoding holds the GIL, so threads barely helped: 4.2 -> 4.8 img/s).
        processes, files = start_ocr_processes([(r["image_id"], r["image_file"]) for r in order], workers)
        def collect():
            collect_ocr(processes, files, OCR_TEXT, ocr_text_from_items, on_dead=lambda: OCR_LIVE.__setitem__("dead", True))
            missing = [r["image_id"] for r in order if r["image_id"] not in OCR_TEXT]
            if missing:  # a crashed worker must fail the run loudly, not leave the model waiting 15 minutes per image
                print(f"OCR missing for {len(missing)} images", flush=True)
                OCR_LIVE["dead"] = True

        collector = threading.Thread(target=collect, daemon=True)
        collector.start()
        ocr_thread = [collector]
    # Mirrored second view only if some run's chosen heads need it (or INFER_TTA forces it on/off).
    wanted = [os.environ.get("BEST_HEADS") or chosen_heads(r) for r in runs]
    infer_tta = {"0": False, "1": True}.get(os.environ.get("INFER_TTA", ""), any(v.endswith(("_tta", "_eq")) for v in wanted))
    # Adaptive TTA threshold: env, else the published run's own setting (holdout_score.json "adaptive_tta").
    if os.environ.get("ADAPTIVE_TTA") is None:
        for r in runs:
            for folder in (r, r.parent):
                if (folder / "holdout_score.json").exists():
                    threshold = json.load(open(folder / "holdout_score.json")).get("adaptive_tta")
                    if threshold:
                        set_adaptive_tta(threshold)
                    break
    else:
        set_adaptive_tta(os.environ["ADAPTIVE_TTA"])
    set_flip_tta(infer_tta)
    del vision_tokenizer
    torch.cuda.empty_cache()

    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    probs, rates = None, []
    for k, (r, c) in enumerate(zip(runs, configs)):
        configure(c)
        name = f"run{k}"
        if k == 0:
            model = PeftModel.from_pretrained(model, str(r / "adapter"), adapter_name=name)
        else:
            model.load_adapter(str(r / "adapter"), adapter_name=name)
        model.set_adapter(name)
        model.eval()
        classifier = Classifier(model, processor)
        state = torch.load(r / "heads.pt", map_location="cuda:0")
        for d, head in zip(DIMENSIONS, classifier.query_heads):
            head.load_state_dict(state["query"][d])
        for d, head in zip(DIMENSIONS, classifier.pooled_heads):
            head.load_state_dict(state["pooled"][d])
        if "direction" in state:
            classifier.direction.load_state_dict(state["direction"])
        if classifier.adapter is not None:
            load_adapter_state(classifier.adapter, torch.load(r / "visual_projector.pt", map_location="cuda:0"))
        single = len(runs) == 1
        if single:
            model.merge_adapter()  # one model: LoRA folded into the weights (measured: 99.72% identical to unmerged)
        use_fp8 = os.environ.get("FP8") == "1" and single  # FP8 weights cannot be unmerged: single model only
        if os.environ.get("FP8") == "1" and not use_fp8:
            print("FP8 ignored for an ensemble (adapters must be unmerged between members)", flush=True)
        if use_fp8:
            to_fp8(model)
        all_probs, rate = predict(classifier, processor, torch.device("cuda:0"), rows)
        # Ensembles never merge (bf16 merge/unmerge would drift the shared base weights across members).
        rates.append(rate)
        # BEST_HEADS overrides the run's own choice: ALL_DATA runs train on their holdout, so their best_heads is picked
        # on training data; use the honest out-of-fold winner instead (e.g. avg_tta for the 4B setup).
        variant = os.environ.get("BEST_HEADS") or chosen_heads(r)
        if not infer_tta and variant not in all_probs:
            variant = variant.split("_")[0]  # same heads, single view (INFER_TTA=0)
        if variant not in all_probs:
            raise KeyError(f"best heads {variant} not produced at inference (variants: {sorted(all_probs)})")
        print(f"{r.name}: heads {variant}, {rate:.2f} img/s", flush=True)
        # Per-dimension member weights (weights.py, fitted on out-of-fold predictions) or a plain average.
        if os.environ.get("ENSEMBLE_WEIGHTS"):
            table = json.load(open(os.environ["ENSEMBLE_WEIGHTS"]))["weights"]
            names = os.environ["ENSEMBLE_NAMES"].split(",")
            assert len(names) == len(runs), f"ENSEMBLE_NAMES has {len(names)} names for {len(runs)} runs"
            member = names[k]
            # A member family with several runs (e.g. 3 fold models) shares its weight, so probabilities sum to 1.
            weight = {d: float(table[d][member]) / names.count(member) for d in DIMENSIONS}
        else:
            weight = {d: 1.0 / len(runs) for d in DIMENSIONS}
        if probs is None:
            probs = {d: all_probs[variant][d] * weight[d] for d in DIMENSIONS}
        else:
            for d in DIMENSIONS:
                probs[d] = probs[d] + all_probs[variant][d] * weight[d]
        del classifier
        torch.cuda.empty_cache()
    forward_rate = 1.0 / sum(1.0 / r for r in rates)
    if ocr_thread is not None:
        for t in ocr_thread:
            t.join()
        OCR_LIVE["on"] = False
        ocr_seconds = time.time() - ocr_timing["start"]
        print(f"OCR on {len(rows)} images finished {ocr_seconds:.0f}s after start "
              f"({os.environ.get('OCR_WORKERS', '3')} worker processes, background)", flush=True)

    # Post-processing: an explicit file, else the run's own (single run), else raw argmax for an ensemble.
    if postproc:
        config = json.load(open(postproc))
    elif len(runs) == 1 and (run / "postproc.json").exists():
        config = json.load(open(run / "postproc.json"))
    else:
        config = {"constraints": False, "method": "raw"}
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
        "models": len(runs),
        "forward_img_per_s": round(forward_rate, 2),
        "end_to_end_seconds_including_model_load": round(total),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--run", required=True, nargs="+", help="one run dir, or several for an averaged ensemble")
    parser.add_argument("--out", required=True)
    parser.add_argument("--postproc", default=None)
    args = parser.parse_args()
    predict_main(args.model_dir, args.csv, args.run, args.out, postproc=args.postproc)
