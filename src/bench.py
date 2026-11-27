"""Speed, memory and cost benchmark of the inference pipeline, on one GPU, in under 10 minutes.

Usage:
    python src/bench.py --model-dir <local Apertus-v1.5-8B dir, or a hub id to download> \
        [--run <dir with adapter/ and heads.pt>] [--csv <dev.csv>] [--n 300] [--tokens-dir <cached T4 shards>] \
        [--budget 540] [--out bench.json]

Every experiment runs in its own try/except under one global time budget, and the results file is rewritten after
each experiment, so a crash, an OOM or a timeout keeps everything measured so far. Every encoder variant is checked
code by code against the unbatched strict-fp32 reference, which is the path the training tokens were made with.

  cpu_prep          prepared_jpeg (PIL decode, resize, JPEG encode): serial vs thread pool vs process pool
  shapes            distinct (h, w) after preprocessing, and how full exact-shape encoder batches get
  encode_*          vision tokenizer img/s: unbatched vs batched by exactly equal (h, w), cudnn.benchmark,
                    channels_last, TF32 (expected to flip codes), torch.compile (last, it is slow)
  lm_bs*            Apertus forward img/s and peak memory at batch 1/8/16/32, length-bucketed (and unbucketed at 16)
  end_to_end        threaded prep -> exact-shape batched encode -> bucketed forward, and $ per 100k images
  attn_*            SDPA vs flash-attention, if installed
  lora_merged       LoRA merged into the weights vs unmerged (as predict.py runs it)
"""

import argparse
import importlib.util
import json
import os
import platform
import tempfile
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PillowImage

from common import DATA_DIR, DIMENSIONS, MAX_SIDE_FACTOR, PATCH_SIZE, SEED, prepared_jpeg, read_part
from imagetokens import conversation, encode_row, load_shards, load_vision_tokenizer
from train_lora import LORA_R, SUFFIX, TOKENS, Classifier, backbone, context, length_batches, token_batch

PRICES = {"H200": 5.00, "A100": 2.50, "L40S": 1.80, "L4": 0.80}  # $ per GPU hour; L40S is matched before L4
FINAL_IMAGES = 5292
RESULTS = {}
DEADLINE = 0.0
TEMPLATE_LOCK = threading.Lock()  # fast tokenizers raise "Already borrowed" when one instance is shared by threads


def remaining():
    return DEADLINE - time.time()


def rate(images, seconds):
    return round(images / max(seconds, 1e-9), 2)


def cost_per_100k(img_per_s, price):
    return None if not img_per_s or price is None else round(100_000 / img_per_s / 3600 * price, 2)


def gpu_price(name):
    return next((price for key, price in PRICES.items() if key in name), None)


def run(name, fn, out, min_seconds=20):
    """Run one experiment; store its dict, or its error, under name. Never raises."""
    if remaining() < min_seconds:
        RESULTS[name] = {"skipped": f"time budget, {remaining():.0f}s left"}
    else:
        started = time.time()
        try:
            RESULTS[name] = fn() or {}
        except Exception as error:  # noqa: BLE001  one failing experiment must not end the job
            RESULTS[name] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}
        RESULTS[name]["seconds"] = round(time.time() - started, 1)
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    print(json.dumps({name: RESULTS[name]}, default=str), flush=True)
    Path(out).write_text(json.dumps(RESULTS, indent=2, default=str))
    return RESULTS[name]


def gb(value):
    return round(value / 2**30, 2)


# ---------------------------------------------------------------- CPU side


def prepared_size(image_file, image_size):
    """(h, w) after common.native_aspect_image, from the file header only (same arithmetic, no resize)."""
    with PillowImage.open(image_file) as image:
        width, height = image.size
    scale = image_size / (width * height) ** 0.5
    scale *= min(1.0, MAX_SIDE_FACTOR * image_size / (max(width, height) * scale))
    side = lambda n: max(PATCH_SIZE, round(n * scale / PATCH_SIZE) * PATCH_SIZE)  # noqa: E731
    return side(height), side(width)


def cpu_prep(rows, image_size):
    files = rows["image_file"].tolist()
    for f in files:  # warm the page cache so that every variant reads from memory
        Path(f).read_bytes()
    job = partial(prepared_jpeg, image_size=image_size)
    workers = min(32, os.cpu_count() or 1)
    out = {"images": len(files), "cpu_count": os.cpu_count(), "workers": workers}
    started = time.perf_counter()
    for f in files:
        job(f)
    out["serial_img_per_s"] = rate(len(files), time.perf_counter() - started)
    for label, pool in (("threads", ThreadPoolExecutor), ("processes", ProcessPoolExecutor)):
        try:
            started = time.perf_counter()
            with pool(workers) as executor:
                list(executor.map(job, files, chunksize=8))
            out[f"{label}_img_per_s"] = rate(len(files), time.perf_counter() - started)
        except Exception as error:  # noqa: BLE001
            out[f"{label}_error"] = f"{type(error).__name__}: {error}"
    return out


def shape_stats(sample_rows, csv, image_size, batch_sizes=(8, 16)):
    """How many exact-shape groups there are, in the sample and in the whole csv (as on Saturday's 5,292 images)."""
    out = {}
    with ThreadPoolExecutor(16) as executor:
        for label, files in (("sample", sample_rows["image_file"].tolist()), ("full_csv", read_part(csv)["image_file"].tolist())):
            counts = Counter(executor.map(lambda f: prepared_size(f, image_size), files))
            stats = {"images": len(files), "distinct_shapes": len(counts), "top_shapes": [[list(s), n] for s, n in counts.most_common(5)]}
            for b in batch_sizes:
                stats[f"frac_in_full_batches_of_{b}"] = round(sum(n // b * b for n in counts.values()) / max(len(files), 1), 3)
                stats[f"encoder_calls_at_{b}"] = sum(-(-n // b) for n in counts.values())
            out[label] = stats
    return out


def prepare(processor, row, path, image_size):
    """encode_row's CPU half: prompt ids with image placeholders, plus the cropped pixel tensor and its (h, w)."""
    with open(path, "wb") as handle:
        handle.write(prepared_jpeg(row["image_file"], image_size=image_size))
    with TEMPLATE_LOCK:
        inputs = processor.apply_chat_template(
            conversation(path, context(row)), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
    if len(inputs["image_sizes"]) != 1:
        raise RuntimeError("expected exactly one image per prompt")
    h, w = (int(v) for v in inputs["image_sizes"][0])
    return inputs["input_ids"][0], inputs["pixel_values"][0, :, :h, :w].contiguous(), (h, w)


def with_codes(ids, codes, config):
    """Prompt ids with each image placeholder replaced by the image's vocab id, as in imagetokens.encode_row."""
    ids = ids.clone()
    mask = ids == config.image_token_id
    if int(mask.sum()) != codes.numel():
        raise RuntimeError(f"{int(mask.sum())} image placeholders but {codes.numel()} image codes")
    ids[mask] = codes.flatten().cpu() + config.image_token_offset
    return ids.numpy().astype(np.int32)


# ---------------------------------------------------------------- vision tokenizer


@torch.no_grad()
def encode_batch(encode, pixels, device, channels_last=False):
    x = torch.stack(pixels).to(device, non_blocking=True)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", enabled=False):
        return encode(x).cpu()


def shape_batches(items, batch_size):
    """Indices grouped by exactly equal (h, w), in chunks of batch_size. No padding, so nothing perturbs the codes:
    GroupNorm, the global attention and the argmax all act per image."""
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item[2]].append(i)
    return [g[s : s + batch_size] for g in groups.values() for s in range(0, len(g), batch_size)]


def encode_all(encode, items, device, batch_size, channels_last=False):
    """Codes per item (None if the budget ran out) and img/s, after one untimed warm-up batch."""
    batches = shape_batches(items, batch_size)
    encode_batch(encode, [items[i][1] for i in batches[0]], device, channels_last)
    codes, done = [None] * len(items), 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    for index in batches:
        if remaining() < 15:
            break
        for i, c in zip(index, encode_batch(encode, [items[i][1] for i in index], device, channels_last)):
            codes[i] = c
        done += len(index)
    torch.cuda.synchronize()
    return codes, rate(done, time.perf_counter() - started), done


def flips(codes, reference):
    pairs = [(c, r) for c, r in zip(codes, reference) if c is not None and r is not None]
    changed = sum(int((c != r).sum()) for c, r in pairs)
    total = sum(r.numel() for _, r in pairs)
    return {
        "images_compared": len(pairs),
        "code_flip_rate": round(changed / max(total, 1), 6),
        "images_with_flips": sum(bool((c != r).any()) for c, r in pairs),
        "identical": changed == 0 and len(pairs) > 0,
    }


def encode_variant(state, encode, batch_size, label, channels_last=False):
    subset = state["variant_idx"]
    items = [state["items"][i] for i in subset]
    codes, img_s, done = encode_all(encode, items, state["device"], batch_size, channels_last)
    out = {"batch_size": batch_size, "images": done, "img_per_s": img_s, **flips(codes, [state["ref"][i] for i in subset])}
    out["speedup_vs_unbatched"] = round(img_s / max(state["ref_rate"], 1e-9), 2)
    out["peak_gb"] = gb(torch.cuda.max_memory_allocated())
    state["variants"][label] = out
    return out


# ---------------------------------------------------------------- language model


def head_logits(output):
    """The classifier's logits as one flat list, whether it returns a list of heads or a dict of head lists."""
    if isinstance(output, dict):
        return [logits for heads in output.values() for logits in heads]
    return list(output)


@torch.no_grad()
def lm_forward(classifier, device, pad_id, records, batch_size, bucketed=True, warmup=True):
    """Timed forward passes (heads, softmax and copy to CPU included, like predict) over cached token ids."""
    examples = [(r, False) for r in records]
    batches = length_batches(list(examples), batch_size, shuffle=False) if bucketed else [
        examples[i : i + batch_size] for i in range(0, len(examples), batch_size)
    ]
    suffix = 0 if SUFFIX.get("ids") is None else len(SUFFIX["ids"])  # dimension queries appended by token_batch
    lengths = {r["image_id"]: len(TOKENS[r["image_id"]]) + suffix for r in records}
    real = sum(lengths.values())
    padded = sum(len(b) * max(lengths[r["image_id"]] for r, _ in b) for b in batches)
    if warmup:
        torch.cuda.reset_peak_memory_stats()
        classifier(token_batch(device, batches[0], pad_id))
    torch.cuda.synchronize()
    started, done, tokens = time.perf_counter(), 0, 0
    for batch in batches:
        if remaining() < 10:
            break
        for logits in head_logits(classifier(token_batch(device, batch, pad_id))):
            logits.float().softmax(-1).cpu()
        done += len(batch)
        tokens += sum(lengths[r["image_id"]] for r, _ in batch)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return {
        "batch_size": batch_size,
        "bucketed": bucketed,
        "images": done,
        "img_per_s": rate(done, seconds),
        "tokens_per_s": round(tokens / max(seconds, 1e-9)),
        "mean_len": round(real / len(records), 1),
        "padding_frac": round(1 - real / padded, 4),
        "peak_gb": gb(torch.cuda.max_memory_allocated()),
        "peak_reserved_gb": gb(torch.cuda.max_memory_reserved()),
    }


@torch.no_grad()
def head_argmax(classifier, device, pad_id, records):
    logits = head_logits(classifier(token_batch(device, [(r, False) for r in records], pad_id)))
    return torch.stack([l.float().argmax(-1).cpu() for l in logits])


def set_attention(model, implementation):
    """Switch the language model's attention kernel; returns the implementation the text config now reports."""
    language_model = backbone(model).language_model
    try:
        language_model.set_attn_implementation(implementation)
    except Exception:  # noqa: BLE001  older transformers: the attention layers read config._attn_implementation
        language_model.config._attn_implementation = implementation
    return language_model.config._attn_implementation


def load_language_model(model_dir, run_dir, processor):
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model

    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if run_dir:
        model = PeftModel.from_pretrained(model, Path(run_dir) / "adapter")
    else:  # same shape and cost as the trained adapter (B starts at zero)
        model = get_peft_model(model, LoraConfig(
            r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, bias="none",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)",
        ))
    model.eval()
    classifier = Classifier(model, processor).eval()
    heads = "initialised from lm_head (speed is the same)"
    if run_dir:
        try:  # heads.pt has been {dimension: state} and may become one heads state_dict; speed does not depend on it
            state = torch.load(Path(run_dir) / "heads.pt", map_location="cuda:0")
            if set(state) == {"query", "pooled"}:
                for kind in ("query", "pooled"):
                    for d, head in zip(DIMENSIONS, getattr(classifier, f"{kind}_heads")):
                        head.load_state_dict(state[kind][d])
            elif set(state) == set(DIMENSIONS) and len(classifier.heads) == len(DIMENSIONS):
                for d, head in zip(DIMENSIONS, classifier.heads):
                    head.load_state_dict(state[d])
            else:
                classifier.heads.load_state_dict(state)
            heads = "trained"
        except Exception as error:  # noqa: BLE001
            heads = f"not loaded ({type(error).__name__}: {error})"[:200]
    return classifier, heads


# ---------------------------------------------------------------- end to end


def end_to_end(state, classifier, encode, lm_batch, enc_cfg, price):
    """Wall clock from image files to class probabilities, models already loaded. CPU prep runs in threads while the
    GPU encodes each exact-shape bucket as soon as it is full; then the length-bucketed forward pass with heads."""
    rows, processor, config, device = state["rows"], state["processor"], state["config"], state["device"]
    records = rows.to_dict("records")
    batch_size, channels_last = enc_cfg["batch_size"], enc_cfg.get("channels_last", False)
    torch.backends.cudnn.benchmark = enc_cfg.get("cudnn_benchmark", False)
    items, codes, buckets = [None] * len(records), [None] * len(records), defaultdict(list)

    def flush(index):
        for i, c in zip(index, encode_batch(encode, [items[i][1] for i in index], device, channels_last)):
            codes[i] = c

    def job(i):
        return i, *prepare(processor, records[i], f"{state['tmp']}/e2e_{i}.jpg", state["image_size"])

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as executor:
        for i, ids, pixels, size in executor.map(job, range(len(records))):
            items[i] = (ids, pixels, size)
            buckets[size].append(i)
            if len(buckets[size]) == batch_size:
                flush(buckets.pop(size))
        for index in buckets.values():
            flush(index)
    for i, record in enumerate(records):
        TOKENS[record["image_id"]] = with_codes(items[i][0], codes[i], config)
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    forward = lm_forward(classifier, device, state["pad_id"], records, lm_batch, warmup=False)
    seconds = time.perf_counter() - started
    if forward["images"] < len(records):
        raise RuntimeError(f"time budget ran out after {forward['images']} of {len(records)} forward passes")
    torch.backends.cudnn.benchmark = False
    img_s = rate(len(records), seconds)
    out = {
        "images": len(records),
        "encoder": enc_cfg,
        "lm_batch": lm_batch,
        "img_per_s": img_s,
        "prep_and_encode_img_per_s": rate(len(records), encoded - started),
        "forward_img_per_s": forward["img_per_s"],
        "peak_gb": gb(torch.cuda.max_memory_allocated()),
        "usd_per_100k": cost_per_100k(img_s, price),
        "minutes_for_final_5292": round(FINAL_IMAGES / max(img_s, 1e-9) / 60, 1),
    }
    if state.get("ref"):
        out["codes_vs_reference"] = flips(codes, state["ref"])
    return out


# ---------------------------------------------------------------- main


def main(args):
    global DEADLINE
    DEADLINE = time.time() + args.budget
    import transformers

    model_dir = args.model_dir
    if not Path(model_dir).is_dir():
        from huggingface_hub import snapshot_download

        started = time.time()
        model_dir = snapshot_download(model_dir)
        RESULTS["download_seconds"] = round(time.time() - started)
    csv = Path(args.csv) if args.csv else DATA_DIR / "dev.csv"
    rows = read_part(csv)
    rows = rows.sample(n=min(args.n, len(rows)), random_state=SEED).reset_index(drop=True)
    records = rows.to_dict("records")
    out = args.out

    # CPU experiments first: the process pool must fork before CUDA is initialised.
    run("cpu_prep", lambda: cpu_prep(rows, args.image_size), out)
    run("shapes", lambda: shape_stats(rows, csv, args.image_size), out)

    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    price = args.price if args.price is not None else gpu_price(name)
    RESULTS["env"] = {
        "gpu": name, "gpu_memory_gb": gb(torch.cuda.get_device_properties(0).total_memory), "usd_per_hour": price,
        "torch": torch.__version__, "transformers": transformers.__version__, "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(), "flash_attn_installed": importlib.util.find_spec("flash_attn") is not None,
        "images": len(rows), "image_size": args.image_size,
    }
    state = {"rows": rows, "device": device, "image_size": args.image_size, "tmp": tempfile.mkdtemp(), "variants": {}}
    state["processor"] = transformers.AutoProcessor.from_pretrained(model_dir)

    # ---- (a) and (b): vision tokenizer
    def load_encoder():
        started = time.time()
        state["vt"], state["config"] = load_vision_tokenizer(model_dir, device)
        torch.backends.cudnn.benchmark = False
        return {"load_seconds": round(time.time() - started, 1), "memory_gb": gb(torch.cuda.memory_allocated()),
                "dtype": str(next(state["vt"].parameters()).dtype)}

    run("encoder_load", load_encoder, out)

    def prepare_items():
        processor = state["processor"]
        job = lambda i: prepare(processor, records[i], f"{state['tmp']}/{i}.jpg", args.image_size)  # noqa: E731
        started = time.perf_counter()
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as executor:
            state["items"] = list(executor.map(job, range(len(records))))
        return {"threaded_prepare_img_per_s": rate(len(records), time.perf_counter() - started)}

    run("cpu_prepare_template", prepare_items, out)

    def unbatched_reference():
        state["ref"], state["ref_rate"], done = encode_all(state["vt"].encode, state["items"], device, 1)
        n = min(args.variant_n, len(state["items"]))
        state["variant_idx"] = [i for i in range(n) if state["ref"][i] is not None]
        result = {"images": done, "img_per_s": state["ref_rate"], "peak_gb": gb(torch.cuda.max_memory_allocated())}
        state["variants"]["b1"] = {"batch_size": 1, "img_per_s": state["ref_rate"], "identical": True}
        if args.tokens_dir:  # do this GPU's strict-fp32 codes match the cached (T4) training-time tokens?
            cache = load_shards(sorted(Path(args.tokens_dir).rglob("*.npz")))
            same, compared, positions, differing = 0, 0, 0, 0
            for record, item, codes in zip(records, state["items"], state["ref"]):
                cached = cache.get(record["image_id"])
                if cached is None or codes is None:
                    continue
                mine = with_codes(item[0], codes, state["config"])
                compared += 1
                same += int(np.array_equal(mine, cached))
                if len(mine) == len(cached):
                    positions += len(mine)
                    differing += int((mine != cached).sum())
            result["vs_cached_tokens"] = {"compared": compared, "identical_sequences": same,
                                          "token_diff_rate": round(differing / max(positions, 1), 6)}
        return result

    run("encode_unbatched", unbatched_reference, out)

    def encode_row_check():
        k = min(32, len(records))
        started = time.perf_counter()
        sequences = [encode_row(state["processor"], state["vt"], state["config"], f"{state['tmp']}/{i}.jpg", context(records[i]))
                     for i in range(k)]
        seconds = time.perf_counter() - started
        same = sum(np.array_equal(s, with_codes(state["items"][i][0], state["ref"][i], state["config"])) for i, s in enumerate(sequences))
        return {"images": k, "img_per_s_current_path": rate(k, seconds), "identical_to_bench_path": f"{same}/{k}"}

    run("encode_row_check", encode_row_check, out)

    for b in args.encode_batches:
        run(f"encode_batched_b{b}", lambda b=b: encode_variant(state, state["vt"].encode, b, f"b{b}"), out)

    def best_exact_batch():
        exact = {k: v for k, v in state["variants"].items() if v.get("identical") and v.get("img_per_s")}
        return max(exact.values(), key=lambda v: v["img_per_s"])["batch_size"] if exact else 1

    def with_flag(label, setter):
        def experiment():
            setter(True)
            try:
                return encode_variant(state, state["vt"].encode, best_exact_batch(), label)
            finally:
                setter(False)
        return experiment

    def cudnn_benchmark(on):
        torch.backends.cudnn.benchmark = on

    def tf32(on):
        torch.backends.cudnn.allow_tf32 = on
        torch.backends.cuda.matmul.allow_tf32 = on

    run("encode_cudnn_benchmark", with_flag("cudnn_benchmark", cudnn_benchmark), out)

    def channels_last():
        vt = state["vt"]
        vt.to(memory_format=torch.channels_last)
        try:
            return encode_variant(state, vt.encode, best_exact_batch(), "channels_last", channels_last=True)
        finally:
            vt.to(memory_format=torch.contiguous_format)

    run("encode_channels_last", channels_last, out)
    run("encode_tf32", with_flag("tf32", tf32), out)

    variants = state["variants"]
    exact = [(label, v) for label, v in variants.items() if v.get("identical") and v.get("img_per_s")]
    label, best = max(exact, key=lambda lv: lv[1]["img_per_s"]) if exact else ("b1", {"batch_size": 1})
    enc_cfg = {"batch_size": best["batch_size"], "cudnn_benchmark": label == "cudnn_benchmark",
               "channels_last": label == "channels_last", "img_per_s": best.get("img_per_s")}
    RESULTS["best_exact_encoder"] = enc_cfg
    state.pop("vt", None)
    torch.cuda.empty_cache()

    # ---- (c), (d): language model
    def load_lm():
        started = time.time()
        state["classifier"], heads = load_language_model(model_dir, args.run, state["processor"])
        tokenizer = state["processor"].tokenizer
        state["pad_id"] = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        state.setdefault("config", state["classifier"].model.config)
        source = "bench encoder"
        for record, item, codes in zip(records, state.get("items") or [], state.get("ref") or []):
            if codes is not None:
                TOKENS[record["image_id"]] = with_codes(item[0], codes, state["config"])
        missing = [r for r in records if r["image_id"] not in TOKENS]
        if missing and args.tokens_dir:
            cache = load_shards(sorted(Path(args.tokens_dir).rglob("*.npz")))
            TOKENS.update({r["image_id"]: cache[r["image_id"]] for r in missing if r["image_id"] in cache})
            source += " + cached shards"
        missing = [r for r in records if r["image_id"] not in TOKENS]
        if missing:  # speed only: random ids of a typical length
            rng = np.random.default_rng(SEED)
            for r in missing:
                TOKENS[r["image_id"]] = rng.integers(1000, 50_000, int(rng.integers(680, 740))).astype(np.int32)
            source += f" + {len(missing)} synthetic"
        return {"load_seconds": round(time.time() - started, 1), "memory_gb": gb(torch.cuda.memory_allocated()),
                "adapter": "trained" if args.run else "fresh LoRA (same cost)", "heads": heads, "token_source": source}

    run("lm_load", load_lm, out)
    lm_rates, lm_batch = {}, None
    if "classifier" in state:
        classifier, pad_id = state["classifier"], state["pad_id"]
        for b in args.lm_batches:
            subset = records[: min(64, len(records))] if b == 1 else records
            result = run(f"lm_bs{b}", lambda b=b, s=subset: lm_forward(classifier, device, pad_id, s, b), out)
            if result.get("img_per_s"):
                lm_rates[b] = result["img_per_s"]
                result["lm_only_usd_per_100k"] = cost_per_100k(result["img_per_s"], price)
        run("lm_bs16_unbucketed", lambda: lm_forward(classifier, device, pad_id, records, 16, bucketed=False), out)
        lm_batch = max(lm_rates, key=lm_rates.get) if lm_rates else 16

        # ---- (e) end to end, with the encoder inside the loaded model
        def e2e():
            vt = backbone(classifier.model).vision_tokenizer
            if next(vt.parameters()).dtype != torch.float32:
                raise RuntimeError("the vision tokenizer inside the loaded model is not fp32")
            return end_to_end(state, classifier, vt.encode, lm_batch, enc_cfg, price)

        run("end_to_end", e2e, out, min_seconds=40)

        # ---- (d) attention kernels
        probe = records[: min(lm_batch, len(records))]
        reference_argmax = None
        try:
            reference_argmax = head_argmax(classifier, device, pad_id, probe)
        except Exception:  # noqa: BLE001
            pass
        candidates = ["sdpa", "flash_attention_2"]
        if importlib.util.find_spec("kernels") is not None:
            candidates.append("kernels-community/flash-attn")
        for implementation in candidates:
            def attention(implementation=implementation):
                if implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
                    return {"skipped": "flash_attn not installed"}
                active = set_attention(classifier.model, implementation)
                try:
                    result = {"active_implementation": active, **lm_forward(classifier, device, pad_id, records, lm_batch)}
                    if reference_argmax is not None:
                        same = head_argmax(classifier, device, pad_id, probe) == reference_argmax
                        result["head_argmax_agreement_vs_sdpa"] = round(same.float().mean().item(), 4)
                    return result
                finally:
                    set_attention(classifier.model, "sdpa")
            run(f"attn_{implementation.replace('/', '_')}", attention, out)

        def lora_merged():
            if not hasattr(classifier.model, "merge_and_unload"):
                return {"skipped": "model is not a PeftModel"}
            before = head_argmax(classifier, device, pad_id, probe)
            classifier.model = classifier.model.merge_and_unload()
            result = lm_forward(classifier, device, pad_id, records, lm_batch)
            result["head_argmax_agreement_vs_unmerged"] = round((head_argmax(classifier, device, pad_id, probe) == before).float().mean().item(), 4)
            if lm_rates.get(lm_batch):
                result["speedup_vs_unmerged"] = round(result["img_per_s"] / lm_rates[lm_batch], 3)
            return result

        run("lora_merged", lora_merged, out)

        # ---- (b) torch.compile of the encoder, last because each new shape compiles anew
        def compiled_encoder():
            items, ref = state.get("items"), state.get("ref")
            if not items or not ref:
                return {"skipped": "no reference codes"}
            vt = backbone(classifier.model).vision_tokenizer
            groups = defaultdict(list)
            for i, item in enumerate(items):
                if ref[i] is not None:
                    groups[item[2]].append(i)
            largest = sorted(groups.values(), key=len, reverse=True)[:2]
            b = max(1, min(enc_cfg["batch_size"], len(largest[0])))
            compiled = torch.compile(vt.encode, dynamic=False)
            result = {"batch_size": b, "shapes": [list(items[g[0]][2]) for g in largest], "compile_seconds": []}
            eager_s = compiled_s = 0.0
            n, codes = 0, [None] * len(items)
            for group in largest:
                batches = [group[s : s + b] for s in range(0, len(group) // b * b, b)] or [group]
                started = time.perf_counter()
                encode_batch(compiled, [items[i][1] for i in batches[0]], device)
                result["compile_seconds"].append(round(time.perf_counter() - started, 1))
                for index in batches:
                    if remaining() < 15:
                        break
                    pixels = [items[i][1] for i in index]
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    encode_batch(vt.encode, pixels, device)
                    t2 = time.perf_counter()
                    for i, c in zip(index, encode_batch(compiled, pixels, device)):
                        codes[i] = c
                    eager_s += t2 - t
                    compiled_s += time.perf_counter() - t2
                    n += len(index)
            result.update({"images": n, "eager_img_per_s": rate(n, eager_s), "compiled_img_per_s": rate(n, compiled_s),
                           **flips(codes, ref)})
            return result

        run("encode_torch_compile", compiled_encoder, out, min_seconds=60)

    # ---- summary
    e2e_result = RESULTS.get("end_to_end", {})
    enc, lm16 = RESULTS.get("encode_row_check", {}).get("img_per_s_current_path"), lm_rates.get(16)
    current = round(1 / (1 / enc + 1 / lm16), 2) if enc and lm16 else None
    RESULTS["summary"] = {
        "gpu": name, "usd_per_hour": price,
        "best_exact_encoder": enc_cfg, "best_lm_batch": lm_batch,
        "lm_img_per_s": lm_rates,
        "end_to_end_img_per_s": e2e_result.get("img_per_s"),
        "end_to_end_usd_per_100k": e2e_result.get("usd_per_100k"),
        "current_predict_py_estimate_img_per_s": current,
        "current_predict_py_usd_per_100k": cost_per_100k(current, price),
        "load_seconds": (RESULTS.get("encoder_load", {}).get("load_seconds"), RESULTS.get("lm_load", {}).get("load_seconds")),
        "peak_gb_end_to_end": e2e_result.get("peak_gb"),
        "total_seconds": round(time.time() - (DEADLINE - args.budget)),
    }
    print(json.dumps({"summary": RESULTS["summary"]}, default=str), flush=True)
    Path(out).write_text(json.dumps(RESULTS, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="local Apertus v1.5 dir (or a hub id, downloaded first)")
    parser.add_argument("--run", default="", help="trained run dir with adapter/ and heads.pt; default: fresh LoRA")
    parser.add_argument("--csv", default="", help="default: dev.csv in GALAXUS_DATA")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--variant-n", type=int, default=160, help="images per encoder variant")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--encode-batches", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    parser.add_argument("--lm-batches", type=lambda s: [int(x) for x in s.split(",")], default=[1, 8, 16, 32])
    parser.add_argument("--tokens-dir", default="", help="cached token shards, to compare this GPU's codes with them")
    parser.add_argument("--price", type=float, default=None, help="$ per GPU hour; default from the GPU name")
    parser.add_argument("--budget", type=float, default=540, help="seconds for all experiments, model loads included")
    parser.add_argument("--out", default="bench.json")
    main(parser.parse_args())
