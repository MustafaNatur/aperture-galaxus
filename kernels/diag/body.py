import subprocess
import traceback

STARTED = time.time()


def shell(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout[-3000:], result.stderr[-2000:], flush=True)
    return result.returncode


def stage(name):
    print(f"\n===== {name} | {time.time() - STARTED:.0f}s =====", flush=True)


stage("install the swiss-ai transformers fork (model card)")
shell("pip install -q 'transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' accelerate 2>&1 | tail -3")
shell("pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate|bitsandbytes) '")
from huggingface_hub import snapshot_download

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/tmp/apertus8b")
shell("ls -la /tmp/apertus8b; head -c 1500 /tmp/apertus8b/config.json")

import torch
import transformers

print("transformers", transformers.__version__, "| bf16 supported:", torch.cuda.is_bf16_supported())
train_rows, holdout_rows = frozen_split()
model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
processor = transformers.AutoProcessor.from_pretrained(model_dir)


def context(row):
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


def image_file(row, size):
    path = f"/tmp/img_{size}.jpg"
    open(path, "wb").write(prepared_jpeg(row["image_file"], image_size=size))
    return path


for dtype_name in ("bfloat16",):
    stage(f"load in {dtype_name}")
    try:
        model, info = model_class.from_pretrained(
            model_dir, dtype=getattr(torch, dtype_name), device_map="auto", output_loading_info=True
        )
        model.eval()
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            values = list(info.get(key, []))
            print(key, len(values), values[:5])
        print("GPU memory GB:", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
        for row in holdout_rows.iloc[:3].to_dict("records"):
            inputs = model_inputs(processor, model, image_file(row, 384), context(row) + "\nDescribe the image in one sentence.")
            with torch.inference_mode():
                output = model(**inputs, output_hidden_states=True, use_cache=False)
                finite = [bool(torch.isfinite(h).all()) for h in output.hidden_states]
                generated = model.generate(**inputs, max_new_tokens=40, do_sample=False)
            first_bad = finite.index(False) if False in finite else None
            print(f"tokens {inputs['input_ids'].shape[1]} | first non-finite layer {first_bad} of {len(finite)}")
            print("  ->", processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            print("  truth:", row["subject"], row["background"], row["perspective"], "|", row["product_title"][:60])
        for size in (256, 384):
            seconds = []
            for row in holdout_rows.iloc[3:9].to_dict("records"):
                (_, n_tokens), took = timed(extract_one, processor, model, image_file(row, size), context(row))
                seconds.append(took)
            print(f"size {size}: {np.median(seconds[1:]):.2f}s/img, {n_tokens} tokens")
        del model
        torch.cuda.empty_cache()
    except Exception:
        traceback.print_exc()

stage("done")
