import shutil
import subprocess
import traceback
import types


def shell(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout[-4000:], result.stderr[-2000:])


def stage(name):
    print(f"\n===== {name} | {time.strftime('%H:%M:%S')} =====", flush=True)


EXPECTED_SPLIT = "96b1a7d62230bd00"

stage("environment")
shell("nvidia-smi; df -h /kaggle/working /tmp; free -g; python -V; pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|accelerate|vllm) '")
print(DATA_DIR, sorted(p.name for p in DATA_DIR.iterdir()))

stage("split")
train_rows, holdout_rows = frozen_split()
print(len(train_rows), "train |", len(holdout_rows), "holdout | split", split_hash(), "expected", EXPECTED_SPLIT)
assert split_hash() == EXPECTED_SPLIT, "holdout split differs from the local one"

stage("secrets")
secrets = {}
try:
    from kaggle_secrets import UserSecretsClient

    client = UserSecretsClient()
    for name in ("HF_TOKEN", "KEERA_KEY"):
        try:
            secrets[name] = client.get_secret(name)
            print(name, "present")
        except Exception as error:
            print(name, "missing:", type(error).__name__, str(error)[:200])
except Exception as error:
    print("no secrets client:", error)

stage("zero-shot Apertus 8B via the Hack Apertus API, 200 holdout images")
if "KEERA_KEY" in secrets:
    try:
        guideline = (DATA_DIR / "labeling_guideline.md").read_text()
        args = types.SimpleNamespace(
            model="apertus-v1-5-8b", base_url="https://gateway.keera.ch/api/v1", api_key=secrets["KEERA_KEY"], no_schema=False
        )
        system = system_prompt(guideline)
        rows = holdout_rows.iloc[:200].to_dict("records")
        answers, seconds, errors, samples = {}, [], 0, []
        with ThreadPoolExecutor(8) as pool:
            futures = {pool.submit(call, row, system, args): row["image_id"] for row in rows}
            for future in as_completed(futures):
                answer, raw, took = future.result()
                answers[futures[future]] = answer
                seconds.append(took)
                if raw.startswith("ERROR"):
                    errors += 1
                    if len(samples) < 3:
                        samples.append(raw[:300])
        print(f"errors {errors}, median {sorted(seconds)[len(seconds) // 2]:.2f}s per call, samples: {samples}")
        score_predictions(holdout_rows.iloc[:200], answers, "zeroshot 8B guideline, holdout[:200]")
    except Exception:
        traceback.print_exc()
else:
    print("skipped: KEERA_KEY not attached to this notebook")

stage("Apertus 8B on the Kaggle GPU")
if "HF_TOKEN" in secrets:
    try:
        os.environ["HF_TOKEN"] = secrets["HF_TOKEN"]
        from huggingface_hub import snapshot_download

        started = time.time()
        model_dir = snapshot_download("swiss-ai/Apertus-v1.5-8B", local_dir="/tmp/apertus8b")
        print(f"downloaded in {time.time() - started:.0f}s")
        shell("du -sh /tmp/apertus8b; ls /tmp/apertus8b | head -40; head -c 2500 /tmp/apertus8b/config.json")
        shell("pip install -q -U 'transformers>=5.24' peft accelerate bitsandbytes 2>&1 | tail -3")
        check = "python -c \"from transformers import AutoConfig, AutoProcessor; AutoConfig.from_pretrained('/tmp/apertus8b'); AutoProcessor.from_pretrained('/tmp/apertus8b'); print('apertus1p5 OK')\""
        if subprocess.run(check, shell=True).returncode != 0:
            print("released transformers cannot load it; installing the swiss-ai fork from the model card")
            shell("pip install -q 'transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' 2>&1 | tail -3")
            shell(check)
        shell("pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|accelerate) '")
        import torch
        import transformers

        print("transformers", transformers.__version__)
        model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
        processor = transformers.AutoProcessor.from_pretrained(model_dir)
        started = time.time()
        model = model_class.from_pretrained(model_dir, dtype=torch.float16, device_map="auto")
        print(f"loaded fp16 in {time.time() - started:.0f}s; memory per GPU:",
              [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
        row = holdout_rows.iloc[0]
        image_path = "/tmp/probe.jpg"
        open(image_path, "wb").write(prepared_jpeg(row["image_file"]))
        messages = [
            {"role": "system", "content": system_prompt("")},
            {"role": "user", "content": [{"type": "image", "url": image_path}, {"type": "text", "text": user_text(row)}]},
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        print("input tokens", inputs["input_ids"].shape)
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = time.time()
            model(**inputs)
            torch.cuda.synchronize()
            print(f"one forward pass {time.time() - started:.2f}s")
            output = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        print("generated:", processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        print("truth:", {d: row[d] for d in DIMENSIONS})
    except Exception:
        traceback.print_exc()
else:
    print("skipped: HF_TOKEN not attached to this notebook")

stage("done")
