"""LoRA finetune of Apertus v1.5 8B with one-pass classification heads (no text generation).

One forward pass per image reads [task prompt, image, product context]. The final-layer hidden state of the last
prompt token feeds six linear heads, one per dimension. Each head starts as Apertus's own output layer
(lm_head) restricted to the class names, so before training the heads already score classes with Apertus's
vocabulary. LoRA adapts the language model. Loss: cross entropy on human labels only, per dimension.

Environment: GALAXUS_DATA (competition folder), OUT_DIR, EPOCHS, LIMIT (smoke test), IMAGE_SIZE.
"""

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import CLASSES, DATA_DIR, DIMENSIONS, MIRRORED_PERSPECTIVES, PROMPT, frozen_split, prepared_jpeg, read_part, score_predictions
from imagetokens import load_shards

SEED = 3407
EPOCHS = float(os.environ.get("EPOCHS", "2"))
LIMIT = int(os.environ.get("LIMIT", "0"))
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "384"))
BATCH = int(os.environ.get("BATCH", "4"))
ACCUM = int(os.environ.get("ACCUM", "4"))
LR_LORA = float(os.environ.get("LR_LORA", "1e-4"))
LR_HEAD = float(os.environ.get("LR_HEAD", "1e-3"))
LORA_R = int(os.environ.get("LORA_R", "16"))
RARE_TARGET, MAX_REPEATS = 200, 3
OUT_DIR = Path(os.environ.get("OUT_DIR", "/data/run"))
TOKENS_DIR = os.environ.get("TOKENS_DIR", "")
GRAD_CKPT = os.environ.get("GRAD_CKPT", "1") == "1"
FROZEN_FEATS = os.environ.get("FROZEN_FEATS", "0") == "1"
PRED_BATCH = int(os.environ.get("PRED_BATCH", "16"))
TOKENS = {}


def context(row):
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


def targets(row, mirrored=False):
    """Class index per dimension for human labels, -100 elsewhere."""
    out = []
    for dimension in DIMENSIONS:
        value = row[dimension]
        if mirrored and dimension == "perspective":
            value = MIRRORED_PERSPECTIVES[value]
        human = row[f"{dimension}_source"] == "human" and value in CLASSES[dimension]
        out.append(CLASSES[dimension].index(value) if human else -100)
    return out


def mirrorable(row):
    return (
        row["perspective_source"] == "human"
        and row["perspective"] in MIRRORED_PERSPECTIVES
        and row["text_classification"] == "none"
        and row["text_language"] == "none"
    )


def training_examples(rows):
    """(row, mirrored) pairs with repeats of rare classes, as in the organisers' recipe."""
    records = rows.to_dict("records")
    counts = {}
    for row in records:
        for d, t in zip(DIMENSIONS, targets(row)):
            if t >= 0:
                counts[(d, t)] = counts.get((d, t), 0) + 1
    examples = []
    for row in records:
        human = [(d, t) for d, t in zip(DIMENSIONS, targets(row)) if t >= 0]
        rarest = min((counts[k] for k in human), default=RARE_TARGET)
        repeat = min(MAX_REPEATS, max(1, math.ceil(RARE_TARGET / rarest)))
        examples += [(row, False)] * repeat
        if mirrorable(row) and (not TOKENS or row["image_id"] + "_m" in TOKENS):
            examples.append((row, True))
    return examples


def backbone(model):
    """The Apertus transformer without lm_head (LoRA layers stay in place): no 131k-vocab projection per token."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


class Classifier(nn.Module):
    """Apertus (with LoRA) plus six heads initialised from its own lm_head rows for the class names."""

    def __init__(self, model, processor):
        super().__init__()
        self.model = model
        tokenizer = processor.tokenizer
        lm_head = model.get_output_embeddings().weight.detach().float()
        self.heads = nn.ModuleList()
        for dimension in DIMENSIONS:
            rows = []
            for name in CLASSES[dimension]:
                ids = tokenizer(" " + name.replace("_", " "), add_special_tokens=False)["input_ids"]
                rows.append(lm_head[ids].mean(0))
            head = nn.Linear(2 * lm_head.shape[1], len(CLASSES[dimension]), bias=True)
            with torch.no_grad():
                head.weight.zero_()
                head.weight[:, : lm_head.shape[1]].copy_(torch.stack(rows))
                head.bias.zero_()
            self.heads.append(head.to(lm_head.device))

    def forward(self, inputs):
        hidden = backbone(self.model)(**inputs, use_cache=False).last_hidden_state
        mask = inputs["attention_mask"]
        last = mask.sum(1) - 1
        last_state = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        mean_state = ((hidden * weights).sum(1) / weights.sum(1)).float()
        pooled = torch.cat([last_state, mean_state], dim=1)
        return [head(pooled.to(head.weight.device)) for head in self.heads]


def token_batch(device, batch, pad_id):
    """Right-padded batch from cached token ids (image codes already in place): no image work at all."""
    seqs = [TOKENS[row["image_id"] + ("_m" if mirrored else "")] for row, mirrored in batch]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.from_numpy(s.astype(np.int64))
        mask[i, : len(s)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def batch_inputs(processor, device, batch, image_dir="/tmp/train_imgs"):
    """Tokenised, right-padded batch of chats for (row, mirrored) pairs."""
    if TOKENS:
        pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0
        return token_batch(device, batch, pad_id)
    os.makedirs(image_dir, exist_ok=True)
    conversations = []
    for i, (row, mirrored) in enumerate(batch):
        path = f"{image_dir}/{os.getpid()}_{i}.jpg"
        open(path, "wb").write(prepared_jpeg(row["image_file"], mirrored=mirrored, image_size=IMAGE_SIZE))
        conversations.append([
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": [{"type": "image", "url": path}, {"type": "text", "text": context(row)}]},
        ])
    processor.tokenizer.padding_side = "right"
    inputs = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True
    )
    return inputs.to(device)


def seq_len(row, mirrored=False):
    key = row["image_id"] + ("_m" if mirrored else "")
    return len(TOKENS[key]) if key in TOKENS else 0


def length_batches(examples, batch_size, shuffle=True):
    """Batches of similar length (little padding); batch order shuffled for training."""
    if shuffle:
        random.shuffle(examples)
    batches = []
    chunk = batch_size * 64
    for start in range(0, len(examples), chunk):
        group = sorted(examples[start : start + chunk], key=lambda e: seq_len(*e))
        batches += [group[i : i + batch_size] for i in range(0, len(group), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


@torch.no_grad()
def predict(classifier, processor, device, rows, batch_size=PRED_BATCH):
    """Class probabilities per dimension for rows (unmirrored), batched by length, returned in row order."""
    classifier.eval()
    records = rows.to_dict("records")
    order = sorted(range(len(records)), key=lambda i: seq_len(records[i]))
    probs = {d: np.zeros((len(records), len(CLASSES[d])), np.float32) for d in DIMENSIONS}
    torch.cuda.synchronize()
    started = time.time()
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        batch = [(records[i], False) for i in index]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = classifier(batch_inputs(processor, device, batch, "/tmp/pred_imgs"))
        for d, l in zip(DIMENSIONS, logits):
            probs[d][index] = F.softmax(l.float(), -1).cpu().numpy()
    torch.cuda.synchronize()
    seconds = time.time() - started
    print(f"predicted {len(records)} images in {seconds:.0f}s = {len(records) / max(seconds, 1e-9):.2f} img/s (language model only; image tokens cached)", flush=True)
    classifier.train()
    return probs, len(records) / max(seconds, 1e-9)


@torch.no_grad()
def extract_frozen(model, processor, device, rows_by_part, out_dir, batch_size=PRED_BATCH):
    """Frozen Apertus features for the free head experiments: last-token states at 4 depths + sequence mean."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for part, (rows, mirrored) in rows_by_part.items():
        records = rows.to_dict("records")
        order = sorted(range(len(records)), key=lambda i: seq_len(records[i], mirrored))
        feats = None
        started = time.time()
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            inputs = batch_inputs(processor, device, [(records[i], mirrored) for i in index])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                states = backbone(model)(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            n = len(states) - 1
            last = inputs["attention_mask"].sum(1) - 1
            rows_i = torch.arange(len(index), device=last.device)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            parts = [states[k][rows_i, last].float() for k in (n // 2, 3 * n // 4, n - 4, n)]
            parts.append((states[n // 2].float() * mask).sum(1) / mask.sum(1))
            x = torch.cat(parts, dim=1).cpu().numpy().astype(np.float16)
            if feats is None:
                feats = np.zeros((len(records), x.shape[1]), np.float16)
            feats[index] = x
        ids = [r["image_id"] + ("_m" if mirrored else "") for r in records]
        np.savez(out_dir / f"{part}_00000.npz", ids=np.array(ids), x=feats)
        print(f"frozen features {part}: {len(records)} images in {time.time() - started:.0f}s", flush=True)


def answers_from(rows, probs):
    return {
        image_id: {d: CLASSES[d][int(probs[d][i].argmax())] for d in DIMENSIONS}
        for i, image_id in enumerate(rows["image_id"])
    }


def main(model_dir):
    import transformers
    from peft import LoraConfig, get_peft_model

    random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, holdout_rows = frozen_split()
    if TOKENS_DIR:
        TOKENS.update(load_shards(sorted(Path(TOKENS_DIR).rglob("*.npz"))))
        keep = lambda rows: rows[rows["image_id"].isin(TOKENS)].reset_index(drop=True)
        print(f"cached token sequences: {len(TOKENS)}; train {len(train_rows)} -> {len(keep(train_rows))}, holdout {len(holdout_rows)} -> {len(keep(holdout_rows))}")
        train_rows, holdout_rows = keep(train_rows), keep(holdout_rows)
    if LIMIT:
        train_rows, holdout_rows = train_rows.iloc[:LIMIT], holdout_rows.iloc[: max(16, LIMIT // 4)]
    model_class = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    model = model_class.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    device = torch.device("cuda:0")
    if FROZEN_FEATS:
        dev_rows = read_part(DATA_DIR / "dev.csv")
        dev_rows = dev_rows[dev_rows["image_id"].isin(TOKENS)].reset_index(drop=True) if TOKENS else dev_rows
        mirror_rows = train_rows[[mirrorable(r) and (not TOKENS or r["image_id"] + "_m" in TOKENS) for r in train_rows.to_dict("records")]].reset_index(drop=True)
        extract_frozen(model, processor, device, {"holdout": (holdout_rows, False), "train": (train_rows, False),
                                                  "trainmirror": (mirror_rows, True), "dev": (dev_rows, False)}, OUT_DIR / "frozen_feats")
    if GRAD_CKPT:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    classifier = Classifier(model, processor)

    examples = training_examples(train_rows)
    steps_per_epoch = math.ceil(len(examples) / (BATCH * ACCUM))
    total_steps = max(1, int(steps_per_epoch * EPOCHS))
    print(f"{len(train_rows)} train images -> {len(examples)} examples/epoch, {total_steps} optimizer steps", flush=True)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": LR_LORA}, {"params": classifier.heads.parameters(), "lr": LR_HEAD}], weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total_steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )
    step, started, running = 0, time.time(), []
    classifier.train()
    while step < total_steps:
        for batch_index, batch in enumerate(length_batches(examples, BATCH)):
            y = torch.tensor([targets(row, mirrored) for row, mirrored in batch], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = classifier(batch_inputs(processor, device, batch))
            losses = [F.cross_entropy(l.float(), y[:, k], ignore_index=-100) for k, l in enumerate(logits) if (y[:, k] >= 0).any()]
            loss = torch.stack(losses).mean() / ACCUM
            loss.backward()
            running.append(loss.item() * ACCUM)
            if (batch_index + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(lora_params + list(classifier.heads.parameters()), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total_steps:
                    print(f"step {step}/{total_steps} | loss {np.mean(running[-80:]):.4f} | {time.time() - started:.0f}s | "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                if step >= total_steps:
                    break

    model.save_pretrained(OUT_DIR / "adapter")
    torch.save({d: h.state_dict() for d, h in zip(DIMENSIONS, classifier.heads)}, OUT_DIR / "heads.pt")
    probs, speed = predict(classifier, processor, device, holdout_rows)
    np.savez(OUT_DIR / "holdout_probs.npz", ids=np.array(holdout_rows["image_id"].tolist()), **probs)
    metrics = score_predictions(holdout_rows, answers_from(holdout_rows, probs), f"lora r{LORA_R} ep{EPOCHS} img{IMAGE_SIZE} | {speed:.2f} img/s")
    json.dump({"overall": metrics["overall"]["f1_macro"], "img_per_s": speed}, open(OUT_DIR / "holdout_score.json", "w"))
    for part in [p for p in os.environ.get("PREDICT", "dev").split(",") if p]:
        csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
        if not csv.exists():
            continue
        rows = read_part(csv)
        if TOKENS:
            rows = rows[rows["image_id"].isin(TOKENS)].reset_index(drop=True)
        if LIMIT:
            rows = rows.iloc[:LIMIT]
        probs, speed = predict(classifier, processor, device, rows)
        np.savez(OUT_DIR / f"{part}_probs.npz", ids=np.array(rows["image_id"].tolist()), **probs)
        with open(OUT_DIR / f"{part}.jsonl", "w") as out:
            for image_id, answer in answers_from(rows, probs).items():
                out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
