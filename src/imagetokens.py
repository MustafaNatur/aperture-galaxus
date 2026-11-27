"""Encode each image once into Apertus's own image tokens, then train and infer on token ids only.

Apertus v1.5 turns an image into discrete codes with its frozen vision tokenizer (an EMU3.5-style VQ encoder, one
code per 16x16 pixels, run in fp32) and looks those codes up in the shared text vocabulary
(`code + image_token_offset`). The codes are a deterministic argmax, so feeding the language model the cached vocab
ids in place of the image placeholders is exactly what the model does internally. Encoding is therefore done once
per image (and once per mirrored image), not once per epoch, per ablation and per prediction pass.
"""

import numpy as np

SHORT_PROMPT = "Classify this product image along six dimensions."


def load_vision_tokenizer(model_dir, device):
    """Only Apertus's vision tokenizer (0.9 GB, fp32) plus the config, without the 8B language model."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5VisionTokenizerModel

    config = AutoConfig.from_pretrained(model_dir)
    tokenizer = Apertus1p5VisionTokenizerModel(config.vision_tokenizer_config)
    state = load_file(f"{model_dir}/model-vision_tokenizer-model.safetensors")
    state = {k.removeprefix("model.vision_tokenizer."): v for k, v in state.items()}
    missing, unexpected = tokenizer.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"vision tokenizer weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return tokenizer.to(device=device, dtype=torch.float32).eval(), config


def conversation(image_path, context_text):
    return [
        {"role": "system", "content": SHORT_PROMPT},
        {"role": "user", "content": [{"type": "image", "url": image_path}, {"type": "text", "text": context_text}]},
    ]


def encode_row(processor, vision_tokenizer, config, image_path, context_text):
    """The full prompt as token ids, with each image placeholder replaced by the image's own vocab id."""
    import torch

    inputs = processor.apply_chat_template(
        conversation(image_path, context_text), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    device = next(vision_tokenizer.parameters()).device
    pixel_values, sizes = inputs["pixel_values"].to(device), inputs["image_sizes"]
    with torch.no_grad():
        codes = []
        for image, size in zip(pixel_values, sizes):
            image = image[None, :, : int(size[0]), : int(size[1])]
            codes.append(vision_tokenizer.encode(image)[0].flatten() + config.image_token_offset)
        vocab = torch.cat(codes).cpu()
    ids = inputs["input_ids"][0].clone()
    mask = ids == config.image_token_id
    if int(mask.sum()) != len(vocab):
        raise RuntimeError(f"{int(mask.sum())} image placeholders but {len(vocab)} image codes")
    ids[mask] = vocab
    return ids.numpy().astype(np.int32)


def save_shard(path, ids, sequences, extra=None):
    """Variable-length token sequences as one flat int32 array plus offsets."""
    lengths = np.array([len(s) for s in sequences], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    np.savez(path, ids=np.array(ids), tokens=np.concatenate(sequences), offsets=offsets, **(extra or {}))


def load_shards(paths):
    """{image_id: int32 token array} from shards."""
    out = {}
    for path in paths:
        shard = np.load(path)
        tokens, offsets = shard["tokens"], shard["offsets"]
        for i, image_id in enumerate(shard["ids"].tolist()):
            out[image_id] = tokens[offsets[i] : offsets[i + 1]]
    return out
