"""Encode each image once into Apertus's own image tokens, then train and infer on token ids only.

Apertus v1.5 turns an image into discrete codes with its frozen vision tokenizer (an EMU3.5-style VQ encoder, one
code per 16x16 pixels, run in fp32) and looks those codes up in the shared text vocabulary
(`code + image_token_offset`). The codes are a deterministic argmax, so feeding the language model the cached vocab
ids in place of the image placeholders is exactly what the model does internally. Encoding is therefore done once
per image (and once per mirrored image), not once per epoch, per ablation and per prediction pass.
"""

import numpy as np

from common import PROMPT

SHORT_PROMPT = PROMPT


def load_vision_tokenizer(model_dir, device):
    """Only Apertus's vision tokenizer (0.9 GB, fp32) plus the config, without the 8B language model.

    Codes are an argmax over a 131k codebook, so precision matters: half precision flips ~7% of codes (Apertus 1.5
    report, section 2.3.1). TF32 is switched off so A100/H200 encodings match the strict-fp32 T4 encodings used for
    training, and encoding never runs under autocast.
    """
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5VisionTokenizerModel

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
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
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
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


def load_shards(paths, image_size=None):
    """{image_id: int32 token array} from shards; with image_size, only shards encoded at that size."""
    out = {}
    for path in paths:
        shard = np.load(path)
        if image_size is not None and ("image_size" not in shard or int(shard["image_size"]) != image_size):
            continue
        tokens, offsets = shard["tokens"], shard["offsets"]
        for i, image_id in enumerate(shard["ids"].tolist()):
            out[image_id] = tokens[offsets[i] : offsets[i + 1]]
    return out
