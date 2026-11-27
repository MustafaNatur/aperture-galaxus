# Techniques we are not yet doing, ranked by leverage

These come on top of the work in progress: the 37-token SigLIP2 adapter, OCR, 512 px VQ, flip TTA and mirrors,
cross-fit calibration and soft constraints. On a 600-image holdout, differences under ~1 pt are noise. "Guess" means
not measured. A 1-epoch run is estimated at ≈0.7 H200-h ≈ $3.5 (4× the 24.8 img/s inference cost); check this
against the first run log.

| # | Technique | Expected Δ overall | GPU | Risk |
|---|---|---|---|---|
| 1 | Dense SigLIP tokens (256, pixel-unshuffle); A/B without VQ | +2–5 (guess) | +25% per run, or −50% without VQ | medium |
| 2 | Finetuned open-VLM teacher → soft labels on dev | +1–3 final (guess) | ≈$7 | medium |
| 3 | 3-fold product CV: OOF calibration, fold ensemble | +1–2 (guess) | ≈2 runs | low |
| 4 | Factorised perspective head, mirror consistency, top/bottom rotations | perspective +2–4 (guess) | ~0 | low |
| 5 | Sibling pooling within a product | text_language +1–2 (guess) | 0 | rules: ask |
| 6 | OCR-guided text crop as a second SigLIP view | text dimensions +1–3 (guess) | ~+10% tokens | medium |
| 7 | Second epoch | +0.5–1.5 (guess) | +1 run | low |

Without #1, the rest probably ends at 0.85–0.89: distillation cannot teach what the tokens do not carry.

## 1. Dense visual tokens

**Why.** A 6×6 average pool over SigLIP's 32×32 grid averages an ~85 px square into each token. That erases
nutrition tables, callouts and small text. Our largest gaps to Qwen are the fine-detail dimensions: perspective
−28, text_classification −19, text_language −14.
- Higher-resolution token grids lifted text benchmarks far more than general VQA (LLaVA-NeXT).
- InternVL and Idefics3 keep the detail at a quarter of the tokens with a 2×2 pixel-unshuffle.

**Speed bonus.** If SigLIP alone matches VQ+SigLIP, we drop the fp32 VQ tokenizer, our 13.5 img/s bottleneck. The
sequence shrinks from ~790 to ~300 tokens, so the LM pass costs ~55% less.

**Sketch** (`VisualAdapter`):
```python
grid = patches.transpose(1, 2).reshape(b, c, 32, 32)
grid = F.pixel_unshuffle(grid, 2).flatten(2).transpose(1, 2)    # b, 256, 4c
self.project = nn.Sequential(nn.LayerNorm(4 * c), nn.Linear(4 * c, width), nn.GELU(), nn.Linear(width, width))
self.count = 256 + 1
```

**Ablation.** Compare `SIGLIP_GRID=6`, the dense grid, and `NO_VQ=1` (cache = prompt ids without image codes). The
risk is a projector trained from scratch on 11k images; set `LR_ADAPTER=1e-3`.

## 2. Teacher soft labels on dev

**Teacher.** Zero-shot Gemini scores below Qwen (Flash 0.806, Argon 0.834) and would teach its own conventions. Its
only edge is text_language (Flash 0.873 against our 0.74). Better: finetune an open VLM from another family, for
example InternVL3.5-8B or Gemma, which is not the hosts' Qwen 3.5 recipe. Use our head code and train on train minus
the holdout, so it can be scored per dimension. The hosts' 9B took 73 min on an H100, so expect ~0.88–0.92 (guess).

**Why on this data.**
- Dev is 5,261 unlabelled images from 3,371 products, none of them in train: 37% more in-domain examples.
- Soft targets keep the perspective ambiguity that annotators had (25% disagreement, falling to 12%).
- Evidence: Hinton 2015; Noisy Student, CVPR 2020.

**Guardrails.**
- Once dev is in training, the public leaderboard is no longer a measure. Decide on the holdout only.
- Distil only the dimensions where the teacher beats the student on the holdout by ≥2 pt.

**Sketch.**
- The teacher writes `dev_teacher_probs.npz`.
- `training_examples` appends `(row, mirrored, soft)`. `targets()` needs a guard, because dev has no `_source`
  columns. Mirrored copies permute the perspective row by `SWAP`.
- Loss: `0.5 · T² · KL(soft ‖ softmax(l/T))`, with T = 2.
- Mask cells that are unscored under the teacher's own subject and background, and perspective where the teacher's
  max p < 0.4.

**Fallback.** Use #3's fold ensemble as the teacher: free, +0.5–1 (guess).

## 3. Three-fold product CV

**Why.** Calibration and TTA are fitted on 1 Dutch, 2 certification_seal and 9 back_angle_left cells. OOF over all
11.9k images gives 21, 60 and 233. The fold models also form an ensemble (+~1, guess), and the OOF probabilities feed
the label-error bonus list. There are three HF accounts, so the three folds run in parallel.

**Sketch.**
- `FOLD=k NFOLDS=3` in `frozen_split()`: GroupKFold on `product_id`. Save `oof_probs_k.npz`.
- `calibrate.py` reads the OOF probabilities.
- Inference: 3 LM passes over shared tokens, ≈11 min for 5,292 images on an H200. Report single-fold speed too.

## 4. Perspective

- **Factorised head.** `z10 = W·h + A·face(h) + B·dir(h)`, with face ∈ {front, back, side, top, bottom}, dir ∈
  {left, centre, right}, A and B fixed 0/1 maps, plus auxiliary CE on face and dir.
  - The back angles (233 and 211 train cells) share "back" with back_head_on (895) and their direction with the front
    angles (~1,000 each).
  - Qwen's remaining errors are left/right. Isolating dir lets flip TTA symmetrise just that factor.
  - This is "front/back, then angle" in one pass.
- **Mirror consistency.** Symmetric KL between `p(x)` and `SWAP(p(flip x))`. The code is in accuracy.md #4 but not
  yet in `train_lora.py`.
- **Rotation.** An in-plane rotation keeps the label only for top_down and bottom_up. Rotate those by 90/180/270°,
  which triples bottom_up (224 cells). Other classes get at most ±8°. Re-encoding takes ~40 min on a T4.
- **Clock-aware smoothing.** Smoothing toward the clock neighbours (accuracy.md #5) replaces the uniform 0.1.

## 5. Sibling pooling

**Evidence** (train, human cells, leave-one-out): the majority label of an image's siblings matches its own
text_language in 82% of cases (n = 1,250) and its background in 85% (n = 5,560). For perspective it is only 33%, so
skip it. Dev has 1.56 images per product.

**Sketch** (`postprocess.py`): `s_i += λ_d · mean_{j ∈ sib(i)} log p_j`, with λ ∈ {0, .25, .5, 1} chosen by cross-fit.
The holdout is product-split, so siblings stay together.

**Rules.** Inference only, and galleries arrive together in production, but ask the hosts first.

## 6. OCR-guided crop

For images with ≥3 EasyOCR boxes, crop the union box with 10% padding, run SigLIP on it and append 65 pooled tokens.
About 25% of images qualify. Do this only after #1 shows that dense tokens help.

## 7. Second epoch

Set `EPOCHS=2`; per-epoch holdout evaluation already exists, and the hosts used 2 epochs. Stack it with #3 only if
the budget allows (≈4 runs).

## Not worth it

- **LoRA rank 64.** Rank does not bind on small supervised sets ("LoRA Without Regret", 2025).
- **Focal, LDAM or class-balanced loss.** Post-hoc logit adjustment matches or beats them (Menon et al., ICLR 2021).
  Adding them would correct the prior twice.
- **A cross-attention resampler.** The query tokens already read out per dimension (guess: loses to #1).
- **A two-stage perspective pipeline.** It needs a second pass; #4 does the same in one.

## Schedule (~$27 of $35)

1. **Tonight:** the #1 ablation (2 runs) with #4 and #7 riding along; the teacher on a second account.
2. **Sat by 06:00:** 3 folds of the winner, with dev soft labels.
3. **Then:** OOF calibration, sibling pooling, flip TTA and the final inference.
