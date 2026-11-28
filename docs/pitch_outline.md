# Pitch outline — aperture, Hack Apertus x Galaxus

One deck, at most 10 slides, two cuts:

- **Partner pitch:** 7 min + 2 min questions, Sat 28 Nov, 15:00. Audience: the Galaxus hosts.
- **Finals:** 5 min, Sat 18:30, if we are in the top 2. Mixed jury: fewer numbers, same story.

Rule: never say a number on stage that is not in technical_report.md. Every [TBD: ...] gets filled from the report
before 14:30, or the line is cut.

## The one line (judges must get it in seconds)

> **"Apertus learns to see: we replace its coarse image codes with a strong open image encoder, and teach it left
> from right."**

Everything in the deck supports one of its two halves:

1. **Learns to see:** Apertus's own 16 px VQ codes are the bottleneck. 257 SigLIP2 soft tokens replace them,
   giving 0.782 → 0.837, and the slow fp32 encoder disappears.
2. **Left from right:** 44% of perspective errors are mirror swaps. Flip TTA (+9.2 perspective points), then an
   orientation encoder and a direction head that is mirror-equivariant by construction.

## What the jury scores, and where we earn it

| Criterion | Weight | Our claim | Slides |
|---|---|---|---|
| Performance | 30% | Dev 0.907 submitted (0.912 with 4 models); between Flash 0.806 and Qwen 0.917; best other team 0.864 | 6 |
| Innovation | 20% | Soft image tokens in place of Apertus's VQ span; heads from Apertus's own `lm_head`; exactly mirror-equivariant direction head; orientation encoder | 3, 5 |
| Speed and resources | 20% | One forward pass, no generation, no fp32 VQ encoder, no OCR; 9.6 img/s submitted / 12.1 fast on one L40S; ≈ $5.2 per 100k | 7 |
| Insights | 15% | Prompting at chance; VQ codes are the bottleneck; perspective is chirality, not noise; calibration gives 0; tuning SigLIP costs text | 2, 4, 8 |
| Code quality | 15% | Frozen hashed split, cross-fitted post-processing, per-epoch checkpoints, one base model with named adapters | 9 |
| Bonus | — | Perspective (bar 0.866): holdout 0.731 → 0.851–0.86; OOF 0.806 → 0.828; label-error list: 162 confirmed | 5, 9 |

## Speakers

- **A** = [TBD: name]: slides 1–2 and 10 (hook, problem, close).
- **B** = [TBD: name]: slides 3–5 (the two fixes).
- **C** = [TBD: name]: slides 6–9 (results, speed, insights, adoption).

## Slides — 7-minute partner version

### 1. The one line (0:00–0:30)

- "Apertus learns to see: we replace its coarse image codes with a strong open image encoder, and teach it left
  from right."
- Apertus v1.5 8B does the classification. Open weights, one GPU, no API at runtime.
- Visual: one product image and its mirror. Before: the same perspective label on both. After: left and right
  swap correctly.

### 2. Prompting Apertus fails (0:30–1:10)

- Zero-shot, full guideline in the prompt: Apertus 8B **0.227**, Apertus 70B **0.301**. Random floor **0.220**.
- 8B answers with the majority classes for nearly every image, and macro-F1 punishes that.
- So we train Apertus as a one-pass classifier. Six heads start from its own `lm_head` rows for the class names, and
  all 41 classes are scored in one forward pass: no generation, no JSON.
- Visual: three short bars against the 0.806 / 0.917 dev lines.

### 3. Fix 1: Apertus learns to see (1:10–2:20)

- Apertus 1.5 sees an image as discrete codes, one per 16 px patch. Trained on them: **0.782** after epoch 1.
- A frozen SigLIP2 linear probe, with only two pooled vectors: **0.767**. That told us the codes are the bottleneck.
- So we drop the codes. 257 SigLIP2 soft tokens (32×32 patches, 2×2 unshuffle, a projector scaled to Apertus's
  embedding RMS) take their place in the same sequence.
- Result: **0.837** (run 2A), and the fp32 VQ encoder never runs.
- Visual: the image span of the token sequence, with VQ codes swapped out for soft tokens.

### 4. Diagnosis 2: Apertus cannot tell left from right (2:20–3:10)

- Perspective is our weakest dimension: 0.731 against the 0.866 bonus bar.
- **44%** of perspective errors are pure left/right mirror swaps.
- On an image and its mirror, the model gives the **same** answer 51% of the time. It is nearly blind to which way
  the product faces.
- It is not label noise: mirror pairs in train are labelled consistently (8 of 8).
- It is known: caption-trained encoders are weak at orientation (Orient Anything ablation: DINOv2 69.9% vs CLIP
  49.3%; MMVP; Cambrian-1).
- Visual: the confusion block front_angle_left ↔ front_angle_right.

### 5. Fix 2: teach it left from right (3:10–4:10)

- **Mirror-equivariant direction head:** each training image sits in a batch with its mirror; a score
  g(x) − g(mirror x) is added to the left/right logits. Mirroring the input swaps left and right in the output
  **exactly, by construction** (unit-tested), so left vs right can only come from features that see direction.
- **Pad, don't stretch:** the encoder used to squash every image into a square, distorting shape and angle. Padding to
  a white square: **+2.9 holdout points, every dimension up** (perspective 0.815 → 0.851).
- **Adaptive flip TTA:** the mirrored second view runs only where the model is unsure (perspective confidence < 0.7,
  27% of images). It keeps full-TTA accuracy at 1.6× its speed.
- Out-of-fold over all 11,876 labelled images: perspective 0.806 single view → **0.828** with the head.
- Visual: the formula with a mirror icon; image vs mirror, left and right swap, nothing else moves.

### 6. Results (4:10–5:00)

- Your `metric.py`, public dev leaderboard: **0.9074** submitted (adaptive TTA); best other team 0.864 at the time.
- The ladder (holdout): 0.220 floor → 0.227 zero-shot → 0.782 own VQ codes → 0.837 soft tokens → 0.866 left/right
  → 0.878 padding; dev 0.907 with all data, dev self-training, rare-class repeats and synthetic overlays.
- **Synthetic overlays** for the rarest class: generated seals, promo stickers and pictograms pasted on text-free
  images: certification_seal F1 0.529 → 0.643 (out-of-fold, 12k images).
- Say it plainly: 0.907 vs Qwen's 0.917 on dev; dev is slightly flattered by self-training on dev images (teacher
  labels, never the real ones); our out-of-fold estimate for unseen images is ≈ 0.89–0.90.
- Visual: the ladder as bars; Qwen and Flash as lines.

### 7. One pipeline, three operating points (5:00–5:40)

| Operating point | Dev | L40S img/s | $ per 100k |
|---|---|---|---|
| Fast: 1 model, 1 view | 0.904 | 12.1 | ≈ 4.1 |
| **Recommended: adaptive TTA (submitted)** | **0.907** | **9.6** | **≈ 5.2** |
| Accurate: 4-model ensemble | 0.912 | ≈ 1.5 | ≈ 30+ |
| Your Qwen 3.5 9B | 0.917 | ≈ 25 | ≈ 2.0 |

- All measured end to end on one L40S over all 5,261 dev images; the final set takes ≈ 9 minutes.
- Speed engineering: 2.9 → 12.1 img/s (dropped OCR, single view, FP8 with 99.6% agreement, decode once).
- Galaxus picks the operating point; the code is the same.
- Visual: the trade-off curve, our three points and Qwen.

### 8. What did not work, so you can skip it (5:40–6:15)

- **OCR:** 2.4× slower and *worse* text_language (multilingual packs pull it to the wrong language). Dropped.
- **More encoder:** tuning SigLIP or orientation blocks, DINOv2-448, SigLIP2-giant, image tiles: no gain or worse.
- **Calibration** (bias, τ, constraints, product pooling; cross-fitted on 12k images): zero gain.
- **Pitfalls:** transformers 5.24 silently loads a random Apertus vision tokenizer; VQ codes need strict fp32.
- Visual: rows with a red cross and a one-line reason.

### 9. Ready to adopt (6:15–6:40)

- Open weights, one GPU, no network at runtime: on-premise, air-gapped or Swiss cloud. Apertus makes every decision;
  SigLIP2 only supplies image tokens. No OCR, no second encoder in the submitted pipeline.
- `predict.py` in, csv out; `submit.py` validates the file like Kaggle does. Weights on Hugging Face:
  `mi11ion/aperture-galaxus-apertus` (revision in the report).
- **162 confirmed label errors** sent to your team, with the systematic patterns behind them (printed text counted as
  an overlay, food in its own pack labelled packaging, product names labelled English).

### 10. Close (6:40–7:00)

- "Apertus didn't need a bigger brain. It needed better eyes and a sense of left and right."
- Three numbers: **0.907** dev · **9.6 img/s** on one L40S · **162** label errors for your data team.
- Next: distil the 4-model ensemble into the single fast model; per-product-group perspective priors.

### Backup (not presented)

- Full ablation table (report 7.3). Error-analysis confusion matrix. Bootstrap CIs. Model and licence list (report
  7.5). Cost math.

## 5-minute finals cut

| Slide | Time | Change |
|---|---|---|
| 1 One line | 0:00–0:25 | Same |
| 2 Prompting fails | 0:25–0:50 | Two bars only |
| 3 Learns to see | 0:50–1:45 | 0.782 → 0.837, one visual |
| 4 + 5 Left from right | 1:45–3:00 | Merged: "44% mirror swaps" → TTA +9.2 → equivariant head |
| 6 Results | 3:00–3:40 | Headline score and perspective only |
| 7 Speed | 3:40–4:15 | One big number |
| 8, 9 | — | Cut; one sentence on open weights and one GPU goes into 10 |
| 10 Close | 4:15–5:00 | Same |

## Likely questions, short answers

- **Does Apertus do the classification?** Yes. SigLIP2 only produces input tokens; every class score is a head on
  Apertus's hidden states, initialised from its own output layer. The hosts confirmed open helpers are fine.
- **Why not Apertus's own image tokens?** Measured: 0.782 at epoch 1 and a strict-fp32 encoder; soft tokens beat them
  and are faster.
- **Isn't left/right just label noise?** Mirror pairs in train are labelled consistently (8/8); the model was nearly
  flip-invariant before the fix (same answer on the mirror 51% of the time).
- **Why below Qwen?** 0.907 vs 0.917 on dev. Our 4-model ensemble reaches 0.912; the remaining gap is mostly rare
  classes (certification_seal, text classification `other`, rare languages), where a few dozen cells decide.
- **Is dev self-training leakage?** No dev label is ever used; the soft targets come from our own models. It flatters
  dev slightly, so we quote the out-of-fold estimate (≈ 0.89–0.90) for unseen images.
- **Does it run on an L40S?** Yes: 9.6 img/s submitted, 12.1 img/s fast mode, peak memory in the report.
- **Can we rerun it?** Commit and weights revision in report section 7; one command, `src/predict.py`.
