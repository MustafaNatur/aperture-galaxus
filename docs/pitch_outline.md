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
| Performance | 30% | 2A: 0.837 holdout (between the Flash 0.806 and Qwen 0.917 lines, which are dev numbers); final [TBD: final holdout of the selected run], Kaggle [TBD: Kaggle public score] | 6 |
| Innovation | 20% | Soft image tokens in place of Apertus's VQ span; heads from Apertus's own `lm_head`; exactly mirror-equivariant direction head; orientation encoder | 3, 5 |
| Speed and resources | 20% | One forward pass, no generation, no fp32 VQ encoder; 16 img/s on one H200; L40S [TBD: L40S end-to-end img/s, dry run] | 7 |
| Insights | 15% | Prompting at chance; VQ codes are the bottleneck; perspective is chirality, not noise; calibration gives 0; tuning SigLIP costs text | 2, 4, 8 |
| Code quality | 15% | Frozen hashed split, cross-fitted post-processing, per-epoch checkpoints, one base model with named adapters | 9 |
| Bonus | — | Perspective (bar 0.866): 0.731 → [TBD: perspective of the selected run]; label-error list [TBD: n] | 5, 9 |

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

- **Flip TTA:** score the image and its mirror, swap back, average. **+9.2 perspective points** (CI +2.5..+15.7).
- **Tuned encoder (run 3P):** epoch-1 perspective 0.66–0.70 vs 0.59–0.61. But text_language dropped (0.72 vs 0.83),
  which is a measured trade-off.
- **Orientation encoder + direction head (runs 4A/4B):** Orient Anything (DINOv2-L fine-tuned for object orientation,
  CC-BY-4.0) as a second image stream. Each image and its mirror sit in one batch. A score g(x) − g(mirror x) is added
  to the left/right logits, so the output is **exactly mirror-equivariant by construction** (unit-tested).
- Result: [TBD: final holdout of run 4A] / [TBD: perspective of run 4A].
- Visual: the formula with a mirror icon. Left and right swap, and nothing else moves.

### 6. Results (4:10–5:00)

- Your `metric.py`, frozen product-level holdout (600 images / 378 products, hash `96b1a7d62230bd00`).
- The ladder: 0.220 floor → 0.227 zero-shot → 0.782 own VQ codes → 0.837 soft tokens + TTA →
  [TBD: final holdout of the selected run].
- Per dimension for 2A: subject 0.849, background 0.898, perspective 0.731, individuals 0.978,
  text_classification 0.710, text_language 0.854.
- Kaggle public: [TBD: Kaggle public score]. Fold ensemble: [TBD: OOF / ensemble score].
- Say it plainly: our holdout numbers are not the dev numbers. Overall sd is about 1.6 points.
- Visual: the ladder as bars; the per-dimension row with perspective highlighted.

### 7. Speed and cost (5:00–5:40)

- One forward pass per image, no generation. Dropping VQ removed the slowest stage: the strict-fp32 encoder ran at
  13.5 img/s on an L40S on its own.
- Measured: **16 img/s end to end on one H200**, including SigLIP preprocessing and both TTA views. The final set
  takes about 5.5 minutes.
- Production on an L40S (your no-H200 requirement): [TBD: L40S end-to-end img/s, dry run], so
  [TBD: $ per 100k on L40S] per 100k images, against about $2.0 for your Qwen at 25 img/s.
- Visual: one big number, plus the cost formula 27.8 × $/h ÷ img/s.

### 8. What did not work, so you can skip it (5:40–6:15)

- **transformers 5.24** silently loads a random Apertus vision tokenizer (key-name mismatch). Use the swiss-ai fork
  and print the loading info.
- **T4s:** fp16 gives NaN from layer 3, and bf16 takes 3–5.6 s per image.
- **VQ precision:** half precision flips ~7% of the codes, and TF32 ~0.9%. It has to be strict fp32.
- **Calibration** (bias, τ, constraints, product pooling, all cross-fitted): exactly zero gain over raw argmax.
- Visual: four rows, each with a red cross and a one-line fix.

### 9. Ready to adopt (6:15–6:40)

- Open weights, one GPU, no network at runtime: on-premise, air-gapped or Swiss cloud.
- Helpers only feed Apertus: SigLIP2 and Orient Anything give image tokens, and EasyOCR gives one line of text (it
  finds text on 95.8% of images that have text). Apertus makes every decision.
- One base model with several named LoRA adapters: a fold ensemble without reloading. Checkpoints are uploaded every
  epoch.
- `predict.py` in, csv out; `submit.py` validates the file like Kaggle does. Weights: [TBD: HF repo, revision].
- Label-error list sent to your team: [TBD: n] suspected errors.

### 10. Close (6:40–7:00)

- "Apertus didn't need a bigger brain. It needed better eyes and a sense of left and right."
- Three numbers: [TBD: final holdout of the selected run], [TBD: L40S img/s], [TBD: $ per 100k].
- Next: [TBD: next step, e.g. distilling orientation into the SigLIP stream, if 4A wins].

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

- **Does Apertus do the classification?** Yes. The helpers produce input tokens and an OCR line. Every class score
  is a head on Apertus's hidden states, initialised from its own output layer. The hosts confirmed that the
  multi-step pipeline is fine.
- **Why not Apertus's own image tokens?** We measured them: 0.782 at epoch 1, and they need a strict-fp32 encoder.
  Soft tokens: 0.837, and faster.
- **Isn't left/right just label noise?** Mirror pairs in train are labelled consistently (8/8), and near-duplicates
  agree 94% on perspective. The model was nearly flip-invariant (51% same answer on the mirror).
- **Does flip TTA throw away real priors?** Yes, for one-sided product groups (kettles, footwear). The holdout barely
  contains them, so we can't measure it, and we say so.
- **Why not generate JSON like Qwen?** One pass scores all 41 classes. There is no decoding and no parsing failure.
- **Does it run on an L40S?** [TBD: L40S end-to-end img/s, dry run, and peak memory].
- **Can we rerun it?** Commit [TBD: final commit], weights [TBD: repo, revision], split hash `96b1a7d62230bd00`.
