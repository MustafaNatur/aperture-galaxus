# Technical report — aperture: we gave Apertus eyes

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus: product image classification
- **Event:** On-site Zurich
- **Team:** aperture — Roman Zhuzhgov, Krishna Patidar, Mustafa Natur
- **Demo:** https://youtu.be/ALDDU6oqiMo

> Scores are mean macro-F1 from the organisers' `metric.py`, under three labelled protocols: **dev** = Kaggle public
> leaderboard (5,261 images); **OOF** = 3-fold out-of-fold by product over all 11,876 labelled train images;
> **holdout** = frozen product-level holdout (600 images, 378 products, hash `96b1a7d62230bd00`, sd ≈ 1.6 points).
> Speeds are images per second on one L40S over all 5,261 dev images, from image decode to classes, excluding the
> one-time model load (≈ 40 s).

## 1. Summary

aperture turns Apertus v1.5 8B into a classifier that scores all 41 classes in one forward pass and runs air-gapped
on a single L40S: **0.907 macro-F1 on dev, #1 on the public leaderboard (next team 0.875), 9.5 images per second, ≈ $5.2
per 100,000 images.** SigLIP2 tokens replace Apertus's coarse image codes, a mirror-equivariant head builds left and
right into the model, and a mirrored second pass runs only where Apertus is unsure. Apertus makes every decision, on
open weights only.

- **From 0.227 to 0.907.** Prompted zero-shot, Apertus 8B scores 0.227 and 70B 0.301, level with a classifier on
  random features (0.220). Fine-tuned with this method, the 8B reaches 0.907 on dev and 0.942 weighted F1 out-of-fold, the score that
  follows the shop's class mix.
- **One forward pass, 41 classes, 0 generated tokens.** Six query strings; each class head starts from Apertus's own
  `lm_head` rows for the class name.
- **New eyes.** 257 SigLIP2 image tokens take the place of Apertus's VQ image span: subject errors −26% and
  text-language errors −35% at the same epoch, half the input length, and no fp32 VQ encoder. Padding to a square
  instead of stretching: +3.2 holdout points.
- **Left from right.** 44% of perspective errors were left/right swaps, the residual error Galaxus reported for its
  own model. On the same model, already trained on mirrored copies with swapped labels, the mirror-equivariant head
  cuts perspective errors by 46% (F1 0.591 → 0.781, holdout, epoch 1) and lifts out-of-fold perspective from
  0.806 to 0.828.
- **Synthetic overlays** (generated seals, promo stickers and pictograms) cut overlay errors by 11% and seal errors by
  24% (certification_seal F1 0.529 → 0.643).
- **Adaptive second look.** The mirrored pass runs on 27% of images and matches mirroring every image (0.9074 vs
  0.9072 dev) at 1.6× the speed: $5.2 instead of $8.4 per 100k.
- **Reproducible.** A rerun from the published weights reproduces all 31,566 submitted dev predictions.
- **157 train label errors** sent to the hosts, each checked against the image and the guideline (Section 7.8).

| Operating point | Passes per image | Dev | img/s (L40S) | $ per 100k |
|---|---|---|---|---|
| Fast: one look | 1 | 0.9042 | 12.1 | 4.1 |
| **Adaptive second look (submitted)** | **1.27** | **0.9074** | **9.5** | **5.2** |
| Two looks for every image | 2 | 0.9072 | 6.0 | 8.4 |
| 3-model ensemble, two looks each | 6 | 0.9102 | 2.7 (H200) | – |
| 4-model ensemble (averaged probabilities) | 7 | 0.9115 | – | – |

On dev, Apertus 8B is 10 points above Galaxus's zero-shot Gemini Flash (0.806), 7 above Gemini Argon (0.834) and
within 1 point of its Qwen 3.5 9B finetune (0.917; 0.6 with the 4-model ensemble), with Swiss Apertus classifying on
open weights only. Galaxus's 100,000 images a day take 2.9 L40S-hours (≈ $5.2): one L40S classifies 820,000
images a day, 8× the requirement, and over a million in the fast setting.

## 2. Architecture

Runtime data flow of the submitted configuration (`src/predict.py`):

```
image ─► RGB on white ─► pad to square ─► SigLIP2 so400m/16, 512 px ─► 32×32 patches
      ─► 2×2 pixel-unshuffle ─► 256 + 1 pooled tokens ─► MLP projector (LayerNorm)
prompt + image tokens (in Apertus's VQ span) + product context + 6 query strings
      ─► Apertus v1.5 8B (LoRA merged, FP8) ─► one forward pass ─► six query heads
      ─► perspective confidence ≥ 0.7: keep the answer
      ─► else: mirrored second pass through the equivariant head ─► argmax ─► CSV
```

No OCR and no second image encoder at runtime.

### Target architecture (mandatory)

The method is deployable **a) on-premises**, **b) air-gapped** and **c) in a sovereign Swiss cloud**:

- **Open weights only.** Apertus v1.5 8B with our merged LoRA and heads, plus SigLIP2 as the image encoder. No closed
  model and no API at runtime.
- **Apertus classifies.** SigLIP2 only produces input tokens. Every class score is a head on Apertus's final hidden
  states.
- **One GPU, no network.** With the weights downloaded once (Section 6) and `HF_HUB_OFFLINE=1`, everything loads from
  disk; 27.6 GB peak memory on a 48 GB L40S.

| Phase | Dependency | Needed at runtime? |
|---|---|---|
| Build | Hugging Face Hub (weights), GitHub (swiss-ai transformers fork), PyPI | No: mirror once |
| Development | Kaggle (data, notebooks), Hugging Face Jobs (GPUs), Hack Apertus API (zero-shot), coding assistants | No |
| Runtime | Python, PyTorch, swiss-ai transformers fork, PEFT, torchao; local weights | Local files only |

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-8B`, revision `1519de0ae7f3d114879291810a58259966f64c99`.
- **How it is used:** LoRA fine-tuning plus classification heads; one-pass inference; zero-shot baselines (8B and 70B
  via the Hack Apertus API).
- **Where it runs:** local weights on one GPU.

**One-pass classifier.** A one-line system prompt, the product context (title, brand, product type, category,
subcategory) and six query strings at the end (`"\nsubject:"`, ..., `"\ntext language:"`). We call the backbone
without `lm_head`, so the 131k-vocabulary projection is never computed and no token is generated. Each class head is
initialised with the mean `lm_head` row of its name's tokens: at step zero a query head is Apertus's own next-token
preference among the class names.

**Image tokens.** SigLIP2 so400m/16 at 512 px gives 32×32 patches; a 2×2 pixel-unshuffle gives 256 tokens, and the
pooled vector is the 257th. An MLP projector with LayerNorm and a gain initialised at the RMS of Apertus's input
embeddings writes them into the positions of Apertus's own VQ image span (`NO_VQ=1`).

**Mirror-equivariant direction head.** Each training image with a human perspective label is paired with its mirror
`x̄` in the same batch. A zero-initialised direction score `g` shifts the perspective logits:

`z_eq(x) = ½[z(x) + P·z(x̄)] + (g(x) − g(x̄))·s`

`P` swaps left and right classes, and `s` is +1 on left classes, −1 on right classes, 0 elsewhere. The term
`g(x) − g(x̄)` flips sign under mirroring, so mirroring the input swaps left and right in the output exactly, and the
left/right decision comes only from features that change under mirroring.

**Adaptive second look.** When single-view perspective confidence is below 0.7 (threshold set out-of-fold; 37% of
OOF images, 27% of dev images), a second forward pass on the mirrored image runs through the equivariant head. Every
other image keeps its first answer.

**Recipe of the submitted model** (`src/train_lora.py`, recorded in `final-best-a/run_config.json`):

| Setting | Value |
|---|---|
| LoRA | r 32 on q/k/v/o/up/down of the language model |
| Data | All 11,876 labelled train images (human labels only) + 5,261 dev images with soft targets from our own earlier models (weight 0.5; cells with teacher confidence < 0.5 masked) |
| Teacher | Averaged dev predictions of runs 4A, 4B, 7 (= 4B with r32, 2.5 epochs), 9, R and the 4B folds (`src/teacher.py`) |
| Rare classes | Repeated to a target of 400 examples per class, at most 4× |
| Synthetic overlays | Generated seals, promo stickers and pictograms (50/25/25) pasted on text-free images, labelled with the overlay class, text_language masked; 15% of eligible images (`src/synth.py`) |
| Loss | Cross entropy per dimension on labelled cells; perspective label smoothing 0.1 |
| Optimiser | AdamW, cosine; LR 2e-4 LoRA, 1e-3 heads, 1e-3 projector; batch 8; 2.2 epochs; `TRAIN_SEED=0`; one H200 |
| Inference | LoRA merged; FP8 (torchao) on Apertus linear layers, 99.58% identical answers to bf16; heads and SigLIP2 in bf16 |

## 4. Data

- **Source:** the Kaggle competition data only, under the Kaggle competition rules.
- **Labels used:** human labels from `train.csv`. Prelabels with source `model` are never targets.
- **Holdout:** frozen and product-level (fold 0 of the 3-fold CV); every score line prints its split hash.
- **Dev images:** never hand-labelled, dev labels never used. Self-training uses our own models' soft predictions.
- **Final images:** inference only.
- **Kept out of the repository:** no images, csv files, labels, predictions or token shards. We delete the data after
  the event, as the rules require. Some images show people; we process them only for this task and publish none.

## 5. Limitations and next steps

- **Prior kept where it helps.** The equivariant head ignores which way a product is usually shot; the confidence gate
  keeps that prior for the 73% of dev images the first pass is sure of.
- **Next steps:** distilling the 4-model ensemble (0.9115 dev) into the fast single model; product-context dropout
  in training, for listings with sparse metadata; Apertus 70B fine-tuning.

## 6. Reproducibility

- **Hardware:** H200 for training; L40S for the speed figures (the 3-model ensemble on an H200). FP8 needs an Ada or
  Hopper GPU; without `FP8=1` the model runs in bf16.
- **Software:** PEP 723 headers in `jobs/{lora,final,feats}/header.py`, resolved by uv, including
  `transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4`.
  For the exact package set we ran, add `--exclude-newer 2026-11-28T08:00:00Z`.
- **Seeds and split:** split seed 3407, hash `96b1a7d62230bd00` (asserted by the encode and feature jobs, printed with
  every score); final model `TRAIN_SEED=0`.
- **Weights:** Section 7.7 (Apertus is gated: accept the terms and set `HF_TOKEN`). `holdout_score.json` in our
  folder fixes the heads (`query_eq`) and `adaptive_tta: 0.7`, both set from the out-of-fold results.
- **Commit:** `3fc42b2` (later commits change documentation only).
- **Verified:** a rerun from the published weights reproduced all 31,566 submitted dev predictions.

**Inference, from scratch** (Python env with the packages of `jobs/final/header.py`):

```bash
hf download swiss-ai/Apertus-v1.5-8B --revision 1519de0ae7f3d114879291810a58259966f64c99 --local-dir apertus8b
hf download mi11ion/aperture-galaxus-apertus --revision 885e23cb5fdc9d2a860d566d2c22d60071e194fb \
    --include "final-best-a/*" --local-dir weights
hf download google/siglip2-so400m-patch16-512 --revision main   # main = ceea1cba8130d8271436da4828633198c176a775
export GALAXUS_DATA=/path/to/kaggle-data HF_HUB_OFFLINE=1 FP8=1
7zz x $GALAXUS_DATA/final_encrypted.bin -o$GALAXUS_DATA/final      # passphrase from the hosts
python src/predict.py --model-dir apertus8b --csv $GALAXUS_DATA/dev.csv --run weights/final-best-a --out out
python src/predict.py --model-dir apertus8b --csv $GALAXUS_DATA/final/final.csv --run weights/final-best-a --out out
python src/submit.py --dev out/dev.jsonl --final out/final.jsonl --out submission.csv
```

On HF Jobs: `jobs/final/job.py` with `RUNS=mi11ion/aperture-galaxus-apertus/final-best-a FP8=1 PARTS=dev,final` and
the secrets `HF_TOKEN`, `KAGGLE_API_TOKEN`, `PASSPHRASE`.

**Training:** `jobs/lora/job.py` (built from `src/` by `jobs/build.py`) with `SIGLIP=1 SIGLIP_DENSE=1 SIGLIP_PAD=1
NO_VQ=1 PAIR_MIRROR=1 LORA_R=32 EPOCHS=2.2 BATCH=8 ACCUM=1 LR_ADAPTER=1e-3 RARE_TARGET=400 MAX_REPEATS=4
SYNTH_RATE=0.15 ALL_DATA=1 TRAIN_SEED=0 PSEUDO_HF=<repo:teacher.npz@TOKEN_ENV>` plus the cached prompt-token shards
(`TOKENS_KERNEL` or `TOKENS_HF`, built by `jobs/encode/job.py`). `src/teacher.py` rebuilds the teacher
file from the runs in Section 3; it holds dev predictions, so under the data rules it stays in a private repository.

## 7. Galaxus challenge: results and resources

### 7.1 Kaggle

- **Team:** aperture, #1 on the public leaderboard (best 0.9115; next team 0.8748; 28 Nov, 09:00).
- **Selected submission:** adaptive second look, public (dev) **0.9074**; private (final): [TBD: Kaggle final (private) score].

### 7.2 Evaluation protocol

- **Metric:** the organisers' `metric.py`, unchanged.
- **Splits:** product-level holdout for early ablations; 3-fold OOF by product (models on 2/3 of the data plus dev
  self-training) for later decisions; ensembles and weights cross-fitted.
- **Teacher check:** the teacher for the 4B folds (runs 4A and 4B) never saw fold-0 labels; fold 0 scores 0.882, in
  line with 0.885 and 0.884 on the other folds: no measurable leak into OOF.
- **Guardrails:** post-processing chosen cross-fitted; no per-dimension variant picking; final images inference only.

### 7.3 Results

**Per dimension**, submitted model family, out-of-fold on unseen products (3-fold by product, both views on every
image):

| | Subject | Background | Perspective | Individuals | Text class. | Text lang. | Mean |
|---|---|---|---|---|---|---|---|
| Macro-F1 | 0.873 | 0.942 | 0.828 | 0.986 | 0.851 | 0.853 | 0.889 |
| Weighted F1 | 0.927 | 0.972 | 0.854 | 0.996 | 0.965 | 0.940 | 0.942 |

Weighted F1 follows class frequency as in the shop. Fold models train on 2/3 of the labels, without padding or
synthetic overlays; the submitted model trains on all labels, with both.

**Holdout ablations** (sd ≈ 1.6):

| Run | Built on | Change | Holdout | Kept? |
|---|---|---|---|---|
| Zero-shot | – | Apertus 8B (200 images) / 70B, full guideline in the prompt | 0.227 / 0.301 | – |
| 1 | – | Apertus's own VQ codes, epoch 1 | 0.782 | No |
| 2A | – | SigLIP2 tokens in place of VQ; 2 epochs; mirrored average | 0.837 (perspective 0.731) | Yes |
| 3P | 2A | + 8 tuned SigLIP blocks + OCR | 0.845 (perspective 0.690) | No |
| 4A | 2A | + OCR, tuned Orient Anything stream, equivariant head | 0.855 | Head |
| 4B | 3P | + Orient Anything stream + equivariant head | 0.866 (perspective 0.856) | Head |
| R | 2A | + OCR, LoRA r32, 3 epochs | 0.866 | r32 |
| 5 | 4A | frozen DINOv2-448 stream instead of Orient Anything | 0.851 | No |
| 9 | 2A | + equivariant head, OCR, r32, 3 epochs | 0.849 (0.846 averaged readout) | Head + recipe |
| 9n | 9 | − OCR | 0.856 | Yes |
| E2 | 9 | + pad instead of stretch | 0.878 (+3.2 same readout; perspective 0.815 → 0.851) | Yes |
| E3 | 9 | + rare-class repeats | 0.870 | Yes |
| E1 | 9 | + 2×2 full-resolution tiles (1.7 of 3 epochs) | 0.837 | No |
| PS1 / PS2 | 4B | 16 tuned Orient Anything blocks / tuned DINOv2-448 | 0.70 at epoch 1 / 0.854 | No |
| 6 | 5 | 64 instead of 257 image tokens, epoch 1 | 0.745 vs 0.796 | No |

**Out-of-fold** (3-fold by product, all 11,876 labelled images):

| Setup | OOF |
|---|---|
| 4B setup | 0.8846 |
| 4B + synthetic overlays | 0.8886 |
| SigLIP only, no OCR, one view (perspective 0.806) | 0.8844 |
| **Same, mirrored view through the equivariant head (perspective 0.828)**, the submitted family | **0.8887** |
| Two diverse setups: equal weights / fitted weights (cross-fitted) | 0.900 / 0.898 |
| Same compute: two models, one look each / one model, two looks | 0.896 / 0.889 |

### 7.4 What mattered (measured insights)

Error reductions below count errors as 1 − macro-F1.

1. **Training unlocks Apertus.** Zero-shot 0.227 (8B) / 0.301 (70B), level with random features (0.220); fine-tuned
   8B, 0.907.
2. **The image codes were the bottleneck, not Apertus.** A frozen SigLIP2 linear probe on all six dimensions (0.793)
   beat fine-tuned Apertus on its own codes (0.782). Swapping the codes for SigLIP2 tokens, same training at epoch 1:
   subject 0.81 → 0.86 (−26% errors), text_language 0.74 → 0.83 (−35%); half the input length, no fp32 VQ encoder.
3. **Perspective is a left/right problem, and the architecture targets it directly.**
   - *Diagnosis:* 44% of perspective errors were left/right swaps, the residual error Galaxus reported for its model; on front-angle images, left vs right was correct
     62% of the time (AUC 0.67); on lateral images, an image and its mirror got the same answer 51% of the time.
   - *Labels are consistent:* 8 of 8 mirror pairs in train are labelled as mirrors, and near-duplicates agree on
     perspective 94% of the time.
   - *Fix (holdout perspective, run 9, same model, trained on mirrored copies):* single view 0.591, mirror averaging 0.699, equivariant head 0.781 at epoch
     1 (−46% errors); after 3 epochs, 0.746 single view, 0.815 mirror averaging, 0.838 equivariant head. Out-of-fold, 0.806 → 0.828. A direction-aware Orient
     Anything stream reaches 0.856 (run 4B).
4. **Pad, don't stretch.** Padding: +3.2 holdout points on the same readout (0.846 → 0.878), five dimensions up and
   none down, perspective 0.815 → 0.851.
5. **The lean model wins.** SigLIP only, with no OCR and no second encoder (0.8887 OOF), matches the heavier 4B setup
   with overlays (0.8886). Dropping OCR gives 2.3× the throughput (5.2 → 12.1 img/s) at no cost in accuracy (holdout
   0.856 without, 0.849 with).
6. **Synthetic overlays fix the costliest class.** Overlay errors −11% (0.826 → 0.846), led by seals: errors −24%
   (0.529 → 0.643).
7. **For more accuracy, add a model, not a look** (0.896 vs 0.889 OOF at equal compute; equal weights match fitted
   ones, 0.900 vs 0.898).
8. **Measured and ruled out (Galaxus can skip these):** calibration (bias, τ, constraints, product pooling;
   cross-fitted on 11,876 OOF images); near-duplicate retrieval (already 97–98% correct); tiles; tuning SigLIP,
   Orient Anything or DINOv2 blocks; fewer image tokens; larger encoders (SigLIP2 so400m beat giant, PE and DINOv2-L
   in a six-dimension linear probe, 0.793 vs ≤ 0.776).
9. **Two traps for anyone running Apertus:** transformers 5.24 silently loads a random Apertus vision
   tokenizer (key-name mismatch; use the swiss-ai fork and print the loading info). The VQ tokenizer needs strict
   fp32 (half precision flips ~7% of codes).

### 7.5 Models

| Model | Version | Role | Phase |
|---|---|---|---|
| Apertus v1.5 8B (`swiss-ai/Apertus-v1.5-8B`) | `1519de0`; our adapter `final-best-a` at `885e23c` | The classifier | Runtime, development |
| SigLIP2 so400m (`google/siglip2-so400m-patch16-512`) | `ceea1cb` | Image encoder | Runtime, development |
| Orient Anything (`Viglong/Orient-Anything`) on `facebook/dinov2-large`; DINOv2-L; PE core/spatial; SigLIP2 giant | as on the Hub, 27 Nov 2026 | Ablations and probes | Development only |
| EasyOCR (en/de/fr/it/nl) | as on PyPI, 27 Nov 2026 | OCR ablations | Development only |
| Our own Apertus runs (teacher ensemble) | Section 3 | Soft labels for dev self-training | Development only |
| Apertus v1.5 8B and 70B via the Hack Apertus API | as served on 27 Nov 2026 | Zero-shot baselines | Development only |
| Claude Opus 5.5 (Anthropic), in Claude Code | – | Coding assistant | Development only |
| Gemini 4 Neon (Google) | – | Coding assistant | Development only |

No closed model or proprietary API runs at runtime. No helper produces a class label.

### 7.6 Resources

Cost per 100,000 images = (100,000 / 3,600) × GPU $/h ÷ img/s; L40S at $1.80/h. Inference batch: 16 sequences,
sorted by length.

| Item | Value |
|---|---|
| Submitted (adaptive second look), one L40S | **9.5 img/s**, ≈ $5.2 per 100k, 27.6 GB peak memory; 552 s for 5,261 dev images = 105 ms of GPU time per image |
| Fast setting, one L40S | 12.1 img/s, ≈ $4.1 per 100k, over 1,000,000 images a day; Apertus 335 s, image encoder 56 s, decode 44 s for 5,261 images |
| 3-model ensemble | 2.7 img/s on one H200 |
| Training | ≈ 2.5 h on one H200 per final model, including setup and dev predictions |

**Speed engineering, L40S:** 2.9 → 12.1 img/s (4.2×) by dropping OCR, adding FP8, decoding each image once and looking
once; the adaptive second look runs at 9.5 img/s.

### 7.7 Commit and weights

- **Commit of the final submission:** `3fc42b2ae716650a03bb2bae59e3991ecd0157a4`.
- **Weights:** Apertus v1.5 8B unchanged at `1519de0ae7f3d114879291810a58259966f64c99`; SigLIP2 unchanged at
  `ceea1cba8130d8271436da4828633198c176a775`. Our LoRA adapter, `heads.pt`, `visual_projector.pt`, `run_config.json`
  and `holdout_score.json` at `mi11ion/aperture-galaxus-apertus`, folder `final-best-a`, revision
  `885e23cb5fdc9d2a860d566d2c22d60071e194fb`.

### 7.8 Optional: label errors

We sent **157 label errors** in `train.csv` to the hosts by direct message (never committed): subject 50,
text_classification 43, background 30, text_language 17, perspective 9, individuals 8. Candidates came from confident
disagreements of our OOF predictions and product-consistency checks; each was checked against the image and the
guideline. Recurring patterns: text printed on the product labelled as an overlay; food in its own pack labelled
`packaging`; supplement daily-dose (% NRV) tables labelled `none`; full-bleed images labelled `color`; brand names
labelled as a language.

## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All HackApertus projects are open-sourced.

## References

- Hack Apertus x Galaxus challenge description and FAQ (this repository); Galaxus reference notebook
  `reference/finetune_qwen35_reference.ipynb`.
- Apertus v1.5 8B: https://huggingface.co/swiss-ai/Apertus-v1.5-8B · technical report:
  https://huggingface.co/papers/2610.15542 · swiss-ai transformers fork: https://github.com/swiss-ai/transformers
- SigLIP2: https://huggingface.co/google/siglip2-so400m-patch16-512
- Orient Anything (ICML 2025): https://arxiv.org/abs/2412.18605
- MMVP / Eyes Wide Shut: https://arxiv.org/abs/2401.06209 · Cambrian-1: https://arxiv.org/abs/2406.16860
- Frame averaging (Puny et al., ICLR 2022): https://arxiv.org/abs/2110.03336
