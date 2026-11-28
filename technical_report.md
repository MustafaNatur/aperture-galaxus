# Technical report — aperture-galaxus, aperture

What we built, how it works, and what the numbers say.

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus: product image classification
- **Event:** On-site Zurich
- **Team:** aperture — Roman Zhuzhgov, Krishna Patidar, Mustafa Natur
- **Demo:** [TBD: demo video link]

> Scores are mean macro-F1 from the organisers' `metric.py`. Three protocols, never mixed in one comparison:
> **dev** = Kaggle public leaderboard (5,261 images); **OOF** = 3-fold out-of-fold by product over all 11,876
> labelled train images; **holdout** = frozen product-level holdout (600 images, 378 products, hash
> `96b1a7d62230bd00`, noise sd ≈ 1.6 points). Speeds are end to end on one L40S over all 5,261 dev images.

## 1. Summary

**Apertus learns to see.** We replace Apertus's coarse image codes with a strong open image encoder, and we teach it
left from right. Galaxus picks the operating point.

- **Prompting fails.** Zero-shot Apertus 8B scores 0.227 and 70B 0.301, against a random-feature floor of 0.220.
- **Apertus classifies in one forward pass.** Six heads, initialised from Apertus's own `lm_head` rows for the class
  names, score all 41 classes at once. No generation, no JSON parsing.
- **New eyes.** SigLIP2 soft tokens replace Apertus's VQ image span, so the fp32 VQ encoder never runs. The image is
  padded to a white square, not stretched (+2.9 holdout points, every dimension up).
- **Left from right.** 44% of perspective errors were left/right mirror swaps. A direction head that is exactly
  mirror-equivariant by construction, plus adaptive flip TTA, fixes most of them.
- **Submitted (adaptive TTA): 0.9074 on dev at 9.6 img/s on one L40S, ≈ $5.2 per 100k images.** Final private
  score: [TBD: Kaggle final (private) score].

| Operating point | Dev | L40S img/s | $/100k (L40S $1.80/h) |
|---|---|---|---|
| Fast: 1 model, 1 view | 0.9042 | 12.1 | ≈ 4.1 |
| **Recommended: adaptive TTA (submitted)** | **0.9074** | **9.6** | **≈ 5.2** |
| Full 2-view TTA | 0.9072 | 6.0 | ≈ 8.4 |
| Accurate: 3-model ensemble + TTA | 0.9102 | ≈ 1.5 (H200: 2.7) | ≈ 30+ |
| 4-model ensemble | 0.9115 | ≈ 1.5 | – |
| 6-model ensemble | 0.9098 | – | – |
| Galaxus Qwen 3.5 9B finetune (hosts) | 0.917 | ≈ 25 | ≈ 2.0 |
| Gemini Argon / Gemini Flash zero-shot (hosts) | 0.834 / 0.806 | – | – |

We are in the group between Flash and Qwen: 0.907 against Qwen's 0.917, at 2.6× Qwen's cost per image at our
recommended point. The best other team on the public board scored 0.864 at the time of writing. **Caveat:** the final
models were self-trained on dev images with teacher soft labels (allowed; dev labels never used), which slightly
flatters the dev scores. Our out-of-fold estimate for unseen data is ≈ 0.89–0.90.

## 2. Architecture

Runtime data flow of the submitted configuration (`src/predict.py`):

```
image ──► RGB, transparency on white ──► pad to a white square ──► SigLIP2 so400m/16 at 512 px ──► 32×32 patches
      ──► 2×2 pixel-unshuffle ──► 256 dense + 1 pooled soft tokens ──► MLP projector (LayerNorm, gain = embedding RMS)
prompt + soft tokens (in Apertus's VQ image span, NO_VQ) + product context + 6 query tokens ("\nperspective:", ...)
      ──► Apertus v1.5 8B, LoRA merged, FP8 linear layers ──► ONE forward pass, no generation
      ──► six query heads + pooled heads ──► perspective confidence ≥ 0.7? keep single view
                                         ──► else: second, mirrored view; equivariant perspective head ──► argmax ──► csv
```

No OCR and no second image encoder at runtime. Training runs on Hugging Face Jobs (H200, `jobs/lora/job.py`,
checkpoint after every epoch); inference on one GPU (`src/predict.py`, or `jobs/final/job.py` on HF Jobs).

### Target architecture (mandatory)

The method is deployable **a) on-premise**, **b) air-gapped** and **c) in a sovereign Swiss cloud**:

- **Open weights only.** Apertus v1.5 8B (`1519de0`) with our merged LoRA and heads, plus SigLIP2 as the image
  encoder. No closed model and no API at runtime.
- **Apertus classifies.** SigLIP2 only produces input tokens. Every class score is a head on Apertus's final hidden
  states. The hosts confirmed that a pipeline with open helpers is fine.
- **One GPU, no network.** `predict.py` reads local weights. Measured on an L40S, which the hosts named as the
  production class of GPU.

| Phase | Dependency | Needed at runtime? |
|---|---|---|
| Build | Kaggle API (data), Hugging Face Hub (weights), GitHub (swiss-ai transformers fork), PyPI | No: mirror once |
| Build | Hugging Face Jobs, Kaggle notebooks (GPUs) | No |
| Development only | Hack Apertus API (zero-shot baselines), coding assistants (Section 7.5) | No |
| Runtime | Python, PyTorch, swiss-ai transformers fork, PEFT, torchao; local weights | Local files only |

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-8B`, revision `1519de0ae7f3d114879291810a58259966f64c99`.
- **How it is used:** LoRA fine-tuning plus classification heads; one-pass inference; zero-shot baselines (8B and 70B
  via the Hack Apertus API).
- **Where it runs:** local weights on one GPU.

**One-pass classifier.** A one-line system prompt, the product context (title, brand, product type, category,
subcategory) and six query strings (`"\nsubject:"`, ..., `"\ntext language:"`). We call the backbone without
`lm_head`, so the 131k-vocabulary projection is never computed. For each class we average the `lm_head` rows of the
tokens of its name: at step zero a query head is literally Apertus's next-token score over the class names. Pooled
heads read `[last token ; sequence mean]`, initialised the same way.

**Soft image tokens.** SigLIP2 so400m/16 at 512 px gives 32×32 patches; a 2×2 pixel-unshuffle gives 256 tokens, and
the pooled vector is the 257th. An MLP projector with LayerNorm and a gain initialised at the RMS of Apertus's input
embeddings writes them into the positions of Apertus's own VQ image span (`NO_VQ=1`).

**Mirror-equivariant direction head.** Each training image is paired with its mirror in the batch. A zero-initialised
score `g` on the pooled state shifts the perspective logits:

`z_eq(x) = ½[z(x) + P·z(mirror x)] + (g(x) − g(mirror x))·s`

`P` swaps left and right classes; `s` is +1 on left classes, −1 on right classes, 0 elsewhere. Mirroring the input
swaps left and right in the output exactly (unit-tested), so the left/right decision can only come from features that
change under mirroring.

**Adaptive TTA.** The mirrored view costs a second forward pass. We run it only when the single-view perspective
confidence is below 0.7 (27% of dev images) and use the equivariant heads there; all other images keep the single view.

**Recipe of the submitted model** (`src/train_lora.py`):

| Setting | Value |
|---|---|
| LoRA | r 32 on q/k/v/o/up/down of the language model |
| Data | All 11,876 labelled train images (human labels only) + 5,261 dev images with soft targets from a teacher ensemble; cells with teacher confidence < 0.5 masked |
| Rare classes | Repeated to a target of 400 examples per class, at most 4× |
| Synthetic overlays | Generated certification seals, promo stickers and pictograms pasted on text-free images, labelled with the overlay class, text_language masked; 15% of eligible images |
| Loss | Cross entropy per dimension on labelled cells; perspective label smoothing 0.1 |
| Optimiser | AdamW, cosine; LR 2e-4 LoRA, 1e-3 projector; 2.2 epochs; seed 3407; one H200 on HF Jobs |
| Inference | LoRA merged; FP8 (torchao) on Apertus linear layers only, 99.58% cell agreement with bf16; heads and SigLIP2 bf16 |

## 4. Data

- **Source:** the Kaggle competition data only, under the Kaggle competition rules.
- **Labels used:** human labels from `train.csv`. Prelabels with source `model` are never targets.
- **Holdout:** frozen and product-level, asserted by every job; fold 0 of the 3-fold CV. Used for ablations; the
  submitted model trains on all labelled data, so its estimate is OOF.
- **Dev images:** never hand-labelled, dev labels never used. Self-training on teacher soft labels (allowed).
- **Final images:** inference only.
- **Kept out of the repository:** no images, csv files, labels, predictions or token shards. We delete the data after
  the event, as the rules require. Some images show people; we process them only for this task and publish none.

## 5. Limitations

- **Dev is flattered by self-training** on dev images; expect ≈ 0.89–0.90 on unseen data (OOF).
- **Holdout noise.** Overall sd ≈ 1.6 points; differences under ~1.5 points are not evidence. Decisions after the
  first day used 3-fold OOF.
- **Equivariance erases one-sided priors** on mirrored images (for example handled kettles). Adaptive TTA keeps the
  single view for 73% of dev images, which limits this.
- **certification_seal is rare.** Synthetic overlays lift its OOF F1 from 0.529 to 0.643; it is still the weakest
  class.
- **Not tested:** missing or poor product context; Apertus 70B fine-tuning; 3D renders.
- **Peak memory** on the L40S: 27.6 GB (submitted configuration), well within its 48 GB.

## 6. Reproducibility

- **Hardware:** HF Jobs H200 for training; L40S for the speed figures; CPU for calibration and submission.
- **Software:** PEP 723 headers in `jobs/*/header.py`, including
  `transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4`.
- **Seeds and split:** 3407; every job asserts the split hash `96b1a7d62230bd00` (with the fold index for CV runs).
- **Weights:** `swiss-ai/Apertus-v1.5-8B` at `1519de0`; `google/siglip2-so400m-patch16-512`; our adapter, heads and
  projector at `mi11ion/aperture-galaxus-apertus`, folder `final-best-a`, revision [TBD: final public revision].
- **Commit:** [TBD: final commit].

Steps (`GALAXUS_DATA` = the unzipped Kaggle folder):

1. **Train:** `jobs/lora/job.py` is self-contained; settings are environment variables (for example `SIGLIP=1
   SIGLIP_DENSE=1 SIGLIP_PAD=1 NO_VQ=1 PAIR_MIRROR=1 LORA_R=32 RARE_TARGET=400 MAX_REPEATS=4 SYNTH_RATE=0.15
   PSEUDO_FILE=...`); `run_config.json` in the weights folder records the full set.
2. **Predict:** `FP8=1 ADAPTIVE_TTA=0.7 python src/predict.py --model-dir <Apertus dir> --csv <final.csv> --run
   <final-best-a> --out <dir>`. It prints img/s. Several `--run` dirs form an ensemble on one base model.
3. **Submit:** `python src/submit.py --dev <dev.jsonl> --final <final.jsonl> --out submission.csv`; it validates ids,
   order and class names as Kaggle does.

## 7. Galaxus challenge: results and resources

### 7.1 Kaggle

- **Team:** aperture.
- **Selected submission:** adaptive TTA, public (dev) **0.9074**; private (final): [TBD: Kaggle final (private) score].

### 7.2 Evaluation protocol

- **Metric:** the organisers' `metric.py`, unchanged.
- **Splits:** product-level holdout for early ablations; 3-fold OOF by product (models on 2/3 of the data plus dev
  self-training) for later decisions; ensembles and weights cross-fitted.
- **Honesty rules:** post-processing reported cross-fitted; no per-dimension variant picking; final images inference
  only.

### 7.3 Results

**Holdout ablations** (one change at a time, sd ≈ 1.6):

| Run | Change | Holdout | Kept? |
|---|---|---|---|
| Zero-shot 8B / 70B | API, full guideline | 0.227 / 0.301 | – |
| 1 | Apertus's own VQ codes, epoch 1 | 0.782 | No |
| 2A | SigLIP2 soft tokens, no VQ, flip TTA | 0.837 | Yes |
| 3P | + 8 tuned SigLIP blocks + OCR | 0.845 | No |
| 4B | + Orient Anything stream + equivariant head | 0.866 (perspective 0.731 → 0.856) | Head yes |
| R | LoRA r32, 3 epochs | 0.866 | r32 yes |
| 9 | SigLIP + equivariant head, with OCR | 0.849 | – |
| 9n | same, no OCR | 0.856 (text_language 0.772 → 0.846; weighted F1 0.882 → 0.931) | Yes |
| E2 | pad instead of stretch | 0.878 (+2.9; every dimension up; weighted F1 0.930 → 0.940) | Yes |
| E3 | rare-class repeats | 0.870 (+2.1) | Yes |
| E1 | image tiles | 0.837 | No |
| PS1 | 16 Orient Anything blocks tuned, perspective loss ×2 | 0.70 at epoch 1 (collapsed) | No |
| PS2 | DINOv2-448 tuned | 0.854, no perspective gain | No |
| 6 | 64 image tokens | 0.745 at epoch 1 | No |

**Out-of-fold** (3-fold by product, all 11,876 labelled images):

| Setup | OOF |
|---|---|
| 4B setup | 0.8846 |
| 4B + synthetic overlays (certification_seal F1 0.529 → 0.643, text_classification 0.826 → 0.846) | 0.8886 |
| **Lean: SigLIP only, no OCR** (basis of the submission) | **0.8887** |
| R | 0.8882 |
| Two diverse setups, equal weights (cross-fitted) | 0.900 |
| Same, per-dimension fitted weights | 0.899 |
| Equal compute: second diverse model, single view / one model + TTA | 0.896 / 0.889 |
| Adaptive TTA at 0.7 (mirrors 37%; perspective 0.828 vs 0.806 single, 0.828 full TTA) / full TTA | 0.8879 / 0.8887 |

**Encoder probes** (frozen, linear, all dimensions): SigLIP2 so400m 0.793; PE core 0.776; SigLIP2 giant 0.771; PE
spatial 0.730; DINOv2-L 0.719, but DINOv2-L has the best perspective probe (0.778, 0.808 with a grid).

### 7.4 What mattered (measured insights)

1. **Prompting is at chance** (0.227 / 0.301 vs 0.220). Apertus has to be trained.
2. **Apertus's VQ codes are the bottleneck.** Its own codes: 0.782 at epoch 1; SigLIP2 soft tokens: 0.837, and the
   slow fp32 VQ encoder disappears. Of the encoders we probed, SigLIP2 so400m was best overall.
3. **Perspective is chirality, not label noise.** 44% of perspective errors were left/right swaps; the model gave the
   same answer on an image and its mirror 51% of the time; mirror pairs in train are labelled consistently (8 of 8).
   Adding a direction-aware stream (Orient Anything) together with the equivariant head took holdout perspective from
   0.731 to 0.856 (run 4B); the head alone, on SigLIP only, lifted out-of-fold perspective from 0.806 to 0.828.
4. **Pad, don't stretch.** Stretching to a square distorts shape and text; padding gave +2.9 holdout points on every
   dimension, the largest single gain after the encoder swap.
5. **OCR hurt.** It cost 2.4× speed and lowered text_language (0.846 without vs 0.772 with, holdout; weighted F1
   0.931 vs 0.882). Our reading: OCR text from multilingual packs pulls the decision toward whichever language it
   happens to read, while the guideline asks for the first or most prominent one. Dropped.
6. **Synthetic overlays fix the rarest overlay class.** certification_seal OOF F1 0.529 → 0.643.
7. **Diversity beats TTA at equal compute** (0.896 vs 0.889 OOF), and equal-weight ensembles are as good as fitted
   ones. TTA pays only where the model is unsure: adaptive TTA keeps full-TTA perspective with 37% of the extra passes
   (OOF).
8. **What gave nothing:** calibration (per-class bias, τ, constraints, product pooling; cross-fitted on 12k OOF);
   near-duplicate retrieval (the model is already 97–98% correct on near-duplicates); tiles; tuning orientation or
   DINOv2 encoders; fewer image tokens.
9. **Pitfalls.** transformers 5.24 silently loads a random Apertus vision tokenizer (key-name mismatch; use the
   swiss-ai fork and print the loading info). The VQ tokenizer needs strict fp32 (half precision flips ~7% of codes).

### 7.5 Models

| Model | Version | Role | Phase |
|---|---|---|---|
| Apertus v1.5 8B (`swiss-ai/Apertus-v1.5-8B`) | rev `1519de0`; adapter `mi11ion/aperture-galaxus-apertus/final-best-a` [TBD: final public revision] | The classifier | Runtime, development |
| SigLIP2 so400m (`google/siglip2-so400m-patch16-512`) | [TBD: SigLIP2 revision] | Image encoder (soft tokens) | Runtime, development |
| Orient Anything (`Viglong/Orient-Anything`) on `facebook/dinov2-large`; DINOv2-L; PE core/spatial; SigLIP2 giant | as on the Hub | Ablations and probes | Development only |
| EasyOCR (en/de/fr/it/nl) | as on PyPI | OCR ablations | Development only |
| Teacher ensemble (our own Apertus runs) | – | Soft labels for dev self-training | Development only |
| Apertus v1.5 8B and 70B via the Hack Apertus API | as served on 27 Nov 2026 | Zero-shot baselines | Development only |
| Claude (Anthropic) | Claude Opus 5.5 in Claude Code [TBD: confirm other versions] | Coding assistant | Development only |
| Gemini (Google) | [TBD: Gemini version] | Code review | Development only |

No closed model or proprietary API runs at runtime. No helper produces a class label.

### 7.6 Resources

Cost per 100,000 images = 27.8 × GPU $/h ÷ img/s; L40S at $1.80/h.

| Item | Value |
|---|---|
| Submitted (adaptive TTA), one L40S | **9.6 img/s**, ≈ $5.2 per 100k; final set (5,292 images) ≈ 9 min |
| Fast option, one L40S | 12.1 img/s, ≈ $4.1 per 100k; 5,261 dev images: Apertus 335 s, image encoder 56 s, decode 44 s |
| 3-model ensemble + TTA | ≈ 1.5 img/s on an L40S (2.7 on an H200), ≈ $30+ per 100k |
| Peak memory | 27.6 GB on the L40S (submitted configuration) |
| Training | One H200 on HF Jobs, 2.2 epochs; [TBD: training GPU hours] |

**Speed engineering, L40S:** 2-view TTA + sequential OCR 2.9 img/s → single view + background OCR 4.1 → OCR in
worker processes + FP8 5.2 → no OCR, FP8, single view 12.1 (4.2× overall); adaptive TTA 9.6.

### 7.7 Commit and weights

- **Commit of the final submission:** [TBD: final commit].
- **Weights:** Apertus v1.5 8B unchanged at `1519de0`. Our LoRA adapter, `heads.pt`, `visual_projector.pt` and
  `run_config.json` at `mi11ion/aperture-galaxus-apertus`, folder `final-best-a`, revision
  [TBD: final public revision].

### 7.8 Optional: label errors

We send **162 confirmed label errors** to the hosts as a csv by direct message (never committed): subject 50, text_classification 43,
background 30, text_language 22, perspective 9, individuals 8. Candidates came from confident learning on OOF
probabilities and product-consistency checks; each was checked by eye against the guideline. Systematic patterns:
printed text counted as an overlay; food in its own pack labelled `packaging`; supplement %NRV tables labelled
`none`; full-bleed images labelled `color`; product names treated as English; the tie-break language rule missed.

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
- Our notes: `docs/proposals/error_analysis.md`, `perspective.md`, `accuracy.md`, `speed.md`, `techniques.md`,
  `oof_analysis.md`
