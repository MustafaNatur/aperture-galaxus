# Technical report — aperture-galaxus, aperture

What we built, how it works, and what the numbers say.

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus: product image classification
- **Event:** On-site Zurich
- **Team:** aperture — Roman Zhuzhgov, Krishna Patidar, Mustafa Natur
- **Demo:** [TBD: demo video link]

> Values in the form [TBD: ...] are not measured yet. Every other number was measured on the frozen product-level
> holdout (600 images, 378 products, split hash `96b1a7d62230bd00`) with the organisers' `metric.py`, or on the named
> hardware. Galaxus's baselines are measured on dev, so they are context, not a like-for-like comparison.

## 1. Summary

**Apertus learns to see.** We replace Apertus's coarse image codes with a strong open image encoder, and we teach it
left from right.

- **Prompting fails.** Zero-shot Apertus 8B scores 0.227 mean macro-F1 and Apertus 70B scores 0.301, against a
  random-feature floor of 0.220. Apertus has to be trained.
- **Apertus does the classification in one forward pass.** It reads the task prompt, the image and the product
  context. Six heads read its final hidden states and score all 41 classes at once. There is no text generation and
  no JSON parsing. The heads start from Apertus's own `lm_head` rows for the class names.
- **Its own eyes are the bottleneck.** Apertus 1.5 sees an image as discrete VQ codes, one per 16 px patch. Trained on
  those codes it reaches 0.782 after one epoch. A frozen SigLIP2 linear probe on just two pooled vectors reaches
  0.767. We therefore replace the VQ image span with 257 SigLIP2 soft tokens (run 2A). That gives **0.837** with flip
  test-time augmentation, at **16 img/s end to end on one H200**, and the fp32 VQ encoder never runs.
- **Its remaining weakness is chirality.** 44% of the perspective errors are left/right mirror swaps. The model gives
  the same answer on an image and on its mirror 51% of the time. The labels are consistent, so this is not label
  noise. Our fixes are flip TTA (+9.2 perspective points, measured), a tuned image encoder, and a geometry encoder
  (Orient Anything) with an exactly mirror-equivariant direction head.
- **Final:** [TBD: final holdout of the selected run] on the holdout, [TBD: Kaggle public score] on the public
  leaderboard, at [TBD: L40S end-to-end img/s, dry run] on one L40S.

## 2. Architecture

Runtime data flow of the selected configuration (`src/predict.py`; runs 2A and later):

```
image ──► RGB, transparency on white ──► SigLIP2 so400m/16 at 512 px ──► 32×32 patch grid
      ──► 2×2 pixel-unshuffle ──► 256 tokens + 1 pooled token ──► MLP projector (LayerNorm, gain = embedding RMS)
      ──► [optional] Orient Anything (DINOv2-L) at 224 px, white-padded square ──► 64 + 1 tokens, own projector
      ──► [optional] EasyOCR ──► one line of visible text
prompt + soft image tokens + product context (+ OCR line) + 6 query tokens ("\nperspective:", ...)
      ──► Apertus v1.5 8B + LoRA, bf16, ONE forward pass, no generation                       (train_lora.py)
      ──► query heads (state at each query token) and pooled heads ([last ; mean])
      ──► run on the image and on its mirror (flip TTA): perspective swapped back and averaged,
          text dimensions from the original view; direction head adds g(x) − g(mirror x) to left/right logits
      ──► [optional] post-processing chosen by cross-fitting (postprocess.py) ──► argmax ──► csv  (submit.py)
```

Apertus's VQ image span is still in the sequence layout, but its positions are filled with the soft tokens
(`NO_VQ=1`). The fp32 VQ tokenizer is not loaded at inference.

Where each part runs:

| Part | Development | Runtime |
|---|---|---|
| VQ image tokens (run 1 only) | Encoded once on Kaggle T4s and an HF L40S, strict fp32, cached as int32 shards | Not used by the selected configuration |
| OCR | EasyOCR on Kaggle GPUs, cached per image | Inline in `predict.py` |
| Training | Hugging Face Jobs, H200, `jobs/lora/job.py`, checkpoint uploaded after every epoch | — |
| Inference | Hugging Face Jobs, `jobs/final/job.py`: one base model, one named LoRA adapter per run, probabilities averaged | One GPU, `src/predict.py` |
| Calibration | Local CPU, `src/calibrate.py` | Stored `postproc.json` (currently "raw") |

### Target architecture (mandatory)

The method is deployable **a) on-premise**, **b) air-gapped** and **c) in a sovereign Swiss cloud**:

- **Open weights only.** Apertus v1.5 8B (`1519de0`) with our LoRA adapter and heads, plus open-weights helpers:
  SigLIP2 (image encoder), Orient Anything / DINOv2-L (image encoder, runs 4A/4B), EasyOCR (OCR). No closed model
  and no API at runtime.
- **Apertus classifies.** The helpers only produce input tokens or a line of text. Every class score is a head on
  Apertus's final hidden states. The hosts confirmed that a multi-step pipeline with open helpers is fine.
- **One GPU, no network.** `predict.py` reads local weights and files. The hosts said production must not require an
  A100/H200-class GPU, so the L40S figure is the one that counts: [TBD: L40S end-to-end img/s, dry run].

External dependencies:

| Phase | Dependency | Needed at runtime? |
|---|---|---|
| Build | Kaggle API (data), Hugging Face Hub (weights; publishing our adapter), GitHub (swiss-ai transformers fork), PyPI | No: mirror weights and wheels once |
| Build | Hugging Face Jobs, Kaggle notebooks (GPUs) | No |
| Development only | Hack Apertus API (zero-shot baselines), coding assistants (Section 7.5) | No |
| Runtime | Python with the swiss-ai transformers fork, PyTorch, PEFT, EasyOCR; local weights | Local files only |

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-8B`, revision `1519de0ae7f3d114879291810a58259966f64c99`.
- **How it is used:** LoRA fine-tuning plus classification heads, one-pass inference, zero-shot baselines (8B and
  70B via the Hack Apertus API).
- **Where it runs:** local weights on one GPU.

**One-pass classifier.** The system prompt is one line: "Classify this product image along six dimensions." The
product context gives title, brand, product type, category and subcategory. Six query strings follow
(`"\nsubject:"`, ..., `"\ntext language:"`). We call the transformer backbone without `lm_head`, so no 131k-vocabulary
projection is computed.

**Heads start from Apertus's vocabulary.** For each class we average the `lm_head` rows of the tokens of its name
(for example " front angle left"). A query head reads the state at its dimension's query token. At step zero it is
literally Apertus's next-token score over the class names. A pooled head reads `[last token ; sequence mean]`, with its
last-token half initialised the same way. Both head sets train together. We report each, and the flip-TTA variant of
each.

**Soft image tokens (run 2A onwards).** SigLIP2 so400m/16 at 512 px gives a 32×32 patch grid. A 2×2 pixel-unshuffle
turns it into 256 tokens, and the pooled vector is the 257th token. An MLP projector with LayerNorm maps them into
Apertus's embedding space, and a learned gain starts at the RMS of Apertus's input embeddings. This way the soft
tokens enter at the scale Apertus expects.

**Mirror-equivariant direction head (runs 4A/4B).** Each image and its mirror sit in the same batch
(`PAIR_MIRROR=1`). A zero-initialised linear score `g` on the pooled state shifts the perspective logits:

`z_eq(x) = ½[z(x) + P·z(mirror x)] + (g(x) − g(mirror x))·s`

Here `P` swaps left and right classes and `s` is +1 on left classes, −1 on right classes and 0 elsewhere. Mirroring
the input swaps left and right in the output exactly, by construction (unit-tested). The left/right decision can then
come only from features that change under mirroring. At step zero the head equals plain flip TTA.

**Adapter and recipe** (`src/train_lora.py`):

| Setting | Value |
|---|---|
| LoRA | r 16 (r 32 in capacity run R), alpha = r, dropout 0, on q/k/v/o/up/down projections of the language model |
| Targets | Human labels only; model prelabels are never targets |
| Loss | Cross entropy per dimension on labelled cells; perspective label smoothing 0.1 |
| Rare classes | Repeated up to 3×, target 200 examples per class (as in the organisers' recipe) |
| Mirroring | Horizontal mirror with left/right label swap. Text-free images by default; `MIRROR_ALL` mirrors every human perspective label and masks the text labels of mirrored copies |
| Optimiser | AdamW, wd 0.01; LR 2e-4 LoRA, 1e-3 heads, 5e-4 projector, 2e-5 tuned encoder blocks; 5% warm-up, cosine |
| Batch, precision | 4 × 4 accumulation; bf16 (tuned encoder blocks fp32 under bf16 autocast); clipping 1.0; gradient checkpointing |
| Epochs, seed | 2 (3 in run R), seed 3407 |

**Post-processing.** `calibrate.py` compares raw argmax with per-class log-biases, one logit-adjustment τ per
dimension, soft guideline constraints and product-level pooling. Each is 2-fold cross-fitted by product. Raw argmax
won, so the selected configuration uses none of them.

**Serving stack.** Plain PyTorch with the swiss-ai transformers fork (commit `3797303`), bf16, batches sorted by
length. No quantisation, no vLLM.

## 4. Data

- **Source:** the Kaggle competition data only (train, dev and final images, product context, labels, guideline,
  `metric.py`), under the Kaggle competition rules.
- **Labels used:** human labels from `train.csv`. Prelabels with source `model` are never targets.
- **Holdout:** frozen and product-level: 600 images from 378 products, seed 3407, hash `96b1a7d62230bd00`, asserted by
  every job. For 3-fold product cross-validation, fold 0 holds this frozen holdout.
- **Dev images:** never hand-labelled. Self-training on dev pseudo-labels is implemented (allowed by the rules);
  whether the final run uses it: [TBD: self-training used / result]. Once dev is in training, we decide on the
  holdout only.
- **Final images:** inference only.
- **Kept out of the repository:** no images, csv files, labels, predictions, OCR outputs or token shards. We delete
  the data after the event, as the rules require.
- **Personal information:** some images show people (the `individuals` dimension). We process them only for this
  task and publish none.

## 5. Limitations

- **Small holdout, large noise.** Bootstrap over products: overall sd ≈ 1.6 points, perspective CI [0.660, 0.787],
  text_classification CI [0.632, 0.865]. Differences under ~1.5 points overall are not evidence. The 3-fold CV is meant
  for decisions.
- **text_classification is measured on 2 certification_seal cells.** Both are missed, so that class scores F1 = 0
  and costs 16.7 points. Without it the dimension scores 0.852. Dev has about 25 such cells.
- **Flip TTA erases real left/right priors.** Some product groups have one-sided conventions (for example handled
  kettles, footwear). The holdout has almost none of them, so the effect is unmeasured.
- **Tuning the image encoder costs text.** In run 3P, text_language fell to 0.72 at epoch 1, against 0.83 for 2A.
- **Speed is measured on an H200 only** so far: [TBD: L40S end-to-end img/s, dry run], [TBD: inference peak memory].
- **Orient Anything's "front"** comes from VLM annotations of 3D models, not from the Galaxus conventions.
- **Not tested:** missing or poor product context; Apertus 70B fine-tuning; synthetic renders.
- **Zero-shot comparison** used 200 holdout images for 8B and [TBD: n images] for 70B.

## 6. Reproducibility

- **Hardware:** Hugging Face Jobs H200 for training and inference. Kaggle T4 ×2 and an HF L40S for VQ token encoding
  and OCR. CPU for calibration and submission.
- **Software:** PEP 723 headers in `jobs/*/header.py`, including
  `transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4`.
- **Seeds and split:** 3407 everywhere; every job asserts the split hash `96b1a7d62230bd00` (with the fold index for CV
  runs).
- **Weights:** `swiss-ai/Apertus-v1.5-8B` at `1519de0`. The mirror `cpral/Apertus-V1.5-8B-ungated` at `edf1139`, used
  on Kaggle without secrets, is sha256-identical file by file. Helpers: `google/siglip2-so400m-patch16-512`,
  `Viglong/Orient-Anything` (`croplargeEX2/dino_weight.pt`) loaded into `facebook/dinov2-large`, EasyOCR
  (en/de/fr/it/nl).
- **Commit:** [TBD: final commit].

Steps (`GALAXUS_DATA` = the unzipped Kaggle folder):

1. **OCR** (if the run uses it): `kernels/aperture-ocr` caches one EasyOCR result per image.
2. **Train:** `jobs/lora/job.py` is self-contained (header, `src/` modules, body). Settings are environment
   variables, for example run 2A: `SIGLIP=1 SIGLIP_DENSE=1 NO_VQ=1 EPOCHS=2`. Runs 4A/4B add
   `DINO=facebook/dinov2-large DINO_INIT=Viglong/Orient-Anything:croplargeEX2/dino_weight.pt DINO_SIZE=224
   PAIR_MIRROR=1 OCR_DIR=...`, and 4B also tunes SigLIP (`SIGLIP_TRAIN_BLOCKS=[TBD]`). CV runs set `FOLD=k NFOLDS=3`.
   Launch command: [TBD: HF Jobs command and flavor of the selected run].
3. **Calibrate:** `python src/calibrate.py --run <run dir>` prints raw and cross-fitted scores and writes
   `postproc.json`.
4. **Predict:** `python src/predict.py --model-dir <Apertus dir> --csv <final.csv> --run <run dir> [<run dir> ...] --out <dir>`. Several
   runs form an ensemble on one loaded base model. It prints img/s.
5. **Submit:** `python src/submit.py --dev <dev.jsonl> --final <final.jsonl> --out submission.csv`. It validates ids,
   order and class names as Kaggle does.

## 7. Galaxus challenge: results and resources

### 7.1 Kaggle

- **Team:** aperture.
- **Selected submission, public score (dev):** [TBD: Kaggle public score].

### 7.2 Evaluation protocol

- **Metric:** the organisers' `metric.py`, unchanged: the mean over six dimensions of macro-F1 on human-labelled
  relevant cells.
- **Split:** the frozen product-level holdout above. No product appears in both train and holdout.
- **Honesty rules:** post-processing is reported cross-fitted. Variants are not chosen per dimension (that choice is
  noise out of sample: −0.2 points, CI [−1.6, +2.0]). Final images are inference only.

### 7.3 Results

Holdout macro-F1. Dashes mean the value was not logged per dimension.

| Method | subject | backgr. | persp. | indiv. | text_cl. | text_lang. | **Mean** |
|---|---|---|---|---|---|---|---|
| Random-feature floor | – | – | – | – | – | – | **0.220** |
| Zero-shot Apertus 8B, API, guideline prompt (200 img) | – | – | – | – | – | – | **0.227** |
| Zero-shot Apertus 70B, API | – | – | – | – | – | – | **0.301** |
| Frozen SigLIP2 linear probe, 2 pooled vectors | – | – | 0.591 | – | 0.653 | 0.83 (OOF) | **0.767** |
| Run 1: Apertus VQ tokens 384 px, LoRA r16, epoch 1 | – | – | – | – | – | – | **0.782** |
| Run 2A: SigLIP soft tokens, no VQ, pooled heads, no TTA | 0.853 | 0.900 | 0.640 | 0.989 | 0.710 | 0.854 | **0.824** |
| **Run 2A + flip TTA** (2 epochs) | 0.849 | 0.898 | **0.731** | 0.978 | 0.710 | 0.854 | **0.837** |
| Run 3P: 2A + 8 tuned SigLIP blocks + mirror all + OCR | – | – | [TBD] | – | – | [TBD] | **[TBD: final of run 3P]** |
| Run 4A: + Orient Anything stream + direction head, SigLIP frozen | – | – | [TBD] | – | – | – | **[TBD: final holdout of run 4A]** |
| Run 4B: as 4A, SigLIP tuned | – | – | [TBD] | – | – | – | **[TBD: final holdout of run 4B]** |
| Run R: capacity run, LoRA r32, 3 epochs | – | – | [TBD] | – | – | – | **[TBD: final holdout of run R]** |
| 3-fold fold ensemble (OOF) | – | – | – | – | – | – | **[TBD: OOF / ensemble score]** |
| Selected submission, Kaggle dev | – | – | – | – | – | – | **[TBD: Kaggle public score]** |

Galaxus on **dev** for context: Qwen 3.5 9B finetuned 0.917 (perspective 0.866), Gemini Flash zero-shot 0.806.

**Ablations measured on run 2A** (one change at a time):

| Change | Effect |
|---|---|
| Flip TTA (image + mirror, perspective swapped back) | perspective +9.2 points, CI [+2.5, +15.7]; overall 0.824 → 0.837. The only variant effect clearly outside the noise |
| Query heads vs pooled heads | 0.824 vs 0.824 (with TTA 0.834 vs 0.837): no difference |
| Per-class bias, τ, constraints, product pooling (cross-fitted) | 0.8367 vs raw 0.8367: no gain |
| Variant chosen per dimension | +0.3 in sample, −0.2 out of sample: noise |
| Product-type left/right prior after TTA | perspective 0.731 → 0.738: inside the noise, not used |
| Boosting `other` text by threshold | 0.710 → 0.692–0.710: hurts |
| Tuned SigLIP blocks + mirror all + OCR (run 3P, epoch 1 vs 2A at epoch 1) | perspective 0.66–0.70 vs 0.59–0.61; text_language 0.72 vs 0.83 |

### 7.4 What mattered (measured insights)

1. **Prompting is at chance.** Zero-shot Apertus 8B with the full guideline and a JSON schema scores 0.227, and 70B
   scores 0.301, against a 0.220 floor. Apertus 8B answers with the majority classes for nearly every image, and macro-F1
   punishes that.
2. **The released transformers 5.24 silently loads a random Apertus vision tokenizer.** The checkpoint names
   (`encoder.down.N.block.M`) do not match the library's (`encoder.stages.N.layers.M.resnet`). Loading succeeds and
   the features are garbage. The swiss-ai fork (`3797303`) loads with 0 missing, 0 unexpected and 0 mismatched keys.
   Always print `output_loading_info`.
3. **The VQ tokenizer must run in strict fp32.** Half precision flips ~7% of the codes, and TF32 flips ~0.9%
   (measured). Strict fp32 on an L40S runs at 13.5 img/s and matches the T4 codes exactly. On a T4, fp16 gives NaN from
   layer 3 and bf16 takes 3–5.6 s per image, so T4s are unusable for the language model.
4. **Apertus's 16 px VQ codes are the bottleneck.** Trained on its own codes, Apertus reaches 0.782 after one epoch. A
   frozen SigLIP2 probe on only two pooled vectors reaches 0.767, with text_language already at 0.83 (OOF). Replacing the VQ span with 257 SigLIP soft tokens lifts the score to 0.837 and removes the fp32 encoder, the
   slowest stage of the pipeline.
5. **Perspective is a chirality problem, not label noise.**
   - 38 of 87 perspective errors (44%) are pure left/right mirror swaps. Fixing only those would give 0.855.
   - Within front-angle images the model picks the side right 62% of the time.
   - It gives the same answer on an image and on its mirror 51% of the time. An equivariant model would score 0%.
   - In train, 8 of 8 within-product mirror pairs carry mirrored labels, and near-duplicates agree on perspective 94%
     of the time.
   - This matches the literature: caption-trained encoders are weak at orientation. In the Orient Anything ablation,
     a DINOv2 initialisation reaches 69.9% orientation accuracy against 49.3% for CLIP. MMVP and Cambrian-1 show the
     same, and that adding DINOv2 tokens to a CLIP/SigLIP stream helps.
   - Our response: flip TTA (measured +9.2), a tuned SigLIP (run 3P), and Orient Anything plus the equivariant
     direction head (runs 4A/4B).
6. **Tuning the image encoder trades text for geometry.** Tuning the last 8 SigLIP blocks raised epoch-1 perspective
   (0.66–0.70 vs 0.59–0.61) but cut text_language (0.72 vs 0.83). That is why 4A keeps SigLIP frozen and adds geometry
   through a separate stream.
7. **Calibration does not help a well-trained model here.** Every cross-fitted post-processing option tied raw argmax.
8. **OCR carries the text signal.** EasyOCR finds text on 95.8% of images labelled with text, but also on 38.9% of
   images labelled none, so it feeds Apertus a line of text and does not decide. Nutrition keywords hit 65.6% of
   `nutritional_info` images against 1.5% of `none`. Spec patterns hit 58.7% against 3.0%.

### 7.5 Models

| Model | Version | Role | Phase |
|---|---|---|---|
| Apertus v1.5 8B (`swiss-ai/Apertus-v1.5-8B`) | rev `1519de0`; LoRA adapter [TBD: adapter revision] | The classifier | Runtime, development |
| SigLIP2 so400m (`google/siglip2-so400m-patch16-512`) | as on the Hub [TBD: revision] | Image encoder (soft tokens) | Runtime, development |
| Orient Anything V1-Large (`Viglong/Orient-Anything`, `croplargeEX2`), on `facebook/dinov2-large` | [TBD: revision]; CC-BY-4.0 | Geometry image encoder (runs 4A/4B) | Runtime if 4A/4B is selected |
| EasyOCR | [TBD: version]; en/de/fr/it/nl | Reads visible text into one prompt line | Runtime, development |
| Apertus v1.5 vision tokenizer (same checkpoint) | rev `1519de0`, fp32 | Discrete image codes (run 1 only) | Development |
| Apertus v1.5 8B and 70B via the Hack Apertus API | as served on 27 Nov 2026 | Zero-shot baselines | Development only |
| Claude (Anthropic) | Claude Opus 5.5 in Claude Code [TBD: confirm other versions] | Coding assistant | Development only |
| Gemini (Google) | [TBD: Gemini version] | Code review | Development only |

No closed model or proprietary API runs at runtime. No helper produces a class label.

### 7.6 Resources

| Item | Value |
|---|---|
| End to end, run 2A, one H200 | **16 img/s**, including SigLIP preprocessing and both TTA views |
| End to end, one L40S | [TBD: L40S end-to-end img/s, dry run] |
| Final set (5,292 images) | ≈ 5.5 min at 16 img/s on an H200; [TBD: measured minutes] |
| Inference peak memory | [TBD: inference peak memory] |
| VQ encoder (run 1 path only) | 13.5 img/s on an L40S in strict fp32; 0.89 s/img on a T4 |
| Training | [TBD: examples × epochs × s per example, GPU hours] on an H200; smoke test 0.77 s/example, peak 19.6 GB on an L40S (VQ path) |

**Cost formula.** Cost per 100,000 images = 27.8 × GPU $/h ÷ img/s.

| Setup | $/h | img/s | Cost per 100k images |
|---|---|---|---|
| Galaxus Qwen 3.5 9B, vLLM, L40S (hosts' figure) | 1.80 | ~25 | ≈ $2.0 |
| Ours, run 2A, H200 | $5.00 (HF Jobs list price) | 16 | about $8.70 |
| Ours, L40S | 1.80 | [TBD: L40S img/s] | 50.0 ÷ [TBD: L40S img/s] |

Training cost: [TBD: GPU hours × $/h], once.

### 7.7 Commit and weights

- **Commit of the final submission:** [TBD: final commit].
- **Weights:** Apertus v1.5 8B unchanged at `1519de0`. Our LoRA adapter(s), `heads.pt`, `visual_projector.pt` and
  `run_config.json` at [TBD: Hugging Face repo], revision [TBD: revision].

### 7.8 Optional: label errors

`src/label_errors.py` flags suspected train label errors in two ways: confident learning on out-of-fold
probabilities, and product-consistency checks (for example one product with two different human text languages,
or near-duplicate images with conflicting labels). Front/back conflicts are checked by eye before they go on the
list, because image hashes cannot tell a garment's front from its back. We sent [TBD: n] suspected errors to the hosts
as a csv. The csv is not committed.

## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All HackApertus projects are open-sourced.

## References

- Hack Apertus x Galaxus challenge description and FAQ (this repository); Galaxus reference notebook
  `reference/finetune_qwen35_reference.ipynb`.
- Apertus v1.5 8B: https://huggingface.co/swiss-ai/Apertus-v1.5-8B · technical report:
  https://huggingface.co/papers/2610.15542 · swiss-ai transformers fork `3797303`: https://github.com/swiss-ai/transformers
- SigLIP2: https://huggingface.co/google/siglip2-so400m-patch16-512
- Orient Anything (ICML 2025): https://arxiv.org/abs/2412.18605 · weights: https://huggingface.co/Viglong/Orient-Anything
- MMVP / Eyes Wide Shut: https://arxiv.org/abs/2401.06209 · Cambrian-1: https://arxiv.org/abs/2406.16860
- Frame averaging (Puny et al., ICLR 2022): https://arxiv.org/abs/2110.03336
- Our notes: `docs/proposals/error_analysis.md`, `perspective.md`, `accuracy.md`, `speed.md`, `techniques.md`
