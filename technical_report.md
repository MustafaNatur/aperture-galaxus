# Technical report — aperture-galaxus, aperture

A deeper write-up than the README: what we built, how it works, and what the numbers say.

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus: product image classification
- **Event:** On-site Zurich
- **Team:** aperture — Roman Zhuzhgov, Krishna Patidar, Mustafa Natur
- **Demo:** `[link to video]`

> Values in square brackets, such as [holdout macro-F1], are not measured yet. Every other number in this report
> was measured on the frozen holdout or on the named hardware.

## 1. Summary

Galaxus labels every product image along six dimensions (41 classes) with a finetuned Qwen 3.5 9B. We replace it
with Apertus v1.5 8B used as a one-pass classifier. Each image is turned once into Apertus's own discrete image
tokens. Apertus then reads the task prompt, the image tokens and the product context in a single forward pass. Six
small linear heads read its final hidden states and score all 41 classes at once. There is no text generation and
no JSON parsing. The heads start from Apertus's own output layer (`lm_head`) rows for the class names, so training
starts from Apertus scoring the class names with its own vocabulary. We adapt the language model with LoRA (r=16)
on human labels only. Prompting alone is at chance: zero-shot Apertus scores 0.227 mean macro-F1 against a
0.220 random-feature floor. Our trained method scores [holdout macro-F1] on a frozen product-level holdout and
[Kaggle public score] on the public leaderboard, at [end-to-end img/s] on one [GPU type].

## 2. Architecture

Data flow at runtime (`src/predict.py`):

```
image file ──► RGB, transparency composited onto white, ~384×384 px area, aspect ratio kept   (common.py)
           ──► Apertus vision tokenizer (EMU3.5-style VQ, fp32, 16 px per token)              (imagetokens.py)
           ──► ~576 discrete image codes ──► Apertus vocabulary ids (code + image_token_offset)
system prompt + product context (title, brand, type, category) ──► Apertus text tokenizer ──┐
                                                                                            ▼
token ids ──► Apertus 8B language model + LoRA adapter, bf16, ONE forward pass, no generation (train_lora.py)
          ──► final hidden states: [last token ; masked mean over the sequence]
          ──► 6 linear heads (one per dimension) ──► softmax ──► + per-class bias ──► argmax
          ──► one class per dimension ──► jsonl ──► submission csv, validated                  (submit.py)
```

Where each part runs:

| Part | Development | Runtime (deployment) |
|---|---|---|
| Image tokens | Encoded once per image on free Kaggle T4s (`kernels/tokens_a`, `tokens_b`, `tokens_mirror`) and cached as int32 shards | Encoded on the same GPU as the language model, once per image |
| LoRA training | Hugging Face Jobs GPU (L40S in the smoke test), `jobs/lora/job.py` | — |
| Inference | Hugging Face Jobs GPU | One GPU with native bf16, `src/predict.py` |
| Bias calibration | Local CPU, `src/calibrate.py` | Biases are a stored file, `biases.json` |

Training and inference read the cached token ids, so the vision tokenizer leaves the training loop. Every epoch,
ablation and prediction pass runs only the language model. The cached ids are the exact input the model builds
internally (Section 7.4, finding 4).

### Target architecture (mandatory)

The method is deployable in all three architectures: **a) on-premise**, **b) air-gapped** and **c) sovereign Swiss
cloud**. It meets the constraint as follows:

- **Open weights only.** At runtime it uses only Apertus v1.5 8B (official revision `1519de0`), our LoRA adapter,
  six small heads (`heads.pt`) and a bias file (`biases.json`). Apertus's vision tokenizer is part of the same
  checkpoint. No other model runs.
- **One GPU.** The whole pipeline runs on one GPU with native bf16. Training peaked at 19.6 GB on an L40S;
  inference memory is [inference peak GB].
- **No network at runtime.** `predict.py` reads a local model directory and local files. It calls no external API.

External dependencies, split by phase:

| Phase | Dependency | Needed at runtime? |
|---|---|---|
| Build | Kaggle API (competition data), Hugging Face Hub (Apertus weights; publishing our adapter), GitHub (swiss-ai transformers fork), PyPI | No: mirror the weights, adapter and Python wheels inside the network once |
| Build | Hugging Face Jobs and Kaggle notebooks (GPUs for training and token encoding) | No |
| Development only | Hack Apertus inference API (zero-shot baseline), coding assistants (Section 7.5) | No |
| Runtime | Python environment with the swiss-ai transformers fork, PyTorch, PEFT; local weights | Local files only |

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-8B`, revision `1519de0ae7f3d114879291810a58259966f64c99`.
- **How it is used:** fine-tuning (LoRA plus classification heads), inference, and evaluation (zero-shot baseline).
- **Where it runs:** local weights on one GPU. The Hack Apertus API ran only the zero-shot baseline.

**Classifier.** One forward pass per image reads `[system prompt, image tokens, product context]`. The system prompt
is one line: "Classify this product image along six dimensions." The product context gives the title, brand,
product type, category and subcategory. We call the Apertus transformer backbone directly, without `lm_head`, so no
131k-vocabulary projection is computed per token. We pool two vectors from the final layer: the hidden state of the
last prompt token and the masked mean over the sequence. Their concatenation feeds six linear heads, one per
dimension.

**Heads start from Apertus's own vocabulary.** For each class we tokenise its name (for example " full product") and
average the `lm_head` rows of those tokens. These rows become the last-token half of the head. The mean-state half
and the bias start at zero. Before any training, the head therefore gives the score Apertus's output layer assigns
to each class name at the last position. Training refines a classifier Apertus already holds; it does not start a
new one from random weights.

**Adapter.** LoRA r=16, alpha 16, dropout 0, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj` and `down_proj`
of the language model. The vision tokenizer stays frozen.

**Training recipe** (`src/train_lora.py`):

| Setting | Value |
|---|---|
| Targets | Human labels only; model prelabels are never used as targets |
| Loss | Cross entropy per dimension on labelled cells, averaged over the dimensions present in the batch |
| Rare classes | Repeats as in the organisers' recipe: up to 3 copies, target 200 examples per class |
| Augmentation | Horizontal mirror with left/right perspective swaps, only for images with no text overlay and no text language |
| Optimiser | AdamW, weight decay 0.01; learning rate 1e-4 (LoRA) and 1e-3 (heads); 5% warm-up, cosine decay |
| Batch | 4 per step, 4 accumulation steps (16 per update); batches grouped by sequence length |
| Precision | bf16 autocast; gradient clipping at 1.0; gradient checkpointing |
| Epochs, image size, seed | 2 (default), 384 px area, seed 3407 |

**Calibration.** Macro-F1 rewards rare classes. We fit one additive log-bias per class that maximises macro-F1
(`src/calibrate.py`). We fit it on the holdout and report the gain **2-fold cross-fitted by product**: the biases
are fitted on one half and scored on the other, so the reported gain is never measured on the rows it was fitted on.
The biases used for dev and final are fitted on the whole holdout.

**Serving stack.** Plain PyTorch with the swiss-ai transformers fork (commit `3797303`), bf16, batches of 16 sorted
by length. No quantisation: on a T4 it made Apertus slower, not faster (Section 7.4). No vLLM.

## 4. Data

- **Source:** the Kaggle competition data of Hack Apertus x Galaxus (train, dev and final images, product context,
  labels, `labeling_guideline.md`, `metric.py`). It is private to the hackathon, under the Kaggle competition rules.
  We use no other data and no pseudo-labels.
- **Labels used:** human labels from `train.csv` only. Prelabels with source `model` are ignored as targets.
- **Holdout:** a frozen product-level holdout of 600 images from 378 products, cut from `train.csv` with seed 3407.
  Its product list is written once and hashed; every score carries the hash `96b1a7d62230bd00`.
- **Dev and final images:** inference only. They are never labelled by hand and never used for training or tuning.
- **Kept out of the repository:** no images, csv files, labels, predictions or token shards are committed
  (`.gitignore` covers `data/`, `*.csv`, `*.jsonl` and image files). Token shards live in private Kaggle outputs.
  We delete the data after the event, as the rules require.
- **Personal information:** some images show real people (the `individuals` dimension). We process them only for
  this task and never publish them. No data comes from our own human subjects.

## 5. Limitations

- **Image size.** We use a 384 px area (about 576 image tokens), smaller than the ~512 px of the Qwen recipe. Galaxus
  found that very small images hurt `text_language`. We did not measure 512 px (about 1,024 tokens). [512 px result]
- **Encoding cost at runtime.** Token caching speeds up training and ablations. At runtime each new image still needs
  one encode. On a T4 it takes 0.89 s per image. On the deployment GPU it is [encode img/s on L40S].
- **Hardware floor.** fp16 overflows from layer 3, so the model needs native bf16 (Section 7.4). T4-class GPUs are
  not usable at 2 img/s.
- **Library pin.** The released transformers 5.24 loads Apertus 1.5 without the vision tokenizer weights. We depend
  on the swiss-ai fork at commit `3797303`. Some other dependencies are pinned only by a lower bound
  (`torch>=2.6`, `peft>=0.15`).
- **Small calibration set.** The biases are fitted on 600 holdout images. Rare classes have few examples, so the
  biases are noisy. Cross-fitting keeps the estimate honest but does not remove the noise.
- **Perspective label noise.** Galaxus reports about 12% annotator disagreement on perspective. Mirroring is
  restricted to text-free images, so images with text never get the mirror augmentation.
- **Missing product context.** We always train with context. We did not test how the method degrades when context is
  missing or poor. [no-context result]
- **Not tried:** Apertus v1.5 70B, test-time mirror averaging (mirrored holdout and dev tokens are encoded by
  `kernels/tokens_mirror`, but the averaging is not implemented), prelabels as extra targets.
- **Zero-shot comparison** used 200 holdout images, not all 600.

## 6. Reproducibility

- **Hardware:** Kaggle T4 x2 for image-token encoding and measurements. A Hugging Face Jobs [GPU type, VRAM] for
  training and inference. Calibration and submission building on a CPU.
- **Software:** PEP 723 script headers in `jobs/*/header.py` list the dependencies, including
  `transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4`.
- **Seeds:** 3407 for the holdout split, Python and PyTorch.
- **Split check:** every job asserts `split_hash() == "96b1a7d62230bd00"`.
- **Weights:** `swiss-ai/Apertus-v1.5-8B` at `1519de0`. On Kaggle without secrets we used the public mirror
  `cpral/Apertus-V1.5-8B-ungated` at `edf1139`. Its 21 weight, config and tokenizer files are sha256/blob-identical
  to the official revision. With `HF_TOKEN` set, the code loads the official repo.
- **Commit:** [final commit].

Steps (set `GALAXUS_DATA` to the unzipped Kaggle folder):

1. **Encode image tokens** on Kaggle: `python kernels/build.py kernels/tokens_a common features imagetokens`, then
   `kaggle kernels push -p kernels/tokens_a`. Repeat for `tokens_b` (rest of train and mirrored train) and
   `tokens_mirror`. Each kernel first checks on 3 images that its tokens equal the model's own `get_image_tokens`.
2. **Train** on Hugging Face Jobs: `jobs/lora/job.py` is a self-contained script (header + `src/` modules + body). It
   downloads the data and the token shards (`TOKENS_KERNEL`, comma-separated kernel ids), trains, scores the
   holdout, predicts dev and uploads the run (`adapter/`, `heads.pt`, `*_probs.npz`). Settings come from
   environment variables (`EPOCHS`, `IMAGE_SIZE`, `LORA_R`, `BATCH`, `ACCUM`, `LR_LORA`, `LR_HEAD`, `LIMIT`).
   Launch command: [HF Jobs command and flavor].
3. **Calibrate:** `python src/calibrate.py --run <run dir>` prints raw and cross-fitted scores and writes
   `biases.json`.
4. **Predict final:** `python src/predict.py --model-dir <Apertus dir> --csv <final.csv> --run <run dir> --out <dir>`.
   It prints images per second for encoding, for the forward pass, and end to end.
5. **Submit:** `python src/submit.py --dev <dev.jsonl> --final <final.jsonl> --out submission.csv`. It validates ids,
   order and class names as Kaggle does.

## 7. Galaxus challenge: results and resources

### 7.1 Kaggle

- **Team:** aperture.
- **Selected submission, public score (dev):** [Kaggle public score].

### 7.2 Evaluation protocol

- **Metric:** the organisers' `metric.py`, unchanged. Mean over six dimensions of the macro-F1; weighted F1 also
  reported.
- **Scored cells:** human labels in relevant cells only, as on Kaggle (`common.solution_frame`).
- **Split:** the frozen product-level holdout (600 images, 378 products, hash `96b1a7d62230bd00`). No product
  appears in both train and holdout.
- **Floor:** a random-feature control gives the chance level of this metric on this holdout.
- **Honesty rules:** biases are reported 2-fold cross-fitted. Hyperparameters are not tuned on dev. Final images
  are inference only.

### 7.3 Per-dimension results

Macro-F1 on the frozen holdout. [F1] marks a value not measured yet.

| Method | Images | subject | background | perspective | individuals | text_class. | text_lang. | **Mean** | Weighted F1 |
|---|---|---|---|---|---|---|---|---|---|
| Random-feature control (chance floor) | 600 | [F1] | [F1] | [F1] | [F1] | [F1] | [F1] | **0.220** | [F1] |
| Zero-shot Apertus 8B via API, guideline in prompt, JSON schema | 200 | [F1] | [F1] | [F1] | [F1] | [F1] | [F1] | **0.227** | [F1] |
| Frozen Apertus features + linear heads (`heads.py`) | 600 | [F1] | [F1] | [F1] | [F1] | [F1] | [F1] | **[F1]** | [F1] |
| LoRA r=16 + heads, raw argmax | 600 | [F1] | [F1] | [F1] | [F1] | [F1] | [F1] | **[holdout macro-F1]** | [F1] |
| LoRA r=16 + heads + biases, 2-fold cross-fitted | 600 | [F1] | [F1] | [F1] | [F1] | [F1] | [F1] | **[F1]** | [F1] |
| Selected submission on Kaggle dev (public) | dev | — | — | — | — | — | — | **[Kaggle public score]** | — |

For context, the Galaxus baselines on **dev** (not our holdout, so not directly comparable): finetuned Qwen 3.5 9B
0.917, Gemini 4 Argon zero-shot 0.834, Gemini 3.8 Flash zero-shot 0.806.

**Ablations**, one change at a time against the main LoRA run, all on the same holdout:

| Change | How | Mean macro-F1 | Δ vs main | Perspective F1 |
|---|---|---|---|---|
| Main run (as in Section 3) | `jobs/lora` | [F1] | — | [F1] |
| Without biases (raw argmax) | `calibrate.py` prints both | [F1] | [Δ] | [F1] |
| Frozen backbone, heads only (no LoRA) | `FROZEN_FEATS=1`, then `heads.py` | [F1] | [Δ] | [F1] |
| Without mirror augmentation | leave out the `trainmirror` token shards | [F1] | [Δ] | [F1] |
| Without rare-class repeats | needs a flag (not in the code yet) | [F1] | [Δ] | [F1] |
| Heads from zero instead of `lm_head` rows | needs a flag (not in the code yet) | [F1] | [Δ] | [F1] |

### 7.4 What mattered

These findings are measured. The first three will save other Apertus 1.5 users hours.

1. **Prompting alone is at chance; training is needed.** Zero-shot Apertus 8B through the Hack Apertus API, with the
   full labeling guideline in the prompt and a JSON-schema answer, scores 0.227 on 200 holdout images. The
   random-feature floor is 0.220. Apertus answers `full_product / white / front_head_on / none` for nearly every
   image: the majority classes. Macro-F1 punishes this. A better prompt will not fix it.
2. **The released transformers 5.24 silently breaks Apertus 1.5 vision.** It loads the checkpoint with the vision
   tokenizer weights **missing**, because of a name mismatch: the checkpoint has `encoder.down.N.block.M`, the
   library expects `encoder.stages.N.layers.M.resnet`. The model then runs without its vision weights and gives NaN
   features. Loading does not fail. The swiss-ai fork named on the model card (commit `3797303`) loads with 0 missing,
   0 unexpected and 0 mismatched keys. Lesson: always print `output_loading_info`.
3. **fp16 overflows; T4s cannot reach 2 img/s.** Measured on Kaggle T4 x2, per image:

   | dtype | Correct? | 256 px | 384 px |
   |---|---|---|---|
   | fp16 | No: non-finite hidden states from layer 3 | 0.83 s | 1.66 s |
   | bf16 (emulated on T4) | Yes | 3.03 s | 5.62 s |
   | nf4 weights + fp32 compute, one T4 | Yes | 3.51 s | 5.98 s |
   | int8 weights + fp32 compute | Out of memory at 13.6 GB | — | — |

   The only fast dtype is wrong. The correct ones are 6–12 times too slow for 2 img/s. Quantisation does not help
   on this GPU. So we train and infer on Hugging Face Jobs GPUs with native bf16, and use the T4s only for the
   fp32 vision tokenizer.
4. **Apertus image tokens are discrete, so they can be cached.** Apertus 1.5 encodes an image into codes from an
   EMU3.5-style VQ tokenizer (fp32, 16 px per token, 576 tokens at 384 px). The codes are an argmax, so they are
   deterministic. We encode each image once and store its token ids. Our cached ids are byte-identical to the
   model's own `get_image_tokens`: 3 of 3 images, all 576 image tokens and all text tokens identical. Encoding ran
   for free on Kaggle T4s at 0.89 s per image. Training and every ablation then run only the language model.
5. **The training path fits on one GPU.** Smoke test on an L40S (64 images, image path with gradient checkpointing):
   0.77 s per training example, loss 1.90 → 1.51 at step 50, peak memory 19.6 GB.
6. **What helped the score:** [biggest gain]. **What did not help:** [no gain]. (Filled from the ablation table.)

### 7.5 Models

Every model used in development and at runtime:

| Model | Version | Role | Phase |
|---|---|---|---|
| Apertus v1.5 8B (`swiss-ai/Apertus-v1.5-8B`) | rev `1519de0`; LoRA adapter [adapter revision] | The classifier: language model with LoRA and six heads | Runtime and development |
| Apertus v1.5 vision tokenizer (part of the same checkpoint) | rev `1519de0`, frozen, fp32 | Turns images into discrete tokens | Runtime and development |
| Apertus v1.5 8B, public mirror `cpral/Apertus-V1.5-8B-ungated` | rev `edf1139`, files sha256-identical to `1519de0` | Same weights, loaded on Kaggle without secrets | Development |
| Apertus v1.5 8B via the Hack Apertus API (`apertus-v1-5-8b`) | as served on [date] | Zero-shot baseline | Development only |
| Claude (Anthropic) | Claude Opus 5.5 in Claude Code [confirm other versions] | Coding assistant | Development only |
| Gemini (Google) | [Gemini version] | Code review | Development only |
| [speech-to-text model] | [version] | Transcript of the Galaxus workshop (AGENTS.md notes) | Development only |

No closed model or proprietary API runs at runtime. No other model produces labels or pseudo-labels.

### 7.6 Resources

| Item | Value |
|---|---|
| Runtime GPU | [GPU type], [VRAM] GB |
| Inference batch size | 16, sorted by sequence length |
| Inference peak memory | [inference peak GB] |
| Encode speed (vision tokenizer) | 0.89 s/img on a T4 (fp32); [encode img/s] on [GPU type] |
| Forward speed (language model + heads) | [forward img/s] |
| End-to-end speed, one GPU | [end-to-end img/s] |
| Training | [examples per epoch] examples × [epochs] epochs × [s per example] s on [GPU type]; smoke test 0.77 s per example on an L40S |
| Final set (5,292 images) | [minutes] |

**Speed formula.** `predict.py` encodes first, then runs the language model. On one GPU the end-to-end rate is
`1 ÷ (1 ÷ encode img/s + 1 ÷ forward img/s)`.

**Cost formula.** Cost per 100,000 images = GPU $/h × 100,000 ÷ (3,600 × img/s) = 27.8 × GPU $/h ÷ img/s.
GPU hours per day for 100,000 images = 27.8 ÷ img/s.

| GPU | $/h | img/s | GPU h per 100k images | Cost per 100k images |
|---|---|---|---|---|
| L40S (Hugging Face) | 1.80 (FAQ) | [end-to-end img/s] | 27.8 ÷ [img/s] | $50.0 ÷ [img/s] = [$] |

Training cost: [GPU hours] × [$/h] = [$], once.

### 7.7 Commit and weights

- **Commit of the final submission:** [final commit].
- **Weights:** Apertus v1.5 8B, unchanged, at `swiss-ai/Apertus-v1.5-8B` rev `1519de0`. Our LoRA adapter, `heads.pt`
  and `biases.json` at [Hugging Face repo], revision [revision].

### 7.8 Optional: label errors

`kernels/dups` finds exact and near-duplicate train images whose human labels disagree. We sent [n] suspected label
errors to the hosts as a csv. The csv is not committed.


## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All HackApertus projects are open-sourced.

## References

- Hack Apertus x Galaxus challenge description and FAQ (this repository).
- Apertus v1.5 8B model card: https://huggingface.co/swiss-ai/Apertus-v1.5-8B
- Apertus v1.5 technical report: https://huggingface.co/papers/2610.15542
- swiss-ai transformers fork, commit `3797303`: https://github.com/swiss-ai/transformers
- Galaxus reference notebook: `reference/finetune_qwen35_reference.ipynb`
