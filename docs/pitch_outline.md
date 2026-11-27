# Pitch outline — aperture, Hack Apertus x Galaxus

Two versions from one deck of at most 10 slides:

- **Partner pitch:** 7 minutes plus 2 minutes of questions, Sat 28 Nov, 15:00. Audience: the Galaxus hosts.
- **Finals:** 5 minutes, Sat 18:30, if we are in the top 2. Audience: a mixed jury. Fewer numbers, same story.

Values in square brackets are not measured yet. Fill them from technical_report.md before 14:30. Never say a
number on stage that is not in the report.

## What the Galaxus jury scores, and where each slide earns it

| Part | Weight | Our claim | Slides |
|---|---|---|---|
| Performance | ~30% | [holdout macro-F1], [Kaggle public score]; per dimension incl. perspective | 6 |
| Innovation | 20% | Apertus's own vocabulary is the classifier; one pass; cached image tokens | 3, 4 |
| Speed and resources | 20% | One forward pass, no generation; one GPU; [img/s]; [$ per 100k] | 5 |
| Insights | 15% | Prompting is at chance; the transformers 5.24 trap; the T4/fp16 trap | 2, 7 |
| Code quality | 15% | Frozen hashed split, honest cross-fitted calibration, one-command predict and submit | 8 |

Lead with innovation and speed: those are claims we hold now. Performance comes in the middle, stated plainly.

## Speakers (suggestion)

Three voices, clean hand-overs, one owner per slide:

- **Speaker A:** slides 1–2 and 9 (problem, finding, close).
- **Speaker B:** slides 3–5 (method and speed).
- **Speaker C:** slides 6–8 (results, traps, adoption).

Assign names: A = [name], B = [name], C = [name].

## Slides — 7-minute partner version

### 1. Title and the one-line answer (0:00–0:30)

- "Apertus classifies your images in one forward pass, using its own vocabulary as the classifier."
- Team aperture. Apertus v1.5 8B. Open weights, one GPU, no external API at runtime.
- Visual: one product image, six labels next to it.

### 2. Prompting Apertus is not enough (0:30–1:15)

- Zero-shot Apertus 8B, full labeling guideline in the prompt, JSON-schema answer: **0.227** mean macro-F1.
- Random-feature floor: **0.220**. That is chance.
- It answers `full_product / white / front_head_on / none` for nearly every image.
- So: training is needed. The question is how to train it cheaply and fast.
- Visual: two bars, 0.220 and 0.227, with the Qwen baseline line at 0.917 (dev) for scale.

### 3. Apertus's own vocabulary is the classifier (1:15–2:15)

- One forward pass reads the prompt, the image tokens and the product context.
- Six linear heads read the final hidden states: last token plus sequence mean.
- Each head starts from Apertus's own `lm_head` rows for the class names. Step zero is Apertus scoring
  "full product", "white", "front head on" with its own vocabulary.
- LoRA r=16 then adapts the language model. Human labels only. Mirror augmentation with left/right swaps,
  only on images without text. Rare-class repeats as in your recipe.
- No text generation, no JSON, no parsing errors. All 41 classes in one pass.
- Visual: the data-flow diagram from technical_report.md, Section 2.

### 4. Encode each image once (2:15–3:00)

- Apertus 1.5 turns an image into discrete codes (VQ tokenizer, 16 px per token, 576 tokens at 384 px).
- The codes are deterministic, so we cache them once per image.
- Verified: byte-identical to the model's own `get_image_tokens` (3/3 images, all 576 image tokens and all text
  tokens).
- Encoding ran for free on Kaggle T4s (0.89 s per image). Training and every ablation then run only the language
  model.
- Visual: image → grid of token ids → "cached" box → language model.

### 5. Speed and cost (3:00–3:50)

- One forward pass per image, batched by length. No generation.
- Measured: [encode img/s], [forward img/s], [end-to-end img/s] on one [GPU type], peak [GB].
- Cost per 100,000 images = GPU $/h × 27.8 ÷ img/s. On an L40S at $1.80/h: **$50 ÷ img/s = [$]**.
- GPU hours per day for 100,000 images: [h].
- Final set: 5,292 images in [minutes] (the bar was 2 img/s).
- Training smoke test on an L40S: 0.77 s per example, peak 19.6 GB.
- Visual: one big number ([$ per 100k]) and a small table.

### 6. Results (3:50–4:50)

- Frozen product-level holdout, 600 images / 378 products, your `metric.py`.
- Table: floor 0.220 → zero-shot 0.227 → frozen heads [F1] → LoRA + heads [F1] → + calibration [F1].
- Kaggle public score: [Kaggle public score].
- Per dimension, with **perspective** called out: [perspective F1] (Qwen 9B on dev: 0.866).
- Calibration gain reported 2-fold cross-fitted: never measured on the rows it was fitted on.
- Biggest gain: [biggest gain]. No gain: [no gain].
- Visual: the per-dimension table, perspective row highlighted.

### 7. Two traps that cost us hours, so they won't cost you (4:50–5:50)

- **transformers 5.24:** loads Apertus 1.5 with the vision tokenizer weights missing (checkpoint
  `encoder.down.N.block.M` vs library `encoder.stages.N.layers.M.resnet`). NaN features, and loading does not fail.
  Fix: the swiss-ai fork from the model card, commit `3797303`: 0 missing, 0 unexpected, 0 mismatched keys.
- **T4 and fp16:** fp16 is fast (0.83–1.66 s per image) but wrong: non-finite hidden states from layer 3.
  bf16 on T4 is correct but slow (3.03–5.62 s). nf4 is no faster (3.51–5.98 s). int8 runs out of memory at 13.6 GB.
  Fix: a GPU with native bf16.
- Visual: the T4 table from the report, the fp16 row in red.

### 8. Ready to adopt (5:50–6:30)

- Runs on one GPU, open weights, no network at runtime: on-premise, air-gapped or Swiss cloud.
- `predict.py` in, csv out. `submit.py` validates the file like Kaggle does.
- Frozen hashed split, one prompt constant, pinned fork, seeds. Weights: [Hugging Face repo, revision].
- Label-error list sent to your team: [n] suspected errors.
- Visual: three commands on screen.

### 9. Close (6:30–7:00)

- "Apertus already knows the words for your classes. We taught it to say them in one pass."
- Three numbers: [holdout macro-F1], [img/s], [$ per 100k].
- What we would do next: [next step, e.g. 512 px or test-time mirror averaging, if not done].

### 10. Backup (not presented; for questions)

- Ablation table. Zero-shot details. Hardware and cost math. Model list (Apertus v1.5 8B at runtime; Claude as
  coding assistant and Gemini as code reviewer in development only).

## 5-minute finals version

Same deck, three cuts:

| Slide | Finals time | Change |
|---|---|---|
| 1 Title | 0:00–0:25 | Same |
| 2 Prompting is at chance | 0:25–0:55 | Two bars only |
| 3 Vocabulary as classifier | 0:55–1:55 | Same; this is the innovation |
| 4 Encode once | 1:55–2:30 | One sentence and the "byte-identical" proof |
| 5 Speed and cost | 2:30–3:15 | Only the big number: [$ per 100k] and [img/s] |
| 6 Results | 3:15–3:55 | Only the headline score and perspective |
| 7 Traps | 3:55–4:30 | One line each |
| 8 Adoption | — | Cut; one sentence goes into slide 9 |
| 9 Close | 4:30–5:00 | Add: "one GPU, open weights, no API at runtime" |

## Likely questions, short answers

- **Does Apertus do the classification?** Yes. Apertus reads the image and the text. The heads start as its own
  output layer rows for the class names. No other model runs.
- **Why not generate JSON like Qwen?** One pass scores all 41 classes. No decoding, no parsing errors, and
  macro-F1 biases can be applied to the scores.
- **Why 384 px and not 512?** Fewer image tokens (576), faster. 512 px is [measured or not tested].
- **Does it work without product context?** [measured or not tested].
- **Can we rerun it?** Commit [final commit], weights [repo, revision], split hash `96b1a7d62230bd00`.
- **Why not T4s or the API?** T4: see slide 7. API: zero-shot was at chance; we need our adapter.
