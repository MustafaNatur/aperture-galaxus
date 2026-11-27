# AGENTS.md: context for agents working on this repo

Team **aperture** (Roman Zhuzhgov, leader; Krishna Patidar; Mustafa Natur) at «Hack Apertus» Zurich, 27–28 Nov 2026,
working on the **Digitec Galaxus** challenge. Read this file first. The binding sources are
[challenge_description.md](challenge_description.md), [FAQ.md](FAQ.md) and the Kaggle rules; this file summarises them
and adds what the Galaxus hosts said in the workshop on Fri 27 Nov.

## 1. The task in one paragraph

Classify every Galaxus product image along **6 dimensions (41 classes)** with a method in which **Apertus v1.5 (8B or
70B) performs the classification**. It must match or beat Galaxus's finetuned Qwen 3.5 9B (**0.917 mean macro F1** on
dev), be fast and cheap enough for more than 100,000 images a day, and be deployable on-premises, air-gapped or in a
sovereign Swiss cloud. Apertus v1.5 is multimodal (`image-text-to-text` on Hugging Face), so it can take the image
directly.

## 2. Hard rules (breaking these disqualifies)

- **Never commit competition data**: no images, CSV files, labels, predictions, the passphrase or the label-error list.
  `.gitignore` covers the usual files; check `git status` before every commit. This repo is **public**.
- **At runtime**, only Apertus v1.5 plus open-weights supporting models (image encoder, embeddings, OCR). No closed
  models or proprietary APIs at runtime. Another model must not do the classification itself.
- **During development** anything goes: Gemini, Claude, GPT, coding assistants, pseudo-labels on dev images.
- **No hand-labelling** of dev or final images. Train labels may be cleaned by hand.
- **No lookups** of products in the Galaxus shop and no reverse image search.
- **Final images are inference-only**: no training, tuning or pseudo-labelling on them.
- **Reproducibility**: the technical report names the commit and the weights revision. Weights are published, for
  example on Hugging Face, by Sat 14:30. Galaxus may rerun the code; a score that doesn't reproduce can be
  disqualified.
- **Credentials**: use the env vars `LLM_NAME`, `LLM_BASE_URL` and `LLM_API_KEY` (README). Never hard-code keys.

## 3. Links and sources

| What | Where |
|---|---|
| This team repo | https://github.com/MustafaNatur/aperture-galaxus (remote `origin`) |
| Organisers' template repo (pull updates) | https://github.com/HackApertus/zurich-galaxus (remote `upstream`) |
| Challenge spec | [challenge_description.md](challenge_description.md) |
| FAQ | [FAQ.md](FAQ.md) |
| Technical report template (section 7 is Galaxus-specific) | [technical_report.md](technical_report.md) |
| Reference notebook: Qwen 3.5 9B LoRA finetune and vLLM inference | [reference/finetune_qwen35_reference.ipynb](reference/finetune_qwen35_reference.ipynb) |
| Kaggle competition (private; every member joins with their own account) | https://www.kaggle.com/competitions/hackapertus-galaxus |
| Kaggle data: train/dev CSVs, images, `labeling_guideline.md`/`.pdf`, `metric.py`, `sample_submission.csv`, `final_encrypted.bin` | https://www.kaggle.com/competitions/hackapertus-galaxus/data |
| Kaggle leaderboard / rules / discussion | `.../leaderboard`, `.../rules`, `.../discussion` under the competition URL |
| Apertus v1.5 8B (gated: accept the terms) | https://huggingface.co/swiss-ai/Apertus-v1.5-8B |
| Apertus v1.5 70B (gated) | https://huggingface.co/swiss-ai/Apertus-v1.5-70B |
| Apertus v1.5 technical report | https://huggingface.co/papers/2610.15542 |
| Apertus fine-tuning recipes, docs and awesome list | https://www.apertus-ai.org/ · https://github.com/rnckp/awesome-apertus |
| Hack Apertus inference API (CSCS via Keera; personal code in sprintd → Perks) | https://gateway.keera.ch/api/v1 |
| Resources & Tools (GPUs, API, credits) | https://hackapertus.notion.site/zurich-resources-tools |
| Model and infrastructure requirements | https://hackapertus.notion.site/zurich-challenges-model-requirements |
| Getting Started Guide | https://hackapertus.notion.site/getting-started-guide-zurich |
| sprintd event (team, perks, project submission) | https://app.sprintd.org/events/hack-apertus-zurich |
| Discord: Galaxus channel (questions; passphrase Sat 13:00) | https://discord.com/channels/1496448433265840189/1571835082312916992 |
| Discord: Zurich channel (agenda, announcements) | https://discord.com/channels/1496448433265840189/1517824388559540306 |
| Hack Apertus T&C (section 6: open source) | https://hackapertus.ch/terms-and-conditions |

## 4. Dimensions and classes

| Dimension | Classes |
|---|---|
| subject | full_product, detail_closeup, accessories, packaging, package_and_product, multipack_trade_unit, delivery_scope, product_grouping, multiview, energy_label, infographic, logo, placeholder |
| background | white, color, scene_lifestyle |
| perspective | front_head_on, front_angle_left, front_angle_right, back_head_on, back_angle_left, back_angle_right, left_side, right_side, top_down, bottom_up |
| individuals | individual_present, none |
| text_classification (the "overlay") | certification_seal, technical_specs, promotional_text, nutritional_info, other, none |
| text_language | German, English, French, Italian, Dutch, other, none |

The exact definitions are in `labeling_guideline.md` in the Kaggle data. Read it before designing prompts or label
cleaning. `none` is lowercase and is a real class.

**Scored cells**: only human labels, and only where a dimension makes sense. For example, a logo, placeholder or
energy_label subject scores only subject and text_language. `train.csv` has `<dim>_source` (human/model) and
`<dim>_relevant` columns. About 1/5 of train cells are unchecked model prelabels, mostly in unscored cells.

## 5. Scoring and assessment

- **Leaderboard**: macro F1 per dimension, averaged over 6. Rare classes count as much as frequent ones, and
  predicting a class that never occurs costs you. Public board = dev images; private board = final images.
- **Galaxus baselines on dev**, macro F1:

  | Model | Overall | subject | background | perspective | individuals | text_class | text_lang |
  |---|---|---|---|---|---|---|---|
  | Qwen 3.5 9B finetuned | **0.917** | 0.912 | 0.955 | **0.866** | 0.989 | 0.897 | 0.884 |
  | Gemini 4 Argon zero-shot | 0.834 | 0.841 | 0.839 | 0.773 | 0.989 | 0.730 | 0.835 |
  | Gemini 3.8 Flash zero-shot | 0.806 | 0.812 | 0.816 | 0.667 | 0.990 | 0.680 | 0.873 |

- **Assessment weights**:

  | Criterion | Weight | How it's judged |
  |---|---|---|
  | Performance on final images | ~30% | In groups: better than Qwen / between Flash and Qwen / below Flash |
  | Innovation | 20% | Beyond "train longer" or a plain finetune |
  | Speed and resources | 20% | Images/s, memory, cost per 100k images |
  | Insights | 15% | Ablations: what helped, what didn't |
  | Code quality and practicality | 15% | Repo quality, ease of adoption |

  Weighted F1 and per-dimension scores also count, since frequent classes dominate the shop.
- **Bonus**: very good **perspective** scores, and a CSV of suspected train label errors (`image_id, dimension, label,
  suggested_label`) sent by Discord DM to the Galaxus hosts by Sat 14:30. **Never commit it.**

## 6. Timeline (CET)

| When | What |
|---|---|
| Fri 27 Nov, now | Join Kaggle, form the Kaggle team **aperture** before the first submission, download the data (~5.8 GB), check the SHA-256 of `final_encrypted.bin` and that `7zz x final_encrypted.bin` asks for a passphrase |
| During the hack | Up to 20 dev submissions per **UTC** day (Sat starts at 01:00 CET); keep some for Sat 13:00–14:30 |
| Sat 28 Nov, 13:00 | Passphrase posted in Discord and Kaggle Discussion; 5,292 final images unlock |
| Sat 13:00–14:15 | Run inference (need at least 2 img/s; ~45 min at that rate), upload, and **select** it as the final submission |
| Sat 14:30 | Deadline: Kaggle final submission and sprintd project (public repo, ≤2 min demo video, ≤10-slide deck, technical report PDF `aperture_Report.pdf` ≤6 pages, published weights) |
| Sat 15:00 | Pitch: 7 min + 2 min Q&A. Top 2 of this challenge go to the Zurich finals at 18:30 |

Before 13:00 Sat, keep the final rows of a submission identical to `sample_submission.csv`. Dry-run the full pipeline
on dev before 13:00.

## 7. Workshop notes (Galaxus deep dive, Fri 27 Nov)

These are from a recording transcript. Speech-to-text garbled a few numbers; where it conflicts with the written spec,
the spec wins.

**Data**
- 22k labelled images, 14k products, ~1,600 product types (2,500 in the shop), 41 classes.
- Train has ~11k images of ~7k products. Dev images come without labels; the final set is ~5k images.
- Labels were made by Gemini/OpenAI pre-labelling plus review by business staff. On **perspective**, annotators
  disagreed on ~25% of images at first and ~12% after the guideline was improved, so the labels are noisy and
  label-error hunting is worthwhile.
- Classes are heavily imbalanced: mostly full_product, front_head_on, white, none. Oversampling is allowed, but
  weighted F1 is also looked at.
- The download broke on the venue Wi-Fi. The hosts have the dataset on a USB stick ("Boris"); ask in Discord.

**Label semantics**
- **Perspective is camera-centric.** Decide where the product's "front" is, then where it points as seen from the
  camera. Hosts' "clock rule": lay a clock under the product; front pointing to ~7–8 o'clock = `front_angle_left`.
- Examples: the front of a coffee machine is where coffee comes out and the buttons are; a kettle's front is the spout,
  so spout pointing left = `left_side`; a mouse seen from above = `top_down`.
- People printed on packaging do **not** count as `individual_present`.
- `accessories` often needs the product context: a remote can be an accessory of a TV or the product itself. Use the
  CSV context (title, product type, brand, category, subcategory), but the method must still work when it's missing
  or poor.
- `multiview`: two views of the same product, for example a phone's front and back. `product_grouping`: the same
  product in different variants or sizes. `delivery_scope`: all parts in the box, usually shot from front and above.
- `background=color` is a non-white studio shot (black, grey). `scene_lifestyle` is a room, kitchen or outdoors.
- text_classification `other` covers small digital icons, pictograms and stickers. `promotional_text` is unwanted in
  the shop.
- text_language `other` covers Polish, Spanish, Turkish, Chinese and so on. They want to filter these out.

**What Galaxus tried and learned**
- Proprietary zero-shot (Gemini 3.1 Pro, OpenAI) was good but too expensive at scale. Cheaper Gemini Flash-Lite models
  were weak on perspective. Prompt tuning and few-shot prompting helped only a little.
- Out-of-the-box open models (Gemma 4 26B MoE, Qwen) were decent. CLIP and SigLIP zero-shot (image embedding plus text
  class prototypes) "worked but was way worse".
- **What worked**: a Qwen 3.5 9B finetune in bf16 with no quantisation, simple hyperparameters, 2 epochs. Training
  took about 3 h on an L40S; the notebook says 73 min on an H100.
- **Image size matters**: large images were too slow, and very small ones hurt text_language. They settled on
  **~512×512 px**.
- **Horizontal-flip augmentation helped**, swapping the left/right labels (front_angle_left ↔ front_angle_right,
  left_side ↔ right_side, back_angle_left ↔ back_angle_right). Be careful with images containing text, since flipping
  mirrors the text.
- After finetuning, the **prompt barely matters**, because the labels encode the rules.
- Their remaining Qwen errors are mostly left/right confusions and back_angle_left vs back_angle_right.
- **Serving**: vLLM with **prefix caching**, a short system prompt and **JSON-schema-constrained output**. That gives
  **~25 img/s on one L40S** (~2.1M images a day) and **~108 img/s on 8 GPUs**. About 10 min for 5k images.

**Hints from the hosts on what to explore**
- The 8B model is probably the practical choice; the hosts expect 70B to be too slow.
- Ideas they named: pseudo-labels, loss on human labels only versus all labels, class (re)sampling, synthetic images
  (for example Blender renders) for weak classes, and better open image encoders.
- Galaxus never tried finetuning Apertus, so it's open ground. The easiest path is a LoRA finetune of Apertus 8B, but
  innovation is scored, so go beyond a plain finetune.
- Judging details: the top 2 solutions are checked in the 2–3 days after the event.

## 8. Compute

- Hugging Face: $10 coupon per member (sprintd → Perks), plus up to $20 per team via the Hack Apertus HF organisation
  (the team lead joins). An L40S costs about $1.80/h.
- Kaggle notebooks: 30 GPU hours per week per account.
- External GPUs such as RunPod are allowed (at your own cost).
- Hack Apertus inference API (Keera gateway): `apertus-v1-5-8b` and `apertus-v1-5-70b` support tool calls; the
  `-thinking` variants don't. Whether it accepts images and how high its rate limit is: **unconfirmed, ask on Discord**.

## 9. Open questions (ask the Galaxus hosts on Discord)

1. Does the Keera API accept images for Apertus v1.5, and can it sustain ≥2 img/s on Saturday?
2. Does vLLM support the `apertus1p5` architecture with images, or is there a recommended serving stack?
3. Does a hybrid count as "Apertus classifies"? For example, small heads on open image-encoder features for easy
   dimensions, with Apertus for the rest.
4. May we finetune the vision tower of Apertus, or only the language model with LoRA?
5. On what hardware are speed and cost compared? Is API use counted differently from self-hosting?
6. Do the final images carry the same product context as dev?
7. Is publishing only the LoRA adapter on Hugging Face enough for the weights requirement?

## 10. Working conventions for agents

- Code goes in `src/`. Keep the template layout; don't rename or move the existing files.
- Put competition data in `data/`, outside git (check `.gitignore` covers it). Never print labels or images into
  committed files, logs or notebooks with outputs.
- Validate locally with `metric.py` on a holdout **split by `product_id`**, not by image.
- Pin dependencies and seeds; record every ablation (setting → per-dimension macro F1, images/s) for the report.
- Submission CSV: one row per dev **and** final image, exact class names, no empty cells.
- Commit messages: plain, with no AI attribution lines.
