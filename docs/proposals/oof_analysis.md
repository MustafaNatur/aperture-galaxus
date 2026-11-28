# OOF error analysis: where the remaining macro-F1 is (3-fold, all 11,876 train images)

Source: `data/runs/oof_4b/holdout_probs_avg_tta.npz`. Predictions are the argmax, scored with `data/metric.py` on
scored cells only (human label and relevant). This reproduces `holdout_score.json` exactly (overall 0.8846).
"Dim pts" means the dimension's macro-F1 × 100. Overall pts are dim pts / 6. An "oracle" gain is what the score
would rise to if every error in a slice were fixed. It is an upper bound, not a forecast. The scripts are throwaway
and live outside the repo.

## TL;DR

1. **The gap is 3.25 overall pts** (0.8846 vs Qwen's 0.917 on dev). By dimension: text_classification −7.1 dim pts
   (1.18 overall), subject −4.1 (0.68), text_language −3.9 (0.65), perspective −3.3 (0.56), background −1.3 (0.21),
   individuals +0.1.
2. **A few rare classes account for most of the deficit.** certification_seal (60 cells, F1 0.53) costs 7.8
   text_classification pts on its own (1.31 overall), more than the whole text_classification gap to Qwen. Next come
   text_cls `other` (F1 0.71, 0.82 overall), text_language `other`/Italian/Dutch/French (combined oracle 13.5 dim
   pts, 2.2 overall), subject accessories (F1 0.61, 0.50 overall) and background color (F1 0.90, 0.57 overall).
3. **Perspective no longer has one dominant failure.** Mirror left/right swaps are now 24% of its errors (242 of
   1,022), down from 44% in run 2A. Elevation (top_down/bottom_up vs the rest) has 276, adjacent yaw 307 and
   front/back 197. Each error type is worth about 0.7 overall pts, and none is easy.
4. **Measurement and data size explain part of the gap.** The OOF models trained on 2/3 of train. A final model on
   all data should gain roughly +0.5 to +1.5 overall pts, a rough extrapolation (§5). Dev is 0.44× the size of train,
   so one dev score has an sd of about 0.55 overall pts (text dims about 2 pts each). That sd applies to Qwen's 0.917
   as well.
5. **Label noise is about 1 overall pt and cannot be recovered.** 517 confident wrong cells (p_max ≥ 0.9,
   p_label ≤ 0.05) carry an oracle of 2.4 overall pts. Of the 48 such cells the label audit already reviewed, 21
   (44%) were confirmed label errors. The same noise is in dev, so it hurts Qwen too and doesn't explain the gap.
6. **Four cheap post-hoc or OCR ideas don't help:**
   - Sibling pooling: best +0.13 dim pts, negative on most dimensions.
   - Ensembling the variants: avg/pooled/query give identical scores.
   - Calibration: about 0, as the brief already says.
   - Language ID on the EasyOCR text: 71% accurate where it decides, vs 94% for the model.

   The remaining gains need training changes, mostly more and synthetic data for the rare text classes.

## 1. Per-class results

The deficit is (1 − F1) / n_classes, the dim pts that class costs inside its dimension's macro mean. Rows are sorted
by deficit. Only classes with deficit ≥ 0.5 dim pts are shown; the rest of each dimension is below that.

### subject (0.871; 11,132 cells; accuracy 93.3%)

| class | n | P | R | F1 | FN | FP | deficit dim / overall |
|---|---|---|---|---|---|---|---|
| accessories | 205 | .71 | .54 | **.61** | 95 | 46 | 3.00 / 0.50 |
| product_grouping | 91 | .75 | .70 | .73 | 27 | 21 | 2.10 / 0.35 |
| multipack_trade_unit | 139 | .80 | .85 | .83 | 21 | 29 | 1.34 / 0.22 |
| multiview | 184 | .86 | .85 | .86 | 28 | 25 | 1.12 / 0.19 |
| package_and_product | 251 | .86 | .85 | .86 | 37 | 34 | 1.09 / 0.18 |
| packaging | 409 | .88 | .87 | .87 | 55 | 50 | 0.99 / 0.17 |
| delivery_scope | 479 | .90 | .87 | .88 | 61 | 49 | 0.89 / 0.15 |
| infographic | 1012 | .91 | .88 | .89 | 124 | 90 | 0.83 / 0.14 |
| detail_closeup | 820 | .92 | .88 | .90 | 101 | 63 | 0.79 / 0.13 |

full_product .96, logo .97, placeholder .98, energy_label .99.

Top confusions (true→pred):

| | | | |
|---|---|---|---|
| accessories→full_product 67 | infographic→full_product 66 | detail_closeup→full_product 61 | delivery_scope→full_product 40 |
| full_product→infographic 39 | packaging→full_product 29 | detail_closeup→infographic 26 | full_product→accessories 26 |

full_product absorbs most errors: it is predicted wrongly 314 times.

### background (0.943; 9,683 cells; accuracy 97.7%)

| class | n | P | R | F1 | deficit dim / overall |
|---|---|---|---|---|---|
| color | 946 | .91 | .88 | **.90** | 3.44 / 0.57 |
| scene_lifestyle | 729 | .97 | .92 | .94 | 1.94 / 0.32 |
| white | 8008 | .99 | .99 | .99 | 0.35 / 0.06 |

Confusions: color→white 95, white→color 45, scene→color 35, scene→white 24, color→scene 17.

### perspective (0.833; 7,552 cells; accuracy 86.5%)

| class | n | P | R | F1 | deficit dim / overall |
|---|---|---|---|---|---|
| right_side | 306 | .78 | .75 | .76 | 2.36 / 0.39 |
| back_angle_right | 211 | .84 | .74 | .79 | 2.14 / 0.36 |
| left_side | 372 | .85 | .74 | .79 | 2.09 / 0.35 |
| top_down | 614 | .83 | .78 | .81 | 1.92 / 0.32 |
| back_angle_left | 233 | .85 | .82 | .83 | 1.68 / 0.28 |
| front_angle_left | 1048 | .84 | .83 | .83 | 1.66 / 0.28 |
| front_angle_right | 977 | .83 | .84 | .84 | 1.61 / 0.27 |
| bottom_up | 224 | .87 | .84 | .85 | 1.48 / 0.25 |
| back_head_on | 895 | .91 | .90 | .91 | 0.94 / 0.16 |
| front_head_on | 2672 | .89 | .94 | .91 | 0.86 / 0.14 |

Top confusions:

| | | | |
|---|---|---|---|
| top_down→front_head_on 90 | FAR→FAL 85 | FAL→FAR 78 | FAL→front_head_on 60 |
| back_head_on→front_head_on 50 | front_head_on→top_down 50 | FAR→front_head_on 44 | left_side→right_side 42 |
| back_angle_right→FAR 32 | | | |

Error types, with the oracle gain if each type were fixed:

| type | errors | oracle dim / overall pts |
|---|---|---|
| adjacent yaw | 307 | +4.1 / +0.69 |
| elevation | 276 | +4.7 / +0.78 |
| mirror L/R swap | 242 | +4.2 / +0.70 |
| front↔back | 197 | +3.9 / +0.64 |

### individuals (0.990)

There are 23 errors in 9,689 cells (14 FN, 9 FP), and 39% of them are confident. This dimension is done.

### text_classification (0.826; 10,707 cells; accuracy 96.6%)

| class | n | P | R | F1 | FN | FP | deficit dim / overall |
|---|---|---|---|---|---|---|---|
| certification_seal | 60 | .64 | .45 | **.53** | 33 | 15 | **7.84 / 1.31** |
| other | 355 | .76 | .66 | **.71** | 120 | 76 | 4.90 / 0.82 |
| promotional_text | 392 | .87 | .90 | .88 | 40 | 52 | 1.93 / 0.32 |
| technical_specs | 448 | .93 | .86 | .89 | 63 | 30 | 1.80 / 0.30 |
| nutritional_info | 565 | .96 | .96 | .96 | 23 | 23 | 0.68 / 0.11 |

none: F1 .99.

- certification_seal misses go to none (19) and other (11).
- `other` misses go to none (90).
- technical_specs misses go to none (23), promotional_text (19) and other (17).

Oracle gains:

| fix | dim pts |
|---|---|
| every certification_seal FN and FP | +8.3 |
| other↔none | +3.3 |
| every text_cls error on images whose subject is infographic | +7.5 |

The text_cls error rate on infographic images is 13.0%, against 2.2% on full_product.

### text_language (0.845; 5,135 cells; accuracy 92.4%)

| class | n | P | R | F1 | deficit dim / overall |
|---|---|---|---|---|---|
| other | 110 | .67 | .67 | **.67** | 4.72 / 0.79 |
| Italian | 47 | .80 | .77 | .78 | 3.11 / 0.52 |
| Dutch | 21 | .89 | .76 | .82 | 2.56 / 0.43 |
| French | 221 | .84 | .83 | .84 | 2.34 / 0.39 |
| English | 1563 | .91 | .92 | .91 | 1.24 / 0.21 |
| German | 1329 | .94 | .93 | .93 | 0.96 / 0.16 |
| none | 1844 | .96 | .96 | .96 | 0.60 / 0.10 |

Top confusions:

| | | | | |
|---|---|---|---|---|
| English→none 59 | German→English 56 | none→English 48 | English→German 36 | English→French 20 |
| French→English 18 | German→none 16 | French→German 16 | other→English 14 | none→other 13 |

Oracle for fixing every error that involves other, Italian, Dutch or French (as label or prediction): +13.5 dim pts.
English↔none and German↔English are worth only +0.9 dim pts each, because they hit large classes.

**Errors you can still recover** (label in top 2 / confident wrong):

| subject | background | perspective | individuals | text_cls | text_lang |
|---|---|---|---|---|---|
| .69 / .26 | .91 / .41 | .60 / .03 | 1.00 / .39 | .79 / .24 | .70 / .28 |

Perspective errors are almost never confident: perspective probabilities never exceed 0.99, so they read as
genuine uncertainty. Background, subject and the text errors are often confident, which looks like label noise or a
missing input.

## 2. Where errors concentrate

### Category

Error rates are per scored cell.

| category | images | err rate | oracle overall pts | biggest dim share |
|---|---|---|---|---|
| Beauty & Supermarket | 1616 | 6.1% | **3.22** | text_language 1.73, text_cls 0.81 |
| Sport & Toys | 1327 | 6.2% | 1.43 | perspective 0.50 |
| Office & Gaming | 1402 | 4.9% | 1.18 | perspective 0.44 |
| Domestic Appliances | 1468 | 4.6% | 1.12 | text_cls 0.37 |
| Do It & Garden | 1308 | 5.8% | 1.11 | text_cls 0.38 |
| Household | 975 | 6.2% | 1.04 | text_cls 0.34 |
| Apparel & Baby / Furniture | 864 / 485 | 2.5% / 3.4% | 0.35 / 0.29 | (easy) |

**Beauty & Supermarket accounts for about a third of all recoverable text_language F1.** Multilingual packs and rare
languages are concentrated there: 14 of 21 Dutch cells and 37 of 47 Italian cells. Its text_language error rate is
12.1%, against 3–7% elsewhere.

Subcategories and product types with high error rates:

| slice | images | err rate |
|---|---|---|
| Pet care | 119 | 11.0% |
| Katzenfutter | 46 | 14.9% (analytical constituents count as nutrition, the additives block doesn't) |
| Parfum | 49 | 9.8% |
| Klassische Spielwaren | 218 | 8.4% |
| Schreibwaren | 186 | 8.0% |
| Food | 209 | 7.2% |
| Beverage | 173 | 7.0% |

The largest single slice is Supplements (566 images, 0.92 overall oracle), but its error rate (4.8%) is about
average. That is volume, not difficulty.

### Image and context properties

- **Images per product** (1 to 5+): flat at 5.0–5.4%.
- **Title length**: flat. Only 10 titles are empty.

  So neither context quality nor gallery size drives errors.
- **Image size and aspect**: only 200 train images are local, and they look like a review sample (subject error
  9.6% vs 6.7% overall), so this is unreliable. On them, perspective error is 16% when the short side is < 500 px vs
  9% overall (n = 99). This is a hint, not evidence.
- **Perspective by product group** (product_type keywords for the guideline's groups):

  | group | n | error |
  |---|---|---|
  | flat (mice, keyboards, remotes) | 306 | 19.9% |
  | handled (kettles, pans) | 90 | 20.0% |
  | lights | 204 | 20.1% |
  | not covered by the guideline | 5844 | 14.0% |
  | clothing | 357 | 9.8% |
  | screens | 574 | 7.7% |
  | footwear | 177 | 4.0% |

  The groups with an explicit convention that is counter-intuitive (mouse top = front, spout = front, lens = front)
  are the worst.
- **Perspective by subject**:

  | subject | error |
  |---|---|
  | package_and_product | 23.5% |
  | accessories | 21.0% |
  | multiview | 20.6% |
  | full_product | 13.2% |
  | packaging | 4.6% |

  Images with visible text have a lower perspective error (10.2%) than images without (16.5%).

### OCR coverage and effect

Locally, `data/ocr/ocr/{train,holdout}.json` cover 11,876 ids:

| status | images |
|---|---|
| failed (the EasyOCR DataParallel device error) | 5,938 (50%) |
| no text at c ≥ 0.3 | 2,308 |
| text | 3,630 |

The retry outputs (`kernels/aperture-ocr-retry`) are not local, so all OCR statistics below use the successful half.
The split is by worker and is effectively random. The model's text_language error on the locally failed half (7.7%)
is the same as on the succeeded half (7.4%). That is consistent with the training run having had the retries.

text_language error by number of OCR characters:

| OCR chars | n | error | label none |
|---|---|---|---|
| 0 | 574 | 3.8% | 90% |
| 1–10 | 333 | **13.5%** | 64% |
| 10–40 | 491 | **10.8%** | 29% |
| 40–100 | 414 | 8.0% | 7% |
| >100 | 633 | 5.5% | 1% |

Errors peak in the **short-text regime**, where the guideline's "branding is not language" rule decides between none
and English. 67% of English→none and 90% of none→English errors have OCR text, with a median of only 9–12
characters.

- **German↔English errors** (41 with OCR): in 68% of them the OCR has no stopword of any language at all.
- **Multilingual packs** (≥ 2 languages among the OCR stopwords) are 31% of the five-language cells, and the model is
  *better* on them (5.5% error) than on single-language images (10.1%).
- **The model beats a language ID on the OCR text.** A stopword language ID, weighted by box height, decides 53% of
  cells at 71% accuracy, vs 94% for the model. Where the model is wrong and the language ID decides, the language ID
  is right only 25% of the time. **Better use of the existing OCR text is therefore not the lever.**
- **Truncation**: 18% of OCR lines exceed the 200-character cap.
- **No other scripts**: OCR is Latin-only (en/de/fr/it/nl), so Greek, Cyrillic and CJK text in `other` is unread.

text_classification error: 0.7% when OCR finds no text, 5.2% when it does.

## 3. Label noise vs model weakness

- **Near-duplicates** (same dHash, scored on both sides): labels agree on 98.5% of subject pairs (342), 98.7%
  background (149), 93.8% perspective (130), 98.8% text_cls (171), 100% individuals and text_language. On exact md5
  duplicates, labels and predictions agree 100%. Labels are therefore mostly self-consistent. Perspective is the
  exception: about 3% of its labels are inconsistent even on near-identical images.
- **Confident wrong cells by dimension**:

  | dimension | confident wrong | biggest pairs | oracle dim pts |
  |---|---|---|---|
  | subject | 192 | accessories→full 40, detail→full 20, infographic→full 16 | 3.7 |
  | background | 91 | color→white 52, white→color 16 | 2.2 |
  | text_classification | 88 | other→none 42 | 3.4 |
  | text_language | 109 | spread over German↔English and English↔none | 4.5 |
  | perspective | 28 | | 0.4 |
  | individuals | 9 | | 0.4 |

  Together that is 2.4 overall pts.
- **Audit cross-check** (`data/label_audit/`): among confident wrong cells that were already reviewed, 21 of 48 were
  confirmed label errors and 27 were rejected (label correct). That gives a **noise share of roughly 30–50%** among
  confident errors, so about **1 overall pt is irreducible noise**. The rest are confident model mistakes.
- **Where it is probably noise, because the guideline needs a judgment call**:
  - **Background color→white**, at a median confidence of 0.98. The guideline's 250-brightness threshold separates
    near-white grey from white, and a labeler can't see it reliably. On the 132 local background cells, two of the
    three color→white errors have a border median of 240 and 248, below 250.
  - **text_language with 1–40 OCR chars**: whether the text is branding or language.
  - **Perspective top_down vs front_head_on**, which turns on the "more than 85°" threshold.
  - **Some accessories conventions.** For example, 6 of the 7 Küchenreibe images are labelled accessories, and the
    model gets 0 of them.
- **Where it is model weakness, because the model is unsure, confusions run both ways and Qwen does better**:
  certification_seal and text_cls `other`, rare languages, product_grouping/multipack, and most of perspective.

## 4. Interactions

- **subject: accessories, delivery_scope and full_product.** Accessories misses go to full_product (67) and
  delivery_scope (15). delivery_scope misses go to full_product (40). Accessory-like context words (Zubehör, Ersatz,
  Adapter, Halterung, Kabel, Filter…) in the title or type raise accessories recall only from 0.52 to 0.64. 46% of
  accessories images have a full_product sibling. Max SigLIP cosine similarity to siblings separates accessories
  from full_product at AUC 0.77, but stacked on p(accessories) (AUC 0.958) it adds only 0.003. **Gallery context
  won't fix accessories.** The class needs object-vs-title reasoning that the model only half does.
- **subject and text_classification on infographics.** On infographic images, text_cls error is 13% and the oracle is
  7.5 dim pts. Here the "dominant kind of text in the graphic" rule applies, which is the least visual decision in
  the guideline. Half of the certification_seal cells are on infographic subjects (26 of 60), the "certification
  mark alone" case.
- **background: color vs scene_lifestyle.** scene→color (35) outnumbers color→scene (17), although the guideline says
  "if unsure, scene_lifestyle". Calibration already tried that bias, with about 0 gain. Most scene misses are product
  photos without people (49 of 59). detail_closeup images have about 4 times the background error of full_product
  (6.6% vs 1.7%), because a close-up hides how much backdrop there is.
- **text_language and OCR.** See §2. OCR emptiness predicts `none` well: 3.8% error at 0 chars. The errors sit at
  1–40 chars.
- **Unused supervision.** 3,541 text_language cells are relevant but carry only a model prelabel, 41% of all relevant
  text_language cells. Training uses human labels only, so these images get no text_language loss. The prelabels are
  mostly none/English and agree with the OOF model 73% of the time, so they are noisy and almost never rare classes.

## 5. Recommendations, ranked by expected overall gain per cost

| # | Change | Targets | Expected Δ overall | Cost |
|---|---|---|---|---|
| 1 | **Train the final model on all data** (ALL_DATA=1; OOF used 2/3) | everything, rare classes most | +0.5 to +1.5 (cross-class extrapolation of log(1−F1) on log n gives +2.4, which is an upper bound since rare classes are also intrinsically harder; a within-class slope of about −0.25 gives +1.0) | 1 run, already planned |
| 2 | **Synthetic overlay augmentation.** Paste digitally added seals or trust badges, pictograms/icons and promo badges onto text-free full_product images, and set text_cls to match (subject, background and perspective keep the source labels; the guideline defines these classes *as* digital overlays, so the labels stay faithful). Add short overlay claims in Italian, Dutch, French and other languages (Polish, Spanish, Czech) with the matching text_language. Try 1–3k images, weighted below real data. | cert_seal (7.8 dim pts deficit), text_cls other (4.9), rare languages (13.5 oracle) | +0.4 to +1.0 (guess; the hosts suggested synthetic data for weak classes) | Medium: CPU rendering plus re-encoding SigLIP/DINO tokens for the new images, about 10–20% more train steps |
| 3 | **Dev pseudo-labels or teacher soft labels on the rare classes only**: certification_seal, text_cls other, product_grouping, accessories, Italian/Dutch/other. Use confident cells, not all of dev. | same as #2, from real images | +0.2 to +0.6 on final (it inflates public LB, so judge it on OOF) | Low if `teacher_*.npz` already covers dev |
| 4 | **Backdrop-brightness text line** from the original image before JPEG: border median and percent of border pixels ≥ 250, e.g. `"backdrop: median 243, 8% ≥250"` | color↔white (oracle 2.8 dim pts, 52 confident misses) | +0.1 to +0.2 | Low: CPU only, needs retraining. The local test is small (n = 132) and a border rule alone is only 81% accurate, so this is a hint for the model, not a rule. |
| 5 | **A product-group convention hint in the context** ("front face: spout; handle = back", "flat device: top surface is the front"), chosen by product_type keyword | perspective on flat, handled and light groups (20% error vs 14% overall) | +0.05 to +0.2 | Trivial, rides along with #1 |
| 6 | **A non-Latin script flag** (cheap Unicode-script OCR such as EasyOCR `ch_sim`/`ru`/`el` readers, or a script classifier) in the OCR line | text_language other (R .67) | +0.05 to +0.2 | Medium: a second OCR pass at about 5 img/s, inside the 2 img/s budget only if it runs in parallel |
| 7 | **Low-weight loss on relevant model-prelabel text_language cells** (weight 0.2, or soft targets) | none/English boundary | 0 to +0.1; the cells are noisy and contain no rare classes | Trivial |
| 8 | **Send the confirmed label errors** (`bonus_confirmed.csv`, 59 rows) to the hosts for the bonus and fix them in train | | <0.05 F1 | Already done; worth it for the bonus only |

**Don't spend time on:**

- sibling pooling: λ ∈ {0.1, 0.25, 0.5, 1}, best +0.13 dim pts on text_language, negative on subject and text_cls
- averaging the avg/pooled/query variants: overall 0.8845 vs 0.8846
- calibration and bias grids
- feeding a language ID of the OCR text: worse than the model
- more OCR characters: truncation affects 18% of lines, but long-text images are already the most accurate bucket
- sibling-similarity features for accessories: +0.003 AUC

**What is noise, honestly.** Roughly 1 overall pt of the OOF deficit is label noise (§3), and it is in dev as well.
That noise hits Qwen just as hard, so it is not part of the 3.25-pt gap, and it puts a ceiling of very roughly 0.97 on anyone scored against these labels.
After #1, the realistic remaining gap is 1.5–2.5 pts, mostly in text_classification (certification_seal, other) and
text_language (rare languages). Those are exactly the classes with 20–110 train cells, so a dev measurement of them
swings by about ±2 dim pts. Don't chase a dev difference smaller than about 1 overall pt. Folds 0, 1 and 2 score
0.882, 0.885 and 0.884, and the bootstrap sd of the OOF overall is 0.37 pts. On dev-sized samples it is about 0.55.
