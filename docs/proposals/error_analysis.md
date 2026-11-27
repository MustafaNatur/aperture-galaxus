# Error analysis of run 2A on the frozen holdout (perspective, text_classification)

Model: run2a-novq-dense (Apertus 8B LoRA, SigLIP2 so400m dense soft tokens, frozen SigLIP, no OCR, flip TTA).
Holdout: 600 images, 378 products, from `frozen_split()`. Scored cells: perspective 358, text_classification 539.
Predictions are the argmax of `holdout_probs_<variant>.npz`, which reproduces `holdout_score.json` exactly
(pooled_tta: perspective 0.731, text_classification 0.710, overall 0.837). All CIs are 95% bootstraps over
products (2,000 resamples). "pts" means macro-F1 × 100 of that dimension. Divide by 6 to get the effect on the
overall score.

**Caveat on the reference numbers.** Qwen's 0.866 / 0.897 are measured on **dev** (about 5k images). Ours are
measured on 358 / 539 holdout cells. For text_classification the two numbers are hardly comparable (see §2).

## TL;DR

1. **Perspective is a chirality problem.** 38 of 87 errors (44%) are pure left/right mirror swaps. Fixing them
   alone would give **0.855 (+12.4 pts, about +2.1 overall)**. With left/right merged, the model is 86% accurate.
   Within front-angle images, it picks left vs right at **62%** (AUC 0.67), close to a coin flip. The model is
   close to **flip-invariant**: on lateral images, its raw prediction on the mirrored image equals its prediction
   on the original 51% of the time.
2. **It is not label noise.** All 8 of 8 within-product mirror-image pairs in train carry mirrored labels.
   Near-duplicate pairs agree on perspective 94% of the time (88% when a lateral label is involved). Qwen gets this
   right; we don't.
3. **The text_classification gap is a 2-cell artifact.** certification_seal has 2 holdout cells, both missed, and
   1 false positive, so F1 = 0. That alone costs 16.7 pts. Without that class, macro-F1 is **0.852**. The real,
   measurable weakness is `other`: recall 0.56, 6 of its 8 misses predicted none.
4. **Holdout noise is large.** Perspective 0.731, CI [0.660, 0.787], sd 3.4 pts. Text 0.710, CI [0.632, 0.865],
   sd 4.8 pts and skewed. Overall sd about 1.6 pts. Choosing a variant per dimension gains nothing out of sample
   (−0.2 ± 1.8 pts overall). TTA on perspective is the only variant effect that is clearly real.

## 1. Perspective

### Confusion matrix (pooled_tta; rows are labels)

| true \ pred | FH | FAL | FAR | BH | BAL | BAR | LS | RS | TD | BU |
|---|---|---|---|---|---|---|---|---|---|---|
| front_head_on (132) | **122** | 2 | 3 | 1 | | | | | 4 | |
| front_angle_left (40) | 5 | **20** | 14 | | | | | 1 | | |
| front_angle_right (52) | 4 | 17 | **30** | | | | | | 1 | |
| back_head_on (43) | 3 | | | **37** | 1 | | | | 1 | 1 |
| back_angle_left (9) | | | | 1 | **8** | | | | | |
| back_angle_right (13) | 1 | | 2 | | 1 | **9** | | | | |
| left_side (12) | 1 | 1 | 1 | | | | **8** | 1 | | |
| right_side (16) | 2 | | | | | | 5 | **9** | | |
| top_down (30) | 9 | | 1 | | | | | | **19** | 1 |
| bottom_up (11) | | | | 2 | | | | | | **9** |

### Per class

| class | support | train n | P | R | F1 | Δ pts if all its FN fixed | Δ pts if all its FP fixed |
|---|---|---|---|---|---|---|---|
| front_head_on | 132 | 2540 | .83 | .92 | .88 | +1.3 (10 FN) | **+6.5 (25 FP)** |
| front_angle_left | 40 | 1008 | .50 | .50 | **.50** | +4.3 (20) | +4.3 (20) |
| front_angle_right | 52 | 925 | .59 | .58 | **.58** | +4.1 (22) | +5.6 (21) |
| back_head_on | 43 | 852 | .90 | .86 | .88 | +1.8 | +2.0 |
| back_angle_left | 9 | 224 | .80 | .89 | .84 | +0.7 | +1.6 |
| back_angle_right | 13 | 198 | 1.00 | .69 | .82 | +2.4 (4) | 0 |
| left_side | 12 | 360 | .62 | .67 | .64 | +2.3 (4) | +3.7 (5) |
| right_side | 16 | 290 | .82 | .56 | .67 | +4.4 (7) | +1.2 |
| top_down | 30 | 584 | .76 | .63 | .69 | +2.9 (11) | +1.3 |
| bottom_up | 11 | 213 | .82 | .82 | .82 | +1.2 | +1.2 |

**Small classes have leverage.** One fixed cell is worth about 0.6 pts in back_angle_right or right_side, but
only about 0.2 pts in front_angle_left. Five classes have 9 to 16 cells, which explains most of the sampling noise.

### Error types (87 errors; each fixed separately)

| type | n | share | Δ pts if fixed |
|---|---|---|---|
| **mirror L↔R** (FAL↔FAR 31, RS→LS 5, LS→RS 1, BAR→BAL 1) | 38 | 44% | **+12.4** |
| front angle ↔ front_head_on | 14 | 16% | +2.2 |
| front_head_on ↔ top_down (TD→FH 9, FH→TD 4) | 13 | 15% | +2.9 |
| other top/bottom (BU→BH 2, …) | 7 | 8% | +3.2 |
| front ↔ back (BH→FH 3, BAR→FAR 2, …) | 7 | 8% | +2.2 |
| angle ↔ side | 3 | 3% | +1.6 |
| head_on ↔ side | 3 | 3% | +1.5 |
| back angle ↔ back_head_on | 2 | 2% | +1.3 |

If only part of the mirror swaps were fixed (random subsets): 25% gives +3.3, 50% gives +6.2, 75% gives +9.2 pts.

### Why left vs right fails: the model is nearly blind to chirality

- Front-angle images that are predicted front-angle (n = 81): P(FAL | FAL or FAR) has a median of 0.54 for true
  FAL and 0.48 for true FAR. The interquartile ranges overlap. No prediction has a margin above 0.5.
- The flipped-view probabilities can be recovered exactly, because tta = (p + swap(p_flip)) / 2. On the 142
  lateral cells, the raw prediction on the mirrored image equals the original prediction in **51%** of cases. A
  flip-equivariant model would score 0%.
- Without TTA, L/R accuracy among front-angle predictions is 57%. With TTA it is 62–66%. TTA cuts mirror errors
  from 49 to 38 and leaves the other errors unchanged (50 → 49). TTA therefore symmetrises the output but cannot
  create the missing signal.
- The frozen SigLIP linear probe is no better: 65% L/R, macro 0.591. The bottleneck is chirality information in
  frozen contrastive features, plus a readout that never has to use it. That matches the comment in train_lora.py
  about SIGLIP_TRAIN_BLOCKS.

### Where the errors are

| category | cells | errors | of which mirror | error rate |
|---|---|---|---|---|
| Sport & Toys | 39 | 17 | 7 | 44% |
| Office & Gaming | 50 | 15 | 9 | 30% |
| Do It & Garden | 36 | 12 | 6 | 33% |
| Computing | 38 | 9 | 3 | 24% |
| Domestic Appliances | 24 | 9 | 3 | 38% |
| Apparel & Baby | 28 | 7 | 3 | 25% |
| Beauty & Supermarket | 63 | 3 | 0 | **5%** |
| (all) | 358 | 87 | 38 | 24% |

Worst product types (cells/errors/mirror): Stirnlampe 10/6/3, PC Netzteil 12/5/4, SSD 9/4/2, Maus 7/4/0, Koffer
4/3/1, Stabmixer 4/3/1. The errors are spread thinly: 69 of the 87 errors fall on product types outside the
guideline's named groups.

### Guideline groups

| group (product types) | holdout cells | errors | train label pattern (human, train split) |
|---|---|---|---|
| flat (Maus, Tastatur, Gaming Controller) | 12 | 5 (LS→FAL, FAR→TD, BAR→FAR, FH→TD, RS→LS) | TD 24%, FH 12%: matches "front_head_on rare" |
| handled (Wasserkocher, Pfannen, Tasse) | **0** | – | **LS 39% vs RS 3%**; FH 10/105 (allowed only when the handle is hidden) |
| screens (Monitor, Notebook, phones, watches) | 23 | 3 | FH 30%: matches |
| lights (Velolicht, Stirnlampe, …) | 10 | **6** (3 FAR→FAL, 2 BU→BH) | FAL 27%, FAR 23%, FH 19% |
| footwear | 3 | 1 (RS→LS) | **RS 33% vs LS 8%** (toe right), FH 7%: matches "rare" |
| clothing | 13 | 3 | FAL 16% vs FAR 4%; TD/BU 0 of 235: the rule is respected |
| rest | 297 | 69 | FAL 14% ≈ FAR 14% |

- The train labels follow the guideline conventions where we can check them. TD/BU on clothing: 0 of 235. FH on
  footwear and flat products is rare.
- The named groups carry strong **one-sided L/R priors**. Flip TTA throws these priors away by construction,
  because it averages with the swapped mirror. The holdout cannot measure the effect: 0 handled cells, 3 footwear
  cells. On test images of these product types, it can matter.
- Lights are the weakest group (60% error). The guideline rule "front = lens" makes almost every view an angle
  around the lens axis.

### Label noise (train)

| signal | pairs | consistent |
|---|---|---|
| within-product **mirror pairs** (dHash of A ≈ mirrored dHash of B) | 8 | **8/8 mirrored labels** (LS/RS 5, FAL/FAR 3) |
| within-product near-duplicates (dHash Hamming ≤ 4), perspective | 71 | 94% (lateral pairs: 21/24 = 88%) |
| same, subject / background / text_classification | 103 / 80 / 95 | 99% / 100% / 100% |
| text_classification = promotional_text but text_language = none | 392 | 5 conflicts (1%) |

The hosts say annotators disagreed on about 12% of perspective labels. Near-duplicate disagreement of about 6%
fits that. A noise level of 6–12% puts a ceiling of roughly 0.88–0.94 on accuracy. It does not explain a
coin-flip L/R. Near-duplicates are not always identical views, so 94% is a lower bound on true consistency.

### Post-hoc fixes tried (all noise-level)

- Product-type L/R prior after TTA. Multiply p(L) and p(R) by the train ratio of that product type (smoothing
  a = 5): accuracy 0.757 → 0.777 (+7 cells), macro 0.731 → 0.738. Inside the noise, but cheap and principled.
- Logit adjustment τ / per-class bias, cross-fit (postproc.json): 0.8367 vs raw 0.8367. Nothing.
- The front_head_on over-prediction (25 FP, 9 of them true top_down) is the second-largest lever (+6.5 pts).
  Prior shifts don't fix it, because bias is already cross-fit and gives nothing. It needs a better view-angle
  signal.

## 2. text_classification

### Confusion matrix (rows are labels; TTA variants are identical by design, since text is not flipped)

| true \ pred | none | promo | tech | cert | nutri | other |
|---|---|---|---|---|---|---|
| none (459) | **450** | 2 | 4 | | 3 | |
| promotional_text (10) | | **9** | | | | 1 |
| technical_specs (26) | | 1 | **24** | | | 1 |
| certification_seal (2) | 2 | | | **0** | | |
| nutritional_info (24) | 1 | | | | **23** | |
| other (18) | 6 | | 1 | 1 | | **10** |

| class | support | train n | P | R | F1 | Δ pts if FN fixed | Δ pts if FP fixed |
|---|---|---|---|---|---|---|---|
| none | 459 | 8428 | .98 | .98 | .98 | +3.6 | **+17.6** (the overlay→none misses) |
| nutritional_info | 24 | 541 | .88 | .96 | .92 | +0.4 | +1.0 |
| technical_specs | 26 | 422 | .83 | .92 | .87 | +1.7 | +2.2 |
| promotional_text | 10 | 382 | .75 | .90 | .82 | +1.2 | +2.5 |
| other | 18 | 337 | .83 | **.56** | .67 | **+5.1** (8 FN) | +2.0 |
| certification_seal | **2** | 58 | 0 | 0 | **0** | **+13.4** (2 FN) | +0.7 |

- **overlay → none: 9 of 80 overlays** (other 6, cert 2, nutri 1). **none → overlay: 9 of 459** (tech 4,
  nutri 3, promo 2). Overlay vs overlay: 5. Fixing these gives +17.6, +3.6 and +4.7 pts respectively.
- The gap is in the rare classes, as suspected, but mostly in **one class with 2 cells**. One extra correct cert
  is worth +8.3 pts text (+1.4 overall). The two true certs rank 2nd and 11th of 539 by p(cert), with p = 0.07 and
  0.02. The only confident cert prediction (0.49) is a cell labelled `other`. A cert threshold could be tuned to
  "win" here, but that would be fitting 2 cells: don't.
- On dev, the model predicts cert for 0.46% of images vs 0.57% in train. So it doesn't drastically under-predict
  the class. With about 25 cert cells on dev, the leaderboard number is far more stable than ours.
- `other`: 5 of the 6 misses to none are on full_product shots. These are small icons or stickers that are easy
  to miss at the resolution the model sees. Boosting p(other) with thresholds of 0.05–0.5 makes macro worse
  (0.710 → 0.692–0.710).
- By subject: errors on full_product 12/316, infographic 6/53. By category, no group stands out (≤ 5 errors each).
- The frozen SigLIP probe gets 0.653 (`other` 0.45, promo 0.67), so the LoRA model is clearly better here.

## 3. Variants (query / pooled / avg, ± flip TTA)

| dim | query | pooled | avg | query_tta | **pooled_tta** | avg_tta | Δ best non-TTA → pooled_tta (CI) |
|---|---|---|---|---|---|---|---|
| subject | .847 | .853 | .847 | .851 | .849 | .846 | noise (±3) |
| background | .883 | .900 | .895 | .902 | .898 | .894 | noise |
| perspective | .675 | .640 | .648 | .710 | **.731** | .703 | vs pooled **+9.2 [+2.5, +15.7]**; vs query +5.7 [−0.5, +12.2] |
| individuals | .978 | .989 | .978 | .978 | .978 | .978 | 1 cell |
| text_classification | .707 | .710 | .710 | .707 | .710 | .710 | identical |
| text_language | .854 | .854 | .855 | .854 | .854 | .855 | identical |
| overall | .824 | .824 | .822 | .834 | **.837** | .831 | |

- Choosing the variant per dimension on the full holdout gives 0.840 (+0.3 in sample). Selecting it on one half of
  the products and evaluating on the other half gives **−0.2 pts overall, CI [−1.6, +2.0]** over 300 splits. It is
  noise, so keep pooled_tta for all dimensions.
- TTA only affects non-text dimensions (text is not flipped). Only on perspective is the effect clearly outside
  the noise.

## 4. Recommendations, ranked by expected effect on perspective + text

| # | Change | Expected Δ | Confidence | Cost |
|---|---|---|---|---|
| 1 | **Give the model a chirality signal.** Unfreeze the last 2–4 SigLIP blocks (SIGLIP_TRAIN_BLOCKS) so the encoder can learn which way the product points. Contrastive pretraining has no reason to encode this. | perspective +3 to +9 (if L/R goes from 62% to 75–90%) | medium: the mechanism is clear, the size is a guess | +train memory and time; re-encode cache |
| 2 | **Antisymmetric L/R readout** (fits our TTA). Inference already runs x and flip(x). Train a small head on h(x) − h(flip x) that only decides the L/R sign within an axis, and let the existing head predict the axis (FA / side / BA, merged). The sign then can't fall back to the prior, and it is equivariant by construction. Train with MIRROR_ALL=1 so every image comes with its mirror. | perspective +2 to +6 | medium; it counts as "innovation" | low: one head, data path exists |
| 3 | **Re-inject product-type priors after TTA** for groups with one-sided conventions (handled, footwear, clothing): p(L) and p(R) × train ratio of that product type. | holdout +0.7 (noise); possibly more on test, where these groups are larger | low on holdout | none (post-hoc) |
| 4 | **Measure text on K-fold OOF** (FOLD=0..2) before tuning anything for cert or other: about 58 cert and 337 other cells instead of 2 and 18. Then tune rare-class thresholds on OOF. | text ±8 pts of current *measurement* error removed; real gain unknown | high that the holdout can't decide this | 2 extra runs or OOF inference |
| 5 | **Small overlays (`other`, cert):** the OCR text line (already supported) and/or a higher Apertus image size (384 → 448/512). Seals and stickers are tiny on full_product shots. | text +1 to +5 (guess) | low to medium | +tokens or time |
| 6 | **front_head_on vs top_down** (13 errors, FH has 25 FP): add the flat-product rule from the guideline to the prompt/context. It shrinks automatically if #1 improves the geometry features. | perspective +1 to +3 | low | none |
| 7 | **Label-error bonus:** of the 8 near-duplicate pairs with conflicting perspective labels, the front/back ones are unreliable (dHash can't tell a garment's front from its back). Submit only the pairs checked by eye. | bonus only | – | review time |

**Not worth doing:** choosing a variant per dimension, per-class bias or τ on perspective (already cross-fit: 0),
boosting `other` by threshold (hurts), and tuning a cert threshold on the holdout (2 cells).

**Noise rule of thumb for this holdout:** perspective differences under about 4 pts, text differences under about
5 pts (or any change that comes from the cert class), and overall differences under about 1.5 pts are not
evidence. Use the 3-fold split for decisions.
