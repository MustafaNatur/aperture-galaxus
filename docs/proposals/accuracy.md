# Accuracy proposal: next two runs and post-processing

Budget: about 2 runs (one run = 1 epoch, about 14.3k examples, about 755 tokens each). Costs below are given as a share of one run.
**Measurement limit:** the holdout has 358 perspective cells and 1 Dutch, 2 certification_seal and 9 back_angle_left cells.
Changing one cell's prediction can move a dimension's macro-F1 by several points, so we treat holdout differences
under about 1 pt as noise. Every gain below is a **guess** unless a source is cited.

## Ranked changes

| # | Change | When | Expected Δ mean macro-F1 | GPU | Complexity |
|---|---|---|---|---|---|
| 1 | Per-dimension query tokens as head readout | run 1 | +0.3–1.0 (guess) | +1% tokens | low |
| 2 | Flip TTA on perspective, selective | inference | +0.15–0.35 (perspective +1–2) | +25% inference, free T4 to encode mirrors | low |
| 3 | Logit adjustment with one τ per dimension, plus hard constraints | post-hoc | +0.2–0.8 against raw argmax; less variance than the per-class grid | 0 | low |
| 4 | Mirror all left/right images (text heads masked) and add a pair-consistency loss | run 1 | +0.1–0.3 (perspective +0.5–2) | +12% train, free T4 for 1,376 more mirrors | medium |
| 5 | Clock-aware label smoothing for perspective | run 1 | +0.1–0.25 | 0 | low |
| 6 | LR_LORA 1e-4 → 2e-4 (stay at 1 epoch) | run 1 | ±0.5 (guess) | 0 | trivial |
| 7 | 448 px instead of 384 (not 512) | run 2, conditional | +0.3–0.6 if text_language lags | ~1.3× train and inference, re-encode on T4 | low |
| 8 | Pseudo-label dev (cells with p ≥ 0.9, weight 0.5) | run 2, the alternative to 7 | +0.3–0.8 on final (guess); inflates public LB | ~1.37× | medium |
| 9 | Learned mix of layers {16, 24, 32} at the query tokens | run 2 | 0–0.5 | ~0 | low |
| 10 | Frozen-feature heads ensembled with the LoRA heads | skip | ≤0.2 | 2× inference | medium |

**Why this order.**
1. **Query tokens.** Our heads are initialised from `lm_head` rows, but they read the state after the generation
   prompt, where the next token is not a class name. If we append `"\nperspective:"` and read the state there, the
   initialisation becomes literally Apertus's next-token scores over class names. Each dimension also gets its own
   causal attention readout, much like CoCa's task-specific attentional poolers
   ([arXiv 2205.01917](https://arxiv.org/abs/2205.01917)). For the ablation, keep the old pooled heads as a second
   head set in the same run: their losses are summed and their probabilities averaged, so the comparison is free.
2. **Flip TTA.** Galaxus says Qwen's remaining errors are left/right confusions. Averaging over horizontal flips,
   with left and right swapped, gave about +1% in pose estimation (Stacked Hourglass,
   [arXiv 1603.06937](https://arxiv.org/abs/1603.06937)). Pooling the two views cancels any left/right bias of the
   model. VQ codes are not flip-equivariant, so the mirrored image must be encoded again. To save cost, mirror only
   images whose top-2 perspective classes include a left/right class (about 25%, estimated from the holdout's 40%
   left/right share). Until #4 lands, also limit it to images predicted text-free, because the training mirrors are
   text-free.
3. **Logit adjustment** is consistent for balanced error ([Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314)).
   `calibrate.py` fits 41 biases on a 25-point grid on 600 images, which overfits the classes with 1–13 cells. A
   single τ per dimension (6 parameters) does not. The constraints come from train: nutritional_info never has
   text_language=none (0/541), and it occurs only in Beauty & Supermarket (541/541).
4. **Mirror consistency.** Today 1,834 left/right images are mirrored. The 1,376 left/right images that carry text are
   not, although their perspective swap is valid: mirroring them adds 75% more left/right mirrors. A symmetric KL loss
   between p(original) and swap(p(mirror)) is a Π-model-style consistency term
   ([Laine and Aila, arXiv 1610.02242](https://arxiv.org/abs/1610.02242)). It also makes #2 coherent.
5. **Clock-aware smoothing.** Perspective labels are noisy (annotators disagreed on 25%, then 12%), and label
   smoothing is competitive with loss correction under label noise
   ([Lukasik et al., ICML 2020](https://proceedings.mlr.press/v119/lukasik20a.html)). Smoothing toward the clock
   neighbours follows SORD ([Díaz and Marathe, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Diaz_Soft_Labels_for_Ordinal_Regression_CVPR_2019_paper.html)).
   Part of the mass also goes to the mirror class, because annotators can confuse the camera's left with the
   product's left.
6. **LR.** The best LoRA learning rate is about 10× the full-finetune rate
   ([Thinking Machines](https://thinkingmachines.ai/blog/lora/)). Our 1e-4 with alpha = r is conservative for about
   900 steps; the Qwen reference used 2e-4.
7. **Resolution.** Measured: 384 px gives 755 tokens. 512 px would give about 1,200 tokens (1.6× cost) and would use
   up the whole remaining budget. We already feed more image tokens than Qwen (at most 306), so the limit is small
   text at a coarse VQ grid, not the token count. Choose 448 only if run 1 is ≥2 pt below Qwen on text_language or
   text_classification. Start the 448 encoding on free T4s tonight as a hedge.
8. **Pseudo-labels** are allowed, but they help mainly on dev. Pick #7 or #8 for run 2 based on the per-dimension
   scores of run 1.
9. Middle layers are stronger for **frozen** features ([Skean et al., ICML 2025](https://arxiv.org/abs/2502.02013)).
   After LoRA the gain is smaller.
10. Galaxus found frozen-embedding approaches "way worse", and the ensemble doubles inference. Skip it.

## Code for the top 5 (against `src/train_lora.py`; post-processing goes in `src/calibrate.py`)

**#1 Query tokens.** These work on the cached-token path only. Set `QUERY_IDS[:] = query_ids(processor.tokenizer)`
in `main()` and in `predict.py`.

```python
QUERY_IDS = []
def query_ids(tok):
    return [np.array(tok(f"\n{d.replace('_', ' ')}:", add_special_tokens=False)["input_ids"], np.int64) for d in DIMENSIONS]

def token_batch(device, batch, pad_id):
    seqs, qpos = [], []
    for row, mirrored in batch:
        s = TOKENS[row["image_id"] + ("_m" if mirrored else "")].astype(np.int64)
        qpos.append(len(s) + np.cumsum([len(q) for q in QUERY_IDS]) - 1)
        seqs.append(np.concatenate([s, *QUERY_IDS]))
    # ... ids/mask exactly as before ...
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device),
            "query_pos": torch.tensor(np.array(qpos), device=device)}

# Classifier.forward
    inputs = dict(inputs); qpos = inputs.pop("query_pos")
    hidden = backbone(self.model)(**inputs, use_cache=False).last_hidden_state
    w = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean_state = ((hidden * w).sum(1) / w.sum(1)).float()
    b = torch.arange(hidden.shape[0], device=hidden.device)
    return [head(torch.cat([hidden[b, qpos[:, k]].float(), mean_state], 1)) for k, head in enumerate(self.heads)]
```

**#2 Flip TTA.** Add `mirrored=False` to `predict()`, pass it into `batch`, and save `<part>_mirror_probs.npz`. Fit `w`
on holdout mirrors with the same 2-fold cross-fit.

```python
P = CLASSES["perspective"]
SWAP = np.array([P.index(MIRRORED_PERSPECTIVES.get(c, c)) for c in P])
IS_LR = np.array([c in MIRRORED_PERSPECTIVES for c in P])

def needs_mirror(p):  # selective TTA: a left/right class in the top 2
    return IS_LR[np.argsort(-p, 1)[:, :2]].any(1)

def flip_tta(p, p_mirror, w=0.5):
    z = (1 - w) * np.log(p + 1e-9) + w * np.log(p_mirror[:, SWAP] + 1e-9)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)
```

**#3 Logit adjustment and constraints.** `prior` is the class frequency over the training examples, after repeats and
mirrors. `tau` is chosen per dimension from {0, .25, .5, .75, 1} by the existing GroupKFold cross-fit.

```python
def decode(probs, prior, tau, category):
    z = {d: np.log(probs[d] + 1e-9) - tau[d] * np.log(prior[d] + 1e-9) for d in DIMENSIONS}
    tc, tl = z["text_classification"], z["text_language"]
    ni, nl = CLASSES["text_classification"].index("nutritional_info"), CLASSES["text_language"].index("none")
    tc[(category != "") & (category != "Beauty & Supermarket"), ni] = -np.inf  # missing context: no mask
    clash = (tc.argmax(1) == ni) & (tl.argmax(1) == nl)
    keep = tc[:, ni] + np.delete(tl, nl, 1).max(1) >= np.delete(tc, ni, 1).max(1) + tl[:, nl]
    tl[clash & keep, nl] = -np.inf
    tc[clash & ~keep, ni] = -np.inf
    return {d: z[d].argmax(1) for d in DIMENSIONS}
```

**#4 Mirror pairs and consistency** (`P`, `SWAP` as in #2). Delete `examples.append((row, True))`. The batch grows to at most 8 (H200: fine).

```diff
 def mirrorable(row):
-    return (... and row["text_classification"] == "none" and row["text_language"] == "none")
+    return row["perspective_source"] == "human" and row["perspective"] in MIRRORED_PERSPECTIVES
 # targets(): on a mirrored row with any text, set text_classification/text_language to -100
+        if mirrored and dimension.startswith("text_") and (row["text_classification"] != "none" or row["text_language"] != "none"):
+            out.append(-100); continue
 # training loop
+    batch = batch + [(r, True) for r, m in batch if not m and mirrorable(r) and r["image_id"] + "_m" in TOKENS]
-    loss = torch.stack(losses).mean() / ACCUM
+    loss = (torch.stack(losses).mean() + 0.5 * mirror_consistency(logits[PK], batch)) / ACCUM
```

```python
PK, SWAP_T = DIMENSIONS.index("perspective"), torch.tensor(SWAP)
def mirror_consistency(lp, batch):
    where = {(r["image_id"], m): i for i, (r, m) in enumerate(batch)}
    pairs = [(i, where[(r["image_id"], True)]) for i, (r, m) in enumerate(batch) if not m and (r["image_id"], True) in where]
    if not pairs: return lp.sum() * 0
    a, b = map(list, zip(*pairs))
    la, lb = F.log_softmax(lp[a].float(), -1), F.log_softmax(lp[b].float(), -1)[:, SWAP_T.to(lp.device)]
    return 0.5 * (F.kl_div(la, lb, log_target=True, reduction="batchmean") + F.kl_div(lb, la, log_target=True, reduction="batchmean"))
```

**#5 Clock-aware smoothing** (ε = 0.1). Use `dim_loss(k, l, y[:, k])` in the `losses` list.

```python
RING = ["front_head_on", "front_angle_left", "left_side", "back_angle_right",
        "back_head_on", "back_angle_left", "right_side", "front_angle_right"]
def soft_perspective(eps=0.1):
    T = np.full((len(P), len(P)), 0.2)
    for i, c in enumerate(P):
        if c in RING:
            r = RING.index(c)
            for n in (RING[r - 1], RING[(r + 1) % 8]): T[i, P.index(n)] += 2.0
        if c in MIRRORED_PERSPECTIVES: T[i, P.index(MIRRORED_PERSPECTIVES[c])] += 1.0
        T[i, i] = 0; T[i] *= eps / T[i].sum(); T[i, i] = 1 - eps
    return torch.tensor(T, dtype=torch.float32)
SOFT_P = soft_perspective()

def dim_loss(k, l, y):
    if k != PK: return F.cross_entropy(l.float(), y, ignore_index=-100)
    v = y >= 0
    return -(SOFT_P.to(l.device)[y[v]] * F.log_softmax(l[v].float(), -1)).sum(-1).mean()
```

## Run plan

- **Run 1:** #1 (keep the pooled heads for the ablation), #4, #5 and #6 together. Save holdout, dev and mirror
  probabilities. Then #2 and #3 are free ablations offline.
- **Run 2:** 448 px if text lags Qwen by ≥2 pt, otherwise dev pseudo-labels. Report bootstrap intervals on the
  holdout, not single numbers.
