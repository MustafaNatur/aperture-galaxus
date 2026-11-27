# Perspective: from ~0.73 to >0.87 macro-F1 (research and plan)

Budget: ~12 h, ~$30 (≈6 H200-hours). One 1-epoch run with trainable SigLIP blocks is assumed to cost ≈$5. Check this
against the run log. "Guess" means not measured on our data. On the 358-cell holdout, macro-F1 moves several points
when a few rare-class cells change, so decide on 3-fold OOF (techniques.md #3), not on holdout deltas under ~2 pt.

**Honest framing.** Galaxus's finetuned Qwen 3.5 9B scores 0.866 on dev. Annotators disagreed on 12–25% of images.
A target above 0.87 is above the hosts' best and close to the label-noise ceiling. Realistic for this budget:
**0.80–0.86** if the encoder is the bottleneck (diagnostic D1 below decides this); lower if most "swaps" are label
noise.

## Ranked plan

| # | Change | Expected Δ perspective | GPU | Complexity |
|---|---|---|---|---|
| D | Diagnostics: Orient Anything zero-shot, orbit/side error split, audit of 60 swap errors | 0 (picks the path) | <$1 | low |
| 1 | **Orient Anything-L backbone in the existing `DINO` stream** (224 px, white-padded square, 64+1 tokens) | +2–6 (guess; best-supported item) | ≈$6/run, +~65 tokens | low (~15 lines) |
| 2 | **Symmetrised perspective logits during training** (x and mirror(x) in one micro-batch) | +0.5–2 (guess) | +0–10% | low–medium |
| 3 | Clock + mirror soft labels (replace uniform ε = 0.1); optional L/R noise transition | +0.5–1.5 (guess) | 0 | low |
| 4 | Per-class bias / logit adjustment on OOF, geometric flip-TTA, tuned TTA weight | +1–3 (macro-F1 on rare classes) | 0 | low (calibrate.py exists) |
| 5 | Distil Orient Anything angles into an auxiliary head on train + dev (training only) | +0.5–2 (guess) | +5% | medium |
| 6 | 2D (row, col) position embeddings on the soft tokens | 0–1 (guess) | 0 | low |
| 7 | 3-fold OOF models: calibration fitted on 7.2k cells, fold ensemble | +1–2 | ≈$15 (3 runs) | low |
| 8 | Clean train L/R and top_down labels (OOF + Orient Anything disagreement); feeds the bonus CSV | +0.5–2, plus the bonus | 0 GPU, ~1 h human | medium |

**Schedule (≈$28).** Now: D (<$1) while the SigLIP-unfreeze run finishes. Run B (≈$6): winner of SigLIP
frozen/unfrozen + #1 + #2 + #3 + #6. Run C (≈$6): the same with plain `facebook/dinov2-large` instead of Orient
Anything. This is the ablation for the report and the hedge. Then 3 folds of the winner (≈$15), with #4 on OOF. Run
#5 only if the hosts disallow Orient Anything at runtime.

## D. Diagnostics first (≤1 h, <$1)

1. **Orient Anything zero-shot.** Run [Orient-Anything-Large](https://huggingface.co/Viglong/Orient-Anything)
   (`croplargeEX2`) on train + holdout. Pad each image to a white square and resize it to 224. You get azimuth,
   polar, rotation and confidence. Fit the sign, offset and sector bounds of the azimuth → class map on train. The
   clock ring, clockwise from 6 o'clock, is front_head_on (0°), front_angle_left (45°), left_side (90°),
   back_angle_right (135°), back_head_on (180°), back_angle_left (225°), right_side (270°), front_angle_right (315°).
   Also fit a polar threshold for top_down and bottom_up. Report side accuracy on angled holdout images.
   - ≥85%: the geometry is there, so do #1.
   - ≈75% or worse (our model's level): the errors are convention or label noise, so do #3, #8 and #4 and skip #1.
   - It runs a ViT-L at 256 tokens: minutes on any GPU (Kaggle T4 is enough).
2. **Split the error.** "Orbit" means the class up to mirroring: {front, back, side angle} × {L, R} merge into one
   orbit each. Measure orbit accuracy, then side accuracy given the right orbit, from the flip-TTA outputs we
   already save. Side accuracy near 75% means chirality is barely learned; orbit errors point elsewhere.
3. **Audit 60 swap errors on train/holdout.** Hand-checking train labels is allowed; use a strong VLM as a second
   opinion. If ≥⅓ of the swaps are wrong labels, the label-noise ceiling binds. Then #3 and #8 beat #1.
   Break top_down ↔ front_head_on errors down by product group. The guideline makes flat products (mice,
   keyboards) mostly top_down, and groups outside the guideline were labelled "by judgment".

## 1. Which encoders carry viewpoint and chirality

| Evidence | What it shows | Quality |
|---|---|---|
| [Orient Anything](https://arxiv.org/abs/2412.18605) (ICML 2025), Table 5 | Same training, different init. Real-image orientation recognition: DINOv2 69.9%, MAE 57.3%, CLIP 49.3%. Azimuth acc@22.5° (renders): 71.9 / 58.4 / 58.4 | Good, direct, but it is full fine-tuning, not frozen features |
| [PoseBench](https://arxiv.org/abs/2611.10347) (Nov 2026), 31 checkpoints, real images | Pose retrieval nDCG@5 by family: DINOv2 0.736 > DINOv2-reg 0.726 > MAE 0.713 > DINOv3 0.692 > CLIP 0.634 > EVA-02 0.609. DINOv3-S is the best single cell (0.777). Pose signal peaks at 45–70% depth, not in the last layer | Good, but BOP objects, not products; no SigLIP or AIMv2 |
| [Probing 3D awareness](https://arxiv.org/abs/2404.08636) (CVPR 2024) | Depth and surface normals: DINOv2 best, StableDiffusion second; CLIP and SigLIP poor. Visible-face normals are exactly the cue for "front points left vs right" | Good, indirect |
| [MMVP / Eyes Wide Shut](https://arxiv.org/abs/2401.06209) (CVPR 2024) | "Orientation and direction" is a CLIP-blind pattern; interleaving DINOv2 tokens with CLIP tokens fixes much of it | Medium (small benchmark) |
| [Cambrian-1](https://arxiv.org/abs/2406.16860) (NeurIPS 2024) | Adding DINOv2 to SigLIP helps vision-centric tasks most | Medium |
| [What's "up"](https://arxiv.org/abs/2310.19785) (EMNLP 2023) | Contrastive VLMs are near chance on left/right relations | Medium (pooled embeddings, not patch tokens) |

**Takeaway.** For viewpoint, self-distilled models (DINOv2/v3) beat MAE, and MAE beats language-supervised models
(CLIP, SigLIP). Our SigLIP stream is the weakest family for this signal. Unfreezing its last blocks is the indirect
fix. [Prismatic VLMs](https://arxiv.org/abs/2402.07865) found that fine-tuning the vision backbone hurt general VQA,
so the evidence is mixed. Keep LR ≤2e-5 and compare it against #1, which may make the unfreeze unnecessary.

**Orient Anything as a helper encoder: yes, V1-Large.**
- [Weights](https://huggingface.co/Viglong/Orient-Anything), [code](https://github.com/SpatialVision/Orient-Anything):
  CC-BY-4.0, so commercial use is fine with attribution.
- It is a DINOv2-L/14 (305M) fully fine-tuned on 2M Objaverse renders of single objects, at 224 px. Its head reads
  only the CLS token.
- White-background single products are close to that domain.
- Its checkpoint keys are HF `Dinov2Model` keys with a `dinov2.` prefix, so it drops into our `DINO` stream.
- Caveats:
  - Its "front" comes from VLM annotation of Objaverse models, not the Galaxus conventions (spout, mouse tip,
    screen).
  - It treats objects without a clear front as orientation-less (confidence < 0.5).
  - The paper says it is weak where front and back are ambiguous.

```python
# VisualAdapter.__init__, after self.dino = AutoModel.from_pretrained("facebook/dinov2-large", ...)
if DINO_INIT:  # e.g. "Viglong/Orient-Anything:croplargeEX2/dino_weight.pt"
    repo, name = DINO_INIT.split(":")
    sd = torch.load(hf_hub_download(repo, name), map_location="cpu")
    print(self.dino.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("dinov2.")}, strict=False))
# forward(): at DINO_SIZE=224 the grid is 16x16. Drop the adaptive_avg_pool2d(grid, 32), which would only duplicate
# tokens. Unshuffle to 8x8 = 64 tokens + CLS. Use ImageOps.pad(img, (224, 224), color="white"), not resize: squashing
# changes apparent angles.
```

- **Cost.** A ViT-L at 256 tokens is ~0.08 TFLOP/img, against ~0.9 for SigLIP-so400m at 1,024 tokens. It also adds
  ~65 LM tokens, against 257 for DINOv2 at 448. So it is cheaper than the current DINO setting.
- **Freezing.** Start frozen. If run B wins, try its last 4 blocks at 1e-5.

**Others.**
- **DINOv3:** best real-image cell in PoseBench, but a custom, gated
  [licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license). It is a fine plain-DINO control if
  access is quick.
- **Orient Anything V2** ([paper](https://arxiv.org/abs/2601.05573),
  [ckpt](https://huggingface.co/Viglong/OriAnyV2_ckpt)): much better on Pascal3D+ (Acc30 72.7 vs 55.0) and Ori_COCO
  (86.4 vs 72.4). But it is a ~1.2B VGGT at 518 px. Its card says CC-BY-4.0, yet
  [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) is CC-BY-NC, so the licence is murky, and it is too slow for
  the speed criterion. Use it as an offline teacher only (#5, #8).
- **Depth Anything V2:** only Small is Apache; Base and Large are CC-BY-NC. It is DINOv2 underneath, so #1 covers it.
- **AIMv2:** Apple AMLR licence (research). No viewpoint evidence found.
- **EVA-02:** weak in PoseBench.
- **MAE:** second-tier, and not better than DINOv2.

**Compliance.** OA patch and CLS features are an image encoder, like SigLIP, so Apertus still classifies. Feeding
OA's *predicted angles* in at runtime, as a token or as text, is close to "another model classifies". Ask the hosts
on Discord first, or use the angles at training time only (#5). Name OA in the report either way.

## 2. Mirror-equivariance tricks

**Key fact.** Flip TTA, `p = ½[p(x) + P·p(mirror x)]` with P the left↔right swap, already makes our inference
*exactly* mirror-equivariant. Equivariance alone therefore cannot fix swaps: an equivariant model that cannot see
chirality outputs ~50/50 on both views. What equivariant structure buys is (a) training the function we test and
(b) a side decision that can only come from features that change under mirroring, with mirror-invariant shortcuts
cancelled.

| Trick | Effect | Fit for our setup |
|---|---|---|
| **Symmetrised logits in training** (`g(x) = ½[z(x) + P z(mx)]`; frame averaging, [Puny et al. ICLR 2022](https://arxiv.org/abs/2110.03336)) | Exactly equivariant. The L−R logit difference becomes antisymmetric, `½[(z_L−z_R)(x) − (z_L−z_R)(mx)]`, and the orbit logit is invariant, so it is implicitly a factorised orbit × side model. Train = TTA | **Best.** Both views are already in the data; they just need to share a micro-batch |
| Consistency KL between p(x) and P·p(mx) ([Π-model](https://arxiv.org/abs/1610.02242); accuracy.md #4) | Soft equivariance. Also works on **unlabelled dev images** (allowed) | Good add-on; redundant once #2 is in |
| Explicit orbit (7-way, invariant) × side (sigmoid of an antisymmetric score) head | Same as symmetrisation, plus a separate side loss you can weight or smooth | Use for analysis and the report; no gain beyond #2 expected |
| Learned canonicalisation ([Kaba et al. 2023](https://arxiv.org/abs/2211.06489), [Mondal et al. 2023](https://arxiv.org/abs/2310.01647)) | Predicts "flip or not" first, then classifies | Skip: the canonicaliser has to solve the very chirality problem |
| Flip-equivariant ViT layers ([Octic ViTs](https://arxiv.org/abs/2505.15441)) | Built-in equivariance | Skip: requires retraining the encoder |

```python
# #2: pair-aware batches. Each mirrorable row contributes (row, False) and (row, True) to the SAME micro-batch.
# PK = perspective index; SWAP as in accuracy.md #2.
def symmetrise(z, batch, swap):
    idx = {(r["image_id"], m): i for i, (r, m) in enumerate(batch)}
    out = z.clone()
    for (iid, m), i in idx.items():
        j = idx.get((iid, not m))
        if j is not None:
            out[i] = 0.5 * (F.log_softmax(z[i], -1) + F.log_softmax(z[j], -1)[swap])
    return out
# loss_p = 0.7 * soft_ce(symmetrise(z, batch, SWAP_T), y) + 0.3 * soft_ce(z, y)
# The 0.3 single-view term keeps one view usable for selective TTA. At inference, average log-probs
# (geometric, as in accuracy.md #2), not probabilities, to match training.
```

- **Prior caveat.** Mirroring plus symmetric TTA erases any real left/right prior; for example, train has
  left_side 360 vs right_side 290.
  - Global priors come back through #4's per-class biases.
  - Per-product-type priors do not come back. Tune the TTA weight w ∈ {0.3, 0.4, 0.5} on OOF rather than fixing 0.5.

**#6: 2D positions.** "Which side of the image the front face is on" is a horizontal relation. The pixel-unshuffled
tokens reach Apertus in raster order under 1D RoPE. Adding learned row and column embeddings after the projector
costs nothing; image-newline tokens are the alternative. Analogues: Qwen2-VL's M-RoPE
([arXiv 2409.12191](https://arxiv.org/abs/2409.12191)) and LLaVA-NeXT newline tokens. Evidence for our case: none.
It is a guess.

## 3. Noisy, ambiguous labels and macro-F1

- **Clock + mirror soft labels** (code in accuracy.md #5): ε ≈ 0.1–0.15. Mass goes to the two clock neighbours and
  to the mirror class, plus top_down ↔ front_head_on.
  - Smoothing is competitive with loss correction under noise ([Lukasik et al., ICML 2020](https://proceedings.mlr.press/v119/lukasik20a.html)).
  - Soft labels that follow the ordinal or circular structure: [SORD, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Diaz_Soft_Labels_for_Ordinal_Regression_CVPR_2019_paper.html).
  - Training on human-uncertainty distributions improves robustness: [Peterson et al., ICCV 2019](https://arxiv.org/abs/1908.07086).
- **Optional forward correction** ([Patrini et al., CVPR 2017](https://arxiv.org/abs/1609.03683)): train on
  `log(softmax(z) @ T)`. T has a mirror-swap rate estimated from audit D3 (e.g. 0.08) and ~0.04 per clock
  neighbour. Inference uses the clean `softmax(z)`. Use either this or the smoothing, not both. The difference is
  small (guess).
- **Macro-F1 decision rule.**
  - Rare classes (back_angle_*, bottom_up, ~200 cells each) are 40% of the score. Per-class bias or logit adjustment
    ([Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314)) fitted on OOF is the cheapest reliable gain. F1
    rewards threshold tuning ([Lipton et al. 2014](https://arxiv.org/abs/1402.1892)).
  - We already repeat rare classes, so don't add class-balanced or focal loss on top: that would correct the prior
    twice.
  - Fit at most 1 τ plus a few biases on the 358-cell holdout; full per-class biases only on 7.2k OOF.
- **EMA of LoRA, adapter and head weights** (decay 0.999). It helps with noisy labels at no inference cost. This is a
  general result, unmeasured here.
- **Label cleaning (#8).** Use [confident learning](https://arxiv.org/abs/1911.00068) on OOF probabilities, plus
  images where OA-V1/V2 and the label disagree by ≥90° azimuth.
  - Hand-check the top ~200 (train only).
  - Fix or down-weight them, and send them as the bonus CSV.
  - Dev and final labels stay noisy, so this raises the training signal, not the ceiling.
- **#5 Distillation, a compliant use of OA angles.** Add an auxiliary head on the perspective query state that
  regresses OA's (sin a, cos a, polar) and is weighted by OA confidence.
  - Train it on train and on dev images (dev pseudo-targets are allowed); OA is not used at runtime.
  - Do this only if OA is ruled out at runtime, since #1 gives the same signal more directly.

## Not worth it in 12 h

- **Synthetic renders** from [OriAnyV2_Train_Render](https://huggingface.co/datasets/Viglong/OriAnyV2_Train_Render)
  (CC-BY-4.0) to boost back_angle_* and bottom_up: large download and a domain gap.
- **Multi-crop TTA**, as OA does: it adds inference cost against the speed criterion.
- **70B.**
- **LoRA rank increases.**

## Sources

Orient Anything [paper](https://arxiv.org/abs/2412.18605), [weights](https://huggingface.co/Viglong/Orient-Anything) ·
OA V2 [paper](https://arxiv.org/abs/2601.05573) · [PoseBench](https://arxiv.org/abs/2611.10347) ·
[Probing 3D awareness](https://arxiv.org/abs/2404.08636) · [MMVP](https://arxiv.org/abs/2401.06209) ·
[Cambrian-1](https://arxiv.org/abs/2406.16860) · [Prismatic VLMs](https://arxiv.org/abs/2402.07865) ·
[Frame averaging](https://arxiv.org/abs/2110.03336) · [Menon et al.](https://arxiv.org/abs/2007.07314) ·
[Patrini et al.](https://arxiv.org/abs/1609.03683) · [Confident learning](https://arxiv.org/abs/1911.00068).
Licences were checked on the Hugging Face model cards on 27 Nov 2026.
