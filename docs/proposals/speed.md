# Speed and cost: proposal for the final pipeline

Speed is 20% of the score (img/s, memory, $ per 100k). Saturday needs ≥2 img/s end to end on 5,292 images.
`src/bench.py --model-dir <Apertus> --run <run> --tokens-dir <T4 shards>` measures all of this on one GPU in under 10 min.
**Every figure marked ~ is an estimate until bench.json comes back.**

## Where the time goes

- **fp32 vision tokenizer.** It runs on CUDA cores, not tensor cores, because TF32 is off. The 0.93 s/img T4 figure
  is scaled by fp32 peak.
- **Apertus 8B forward pass, ~720 tokens.** ~11 TFLOP/img, at 40–60% of dense bf16 peak.
- **CPU prep.** ~20–50 ms/img serial.

| GPU | $/h | encoder img/s | forward img/s | end to end | $ per 100k |
|---|---|---|---|---|---|
| **L40S** | 1.80 | ~6–12 | ~13–20 | **~5–8** | **~$6–10** |
| L4 | 0.80 | ~2–4 | ~4–7 | ~1.5–2.5 | ~$9–15 |
| H200 | 5.00 | ~5–9 | ~35–55 | ~5–8 | ~$17–28 |
| A100 | 2.50 | ~1.5–2.6 | ~11–17 | ~1.4–2.2 | ~$32–50 |

The encoder is the bottleneck on every GPU, so the deciding figure is fp32 TFLOPS per $/h: L40S ~51, L4 ~38,
H200 ~13, A100 ~8.

**The L40S gives our lowest $ per 100k.**
- **A100:** risks the 2 img/s floor (strict fp32 is only ~2.4× a T4).
- **H200:** buys forward speed we can't use.
- **L4:** peak memory is ~20–23 GB at batch 16, tight against its 24 GB.

Galaxus's Qwen: ~25 img/s, ~$2 per 100k on an L40S. The gap is the encoder.

## Ranked speedups (end-to-end effect on L40S, estimates)

1. **Batch the encoder by exactly equal (h, w), B = 8–16.** With no padding, the codes cannot change: GroupNorm,
   the attention and the argmax act per image. bench checks this code by code. bench reports the shape histogram.
   Encoder ~1.2–1.8×, end to end ~1.15–1.5×.
2. **Take CPU prep off the critical path.** Threads run `prepared_jpeg` and the chat template while the GPU encodes
   each shape bucket as it fills. Lock the fast tokenizer, which is not thread-safe. ~1.1–1.4×.
3. **Forward pass at batch 16–32 with length bucketing.** Padding stays below 3%. Forward ~1.3–2× vs batch 1, end to
   end ~1.1–1.3×.
4. **Merge LoRA** (`merge_and_unload`). Removes 6 adapter matmuls per layer: forward +5–15%, end to end +3–6%. bench
   checks head-argmax agreement.
5. **cudnn.benchmark**, only if codes stay bitwise identical. ~1.0–1.3× on the encoder.
6. **flash-attention 2.** ≤5%: attention is ~3% of FLOPs at 720 tokens.
7. **channels_last and torch.compile on the encoder.** At most ~1.2×. Compile costs ~30–90 s per shape and may flip
   codes, so use it only on the top shapes and only if bitwise identical.
8. **One process with both models resident.** Use the vision tokenizer inside the loaded model rather than a second
   copy, and load once (~1–2 min).

**Excluded: bf16 encoding and TF32.**
- **bf16 encoding** flips ~7% of codes.
- **TF32** would be the biggest lever (encoder ~3–5×, ~10–12 img/s, ~$4 per 100k). Adopt it only if bench shows
  near-zero flips and holdout F1 doesn't move.
- **Check `vs_cached_tokens` too:** strict fp32 on an L40S may already differ slightly from the T4 codes. If it
  does, score the holdout encoded on the Saturday GPU.

## CPU preprocessing for 5,292 images

- **Threads are enough.** HF single-GPU flavours have ~8 vCPUs. PIL releases the GIL in decode, resize and JPEG
  encode, so 8 threads prepare ~200 img/s (estimate), 25× what the GPU consumes.
- **Fallback: a process pool.** If `threads_img_per_s` is far below `cpu_count × serial_img_per_s`, run
  `prepared_jpeg` in a `ProcessPoolExecutor`. Start it before CUDA initialises. Keep the template in threads.
- **Keep `prepared_jpeg` exactly as it is.** Keep the JPEG round trip and don't use `draft()` decoding: the training
  codes came from those exact pixels.

## Saturday plan

- **Setup:** one L40S, one process, threaded prep, exact-shape encoder batches, bucketed batch-16/32 forward,
  merged LoRA.
- **Expected time:** ~5–8 img/s, so 5,292 images in ~11–18 min plus ~2 min to load, well clear of the floor.
- **Report:** put the measured bench.json table in the report and list the excluded levers as ablations.
