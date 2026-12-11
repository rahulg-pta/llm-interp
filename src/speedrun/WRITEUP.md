# A TinyStories model for $0.19 instead of $0.70

**Result:** a 29M-parameter GPT trained from scratch on TinyStories reaches the baseline's
validation loss for **$0.19 of GPU time instead of $0.70: 3.7× cheaper.** It took **2.7× fewer
tokens** (180M vs 492M), and each token costs about half as much. Measured on one fresh H100
container, with nothing resumed or reused.

![Cost of one run that reaches the baseline val loss](cost.png)

| | baseline | final run |
|---|---|---|
| model | 8 layers × 512, 29M params | same size |
| tokens | 492M (30k steps × 16k) | 180M (10,986 steps × 16k) |
| GPU, time | A100, 1176 s | H100, 173 s (148 s of it training) |
| cost (Modal, per second) | $0.70 | **$0.19** |
| val loss, same 12.8k windows | 1.3422 | **1.3368** (−0.0054 ± 0.0003) |

The comparison is paired: both models score the same 12.8k random story-start windows
(400 batches × 32, seed 0, [paired_eval.py](paired_eval.py)), so the difference has an error of
±0.0003 even though each loss alone is ±0.003.

## What made it cheaper

Cost = (cost per token) × (tokens). Both parts moved.

**Fewer tokens (492M → 180M):**

| change | effect at equal tokens | why it helps |
|---|---|---|
| Muon optimizer on the blocks' matrices (AdamW for the rest) | ≈2–3× fewer tokens | updates every direction of a weight matrix equally, not just the dominant ones |
| WSD schedule + ReLU² MLP | ≈10% fewer | flat learning rate, then a 42% linear cool-down; a sharper activation |
| RoPE (rotary positions) | ≈10% fewer | position as a rotation of q and k: attention sees relative distance |
| U-net skips (block i's output also feeds block L−1−i) | ≈5% fewer | early features reach late layers directly |
| QK-norm | 0 alone | keeps attention logits bounded; makes Muon's high learning rate safe |

**Cheaper tokens (≈2× less per token):**

| change | effect |
|---|---|
| H100 instead of A100 | its memory bandwidth (3.35 TB/s) suits this memory-bound model |
| torch.compile + CUDA graphs, compiled Muon step | −11% a step |
| loss inside the CUDA graph, batches sampled on the GPU | −8.5% a step: the GPU stopped waiting on eager work |
| compile cache on a Modal Volume | startup + compile 45 s → 11 s a run |

## What didn't help

Each tested at equal tokens or equal time on the same recipe; "no gain" means within noise
(run-to-run ≈ 0.0025) or a gain eaten by a slower step.

| idea | result |
|---|---|
| tied embedding / unembedding | −0.006 (noise), shrinking over the run |
| RMSNorm, logit soft-cap, value embeddings | no gain (soft-cap also +6% a step) |
| context 256 instead of 512 | no faster, +0.008 |
| document masking (attend only within a story) | −0.002 for +6.4% a step: the model already ignores earlier stories |
| bigger batch (B64, B128) | +0.02 to +0.16 at equal tokens |
| wider model at equal cost (8×640, 8×768) | +0.009, +0.021: too few tokens per parameter |
| learning rates (Muon 0.02–0.06, AdamW 4e-3) | flat: already tuned |
| FP8 matmuls | no faster: at width 512 the casts and transposes eat the 2× matmul |
| no biases, max-autotune | <1% and −2.7% (with a 7-minute compile) |

## Why not $0.10

A step now costs 13.5 ms, and the profile says it's about as cheap as these tools make it:
the GPU is busy 93% of the time; matmuls (38% of GPU time) are in cuBLAS, which beat
autotuned Triton kernels on 24 of 25 shapes; and the pointwise and norm kernels (42%) already
run at the H100's memory bandwidth. A cheaper GPU doesn't help either: the L40S has a quarter
of the bandwidth for half the price. The model only uses ~20% of the H100's math (MFU), which is
normal at this size.

So the next 2× has to come from fewer tokens, and every recipe change after U-net gave a few
percent or nothing. Startup alone (~$0.015) also puts a floor under any per-second cloud run.

## Caveats

- One seed for the final run. Its margin over the baseline (0.0054) is about 2× the run-to-run
  noise, so 180M tokens (5% over the 171M threshold) was chosen for safety.
- Modal H100s varied up to 1.7× in speed across containers on one day; costs here are from
  normal-speed machines (cuBLAS and attention kernel times match across runs to 1%).
- The baseline's logged val of 1.333 was its best of 60 small, noisy evals; on 12.8k windows
  it is 1.342, and that's the target used here.
- Distillation from an existing model could cut tokens further, but then the teacher's cost
  belongs in the bill, so it wasn't counted as a way to win.

## Reproduce

From the repo root (needs Modal and the tokenized data on the `llm-interp-data` Volume):

```
uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon \
    --variants wsd+relu2+rope+unet --tokens 179994624 --decay-frac 0.42 --save speedrun_final_180m
uv run modal volume get llm-interp-runs /speedrun_final_180m/checkpoint.pt runs/speedrun_final_180m/checkpoint.pt
uv run python src/speedrun/paired_eval.py runs/tinystories_2026-11-29_01-38-50 runs/speedrun_final_180m
```

Every experiment, with commands, numbers and cost: [notes.md](../notes.md). Raw results:
[results/](results/). Total spent on the whole investigation: about $8.
