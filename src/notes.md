# Speedrun: TinyStories val 1.333 for $0.10 of GPU

## Goal

Reach the 8x512 TinyStories run's val loss (**1.333**, `runs/tinystories_2026-11-29_01-38-50`) for
**$0.10** of rented GPU, down from **$0.70** (1176 s on an A100-40GB at $2.10/h).

Rules, so the number is honest:

- Target: val ≤ 1.333 on the fixed val set, measured with more eval batches than the 50 used now
  (50 is noisy at the third decimal).
- Cost = the whole billed time: container start, data loading, compile, training, evals.
- Prototype on the RTX 4060 (free); Modal only for full candidate runs and GPU timing.

## Baseline

- 30M params, `d_vocab` 4097, `n_ctx` 512, 8 layers × 512, 8 heads, untied, learned positions, ReLU MLP,
  pre-LayerNorm.
- AdamW (0.9, 0.95), wd 0.1 on matrices, `max_lr` 1e-3, warmup 100, cosine down to 1e-4, grad clip 1.0.
- B 32 × 512 = 16k tokens per step, 30000 steps = 492M tokens (about one pass over train).
- bf16 autocast, fused AdamW, FlashAttention (SDPA); no `torch.compile`.

| step | 1k | 2.5k | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|---|---|
| val | 2.247 | 1.871 | 1.695 | 1.570 | 1.490 | 1.419 | 1.365 | 1.336 |

The loss is still falling at the end as the learning rate decays: much of the last 0.1 comes from the
decay, not the extra tokens.

## Cost = $/token × tokens

The two parts multiply:

1. **Systems**: the same tokens, faster or on a cheaper GPU.
2. **Recipe**: fewer tokens to reach 1.333 (learning rate, schedule, optimizer, architecture, model size).

## Experiment log

### 2026-12-11: where a step's time goes (RTX 4060)

Scripts: [profile_step.py](speedrun/profile_step.py) (the table),
[profile_kernels.py](speedrun/profile_kernels.py) (GPU time by kernel type). From the repo root:
`uv run python src/speedrun/profile_step.py`.

Eager B32, 8x512:

| part | cost |
|---|---|
| training step | 178 ms (92k tok/s) |
| `get_batch` | 0.3 ms: negligible |
| snapshot save | 79 ms × 46 per run: negligible |
| one eval (2 splits × 50 batches) | 5.7 s, about 7% of the run |
| `torch.compile` | only 6% faster on the 4060 |
| B64 | out of memory (8 GB) |

GPU time inside a step: matmul 54%, elementwise ops and dtype copies 28% (autocast casting fp32
weights to bf16 every step, residual adds), FlashAttention 8%, LayerNorm 7%, cross-entropy 3%.

### 2026-12-11: cost per token on Modal (A100, H100, L40S)

Script: [modal_bench.py](speedrun/modal_bench.py), one function per GPU. From the repo root:
`uv run modal run src/speedrun/modal_bench.py::bench_h100` (or `bench_a100`, `bench_l40s`).

Cost of the baseline's 492M tokens, training steps only:

| GPU ($/h) | eager B32 | eager B64 | eager B128 | compiled B32 | compiled B64 | compiled B128 |
|---|---|---|---|---|---|---|
| L40S ($1.95) | $0.60 | $0.69 | $0.73 | **$0.53** | $0.57 | $0.58 |
| A100 ($2.10) | $0.60 | $0.54 | $0.52 | $0.45 | $0.41 | **$0.39** |
| H100 ($3.95) | $0.59 | $0.53 | $0.50 | $0.41 | $0.37 | **$0.34** |

- **H100 compiled at B128 is the cheapest: 1.59M tok/s, $0.34 for the baseline's tokens (2× cheaper).**
  The hourly price is the highest but the throughput more than pays for it.
- `torch.compile`: 1.3–1.45× on A100 and H100, 1.14× on L40S, 1.06× on the 4060. Don't judge compile on
  the 4060.
- Bigger batches help the A100 and H100 and hurt the L40S.
- Fixed costs: container start to data loaded 5–7 s; compile 15–23 s (on an H100 that's about $0.02,
  20% of a $0.10 budget; caching compiled kernels on a Volume could cut it).
- The benchmark cost about $0.12.

### 2026-12-11: learning rate × batch size at equal tokens (H100)

Script: [sweep.py](speedrun/sweep.py); raw results:
[2026-12-11_lr_batch_sweep.jsonl](speedrun/results/2026-12-11_lr_batch_sweep.jsonl). From the repo root:
`uv run modal run src/speedrun/sweep.py::sweep --batch-size 32 --lrs 1e-3,2e-3,4e-3,8e-3`.

Setup: each run trains a fresh 8x512 on **49M tokens** (a tenth of the baseline) with its own full
schedule: warmup 5% of steps, cosine down to 0.1 × max_lr, AdamW as in the baseline, compiled. Val
loss is scored on the same 800 fixed val windows (410k tokens) for every run. Same seed, so the
same init.

Final val loss:

| max_lr | B32 (3000 steps) | B64 (1500 steps) | B128 (750 steps) |
|---|---|---|---|
| 1e-3 | 1.744 | 1.809 | 1.991 |
| 2e-3 | **1.740** | 1.779 | 1.904 |
| 4e-3 | 2.587 (unstable) | 1.838 | 2.385 (unstable) |
| 8e-3 | 3.494 (unstable) | 4.282 (unstable) | 4.216 (unstable) |

- **B32 wins at equal tokens.** Its best learning rate is anywhere in 1e-3–2e-3, the curve is flat
  there, so the baseline's 1e-3 was already fine: no free win from the learning rate alone.
- **Bigger batches lose more than they save.** At the best learning rate, B64 is +0.04 and B128
  +0.16 worse. B128 is only 17% cheaper per token ($0.34 vs $0.41 per 492M), nowhere near enough to
  make up for that. Caveat: at 49M tokens B128 gets just 750 steps; on longer runs the penalty may
  shrink. Use B32 for now, and check B64 again on longer runs.
- **Every batch size goes unstable at 4e-3 and above:** the loss stalls high (2.4–4.3) instead of
  falling. A ceiling at the same learning rate whatever the batch points at the architecture,
  not the batch. The usual fixes that let a model train at a higher learning rate: QK-norm, a longer
  warmup, lower AdamW β2, z-loss.
- A 49M-token run that decays to the end (1.744) beats the baseline at about the same tokens
  (≈1.80 at step 3000, its learning rate still near the top): **a short run needs its own decay.**
- The sweep cost **$0.58** (3 containers, about 3 minutes each). The first run in a container
  pays about 25 s for compiling; later runs reuse the cache (63 s → 37 s for B32).

What it means for $0.10: at B32 compiled on an H100 ($0.41 per 492M tokens, 1.33M tok/s), and keeping
about $0.03 for startup, compile and the final eval, $0.07 buys about **85M tokens (about 64 s of
training)**. So the recipe must reach 1.333 with **about 6× fewer tokens than the baseline**, harder
than the 3.4× the B128 throughput suggested, because B128 doesn't pay off at this size.

### 2026-12-11: QK-norm (H100, B32, 49M tokens)

Change: `GPTConfig(qk_norm=True)` in [gpt.py](gpt.py): an RMSNorm with a learned gain on each head's q
and k, before the q kᵀ / √d_head of attention. The `/ √d_head` keeps scores near 1 only while q and k
have entries near 1; QK-norm holds them there for the whole of training, so the scores stay bounded
however large W_Q and W_K grow. Off by default (old checkpoints and interp unchanged).

Script: `uv run modal run src/speedrun/sweep.py::sweep --lrs 2e-3,4e-3,8e-3,1.6e-2 --qk-norm`; raw
results: [2026-12-11_qk_norm_sweep.jsonl](speedrun/results/2026-12-11_qk_norm_sweep.jsonl). Same
setup as the sweep above (same tokens, schedule, seed, val windows).

| max_lr | without QK-norm | with QK-norm |
|---|---|---|
| 1e-3 | 1.744 | – |
| 2e-3 | **1.740** | 1.764 |
| 4e-3 | 2.587 (unstable) | 1.780 |
| 8e-3 | 3.494 (unstable) | 1.824 |
| 1.6e-2 | – | 1.820 |

- **QK-norm removes the instability completely:** it trains at up to 8× the learning rate that broke
  the plain model (1.6e-2 vs 4e-3 → 2.587).
- **But it doesn't make training faster.** Its best (1.764 at 2e-3) is slightly *worse* than the plain
  model's best (1.740), and higher learning rates still lose a little. So the attention logits were what
  broke, but they weren't what limited the loss. With AdamW something else caps the useful learning
  rate (embeddings, LayerNorm gains and biases all share the one lr).
- Slightly worse at 2e-3: normalized q and k start out with soft attention (scores ≤ √64 = 8 times the
  gains), so heads take a little longer to get sharp.
- Cost $0.21 (one container, 188 s).

Takeaway: keep QK-norm as a safety rail for the next changes (Muon and higher learning rates on the
matrices), not as a win on its own.

### 2026-12-11: Muon (H100, B32, 49M tokens, QK-norm on)

Change: [muon.py](speedrun/muon.py). Muon updates each 2-D weight matrix as a whole: Nesterov
momentum, then the update orthogonalized by 5 Newton-Schulz steps (every singular value pushed to about
1), so every direction of the matrix moves by the same amount. On Muon: the blocks' matrices (qkv split
into q, k, v; attention out; MLP in and out). On AdamW at 2e-3: embeddings, unembed, norm gains, biases.
No weight decay on the Muon matrices. Same schedule shape for both (warmup 5%, cosine to 0.1).

Script: `uv run modal run src/speedrun/sweep.py::sweep --lrs 0.01,0.02,0.04,0.08 --qk-norm --muon`;
raw results: [2026-12-11_muon_sweep.jsonl](speedrun/results/2026-12-11_muon_sweep.jsonl).

| Muon lr | val at 12M | 25M | 37M | 49M tokens |
|---|---|---|---|---|
| 0.01 | 2.121 | 1.848 | 1.696 | 1.595 |
| 0.02 | 2.130 | 1.856 | 1.703 | 1.597 |
| 0.04 | 2.118 | 1.846 | 1.695 | 1.593 |
| 0.08 | 2.113 | 1.838 | 1.693 | **1.589** |
| AdamW best (2e-3, no QK-norm) | 2.451 | 2.062 | 1.866 | 1.740 |

- **Muon is the first real win: 1.589 vs 1.740 at the same tokens.** The baseline only reached about
  1.59 at step 9000 (≈150M tokens), so at this horizon Muon needs **about 3× fewer tokens**.
- The lead is there from the first quarter (2.11 vs 2.45 at 12M tokens) and holds to the end.
- **Flat in the learning rate:** 0.01–0.08 all land within 0.006 of each other, still improving slightly at
  0.08. Try 0.16 next time, but there's little left to gain here.
- **The cost per step:** 46.2 s vs 39.0 s for 3000 AdamW steps (compile cached), so **about 18% slower per
  step** (about 2.4 ms of Newton-Schulz per step). Net cost per unit of loss is still far better. The
  overhead can be cut (compile `orthogonalize`, fewer Newton-Schulz steps).
- Cost $0.24 (one container, 221 s).

What it means for $0.10: at Muon's speed (15.4 ms per step at B32, about 1.06M tok/s), $0.07 of training
buys about 68M tokens. Muon is at 1.589 after 49M. The baseline needed 3.3× more tokens to go from
1.59 to 1.333, so if Muon keeps the same ratio it needs **about 150M tokens, about $0.20–0.25**. That's
about $0.70 → $0.25 so far; the next step is to measure it rather than extrapolate.

### 2026-12-11: Muon at 150M tokens (H100, B32, QK-norm, Muon lr 0.04)

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --tokens 149913600` (9150
steps); raw result: [2026-12-11_muon_150m.jsonl](speedrun/results/2026-12-11_muon_150m.jsonl).

| tokens | 37M | 75M | 112M | **150M (final, 800 windows)** |
|---|---|---|---|---|
| Muon, this run | 1.799 | 1.621 | 1.511 | **1.430** |
| baseline at the same tokens (step, from its run.log) | ≈1.90 (2.3k) | ≈1.72 (4.6k) | ≈1.62 (6.9k) | ≈1.58 (9.2k) |

(Quarter values: 100 val windows, ±0.01. The baseline's were taken mid-cosine of a 30k-step run, so
they're not decayed; compare final values, not curves.)

- **Did not reach 1.333: 1.430 at 150M tokens, $0.20 for the container.**
- The baseline reached 1.430 at about step 19,000 (≈311M tokens; run.log: 1.428 at 19,000), so here Muon needs **about 2.1× fewer
  tokens**. At 49M it was about 3×: **Muon's advantage shrinks as training gets longer.** It speeds up
  the early, fast-learning part most.
- At that ratio, 1.333 needs roughly 250–300M Muon tokens: **about $0.30–0.38**. So Muon alone takes
  $0.70 → about $0.35, not $0.10.
- Muon speed held: 164.8 s for 9150 steps (18 ms/step incl. the compile of the first run, ≈ 0.91M tok/s).

### 2026-12-11: WSD schedule and ReLU² on top of Muon (H100, B32, 49M tokens, QK-norm, Muon lr 0.04)

Changes:
- **WSD** (warmup-stable-decay, `sweep.py` `--variants wsd`): warmup 5% of steps, flat at the peak
  learning rate, then linear down to **0** over the last 30% (cosine: smoothly down to 0.1 × from the
  start).
- **ReLU²** (`GPTConfig(mlp_act='relu2')` in [gpt.py](gpt.py)): the MLP's activation squared. Negatives
  still 0 (sparse), small positives shrink, large ones grow: sharper detectors, smooth at 0.

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants base,wsd,relu2,wsd+relu2`;
raw results: [2026-12-11_wsd_relu2.jsonl](speedrun/results/2026-12-11_wsd_relu2.jsonl).

| variant | val at 12M | 25M | 37M | 49M tokens | vs base |
|---|---|---|---|---|---|
| base (cosine, ReLU) | 2.117 | 1.840 | 1.692 | 1.592 | – |
| WSD | 2.132 | 1.908 | 1.789 | 1.585 | −0.007 |
| ReLU² | 2.136 | 1.849 | 1.690 | 1.588 | −0.004 |
| **WSD + ReLU²** | 2.158 | 1.911 | 1.782 | **1.578** | **−0.014** |

- **The base run reproduced: 1.592 vs 1.593 earlier**, so run-to-run noise is about 0.001 and these gaps
  are real.
- **Both help, and they add up (a little better than the sum: −0.014 vs −0.011).**
- WSD's curve is worse for most of the run (1.79 vs 1.69 at 37M, since the learning rate stays at its
  peak) and wins it all back in the final 30% decay. So mid-run values say nothing about a WSD run's
  final loss. A bonus: one flat run can branch into decays at several lengths.
- What 0.014 is worth in tokens: between the two Muon runs (49M → 1.593, 150M → 1.430) loss falls about
  0.146 per e-fold of tokens, so 0.014 is about **10% fewer tokens**. Small, but free.
- ReLU² isn't slower per step (46.7 s vs 46.0 s for WSD alone; the 70 s run included a fresh compile).
- Cost $0.27 (one container, 243 s).

Running estimate: Muon alone ≈ $0.35 → with WSD + ReLU² **≈ $0.32**. Still about 3× from $0.10.

### 2026-12-11: model shape at equal cost (H100, B32, 64 s of training each)

Recipe for all: Muon lr 0.04 + QK-norm + WSD + ReLU². Shape = layers × d_model, heads of 64 dims. Each
shape first times 30 compiled steps, then trains a fresh model for as many steps as fit in **64 s**
(about what $0.10 leaves for training after fixed costs). So this is "lowest loss for the same money".

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants wsd+relu2 --shapes 8x512,6x512,4x512 --seconds 64`
(and `--shapes 8x384,8x640` in a second container); raw results:
[2026-12-11_shapes_64s.jsonl](speedrun/results/2026-12-11_shapes_64s.jsonl).

| shape | params | ms/step | steps in 64 s | tokens | val |
|---|---|---|---|---|---|
| **4×512** | 17.1M | 9.0 | 7106 | 116M | **1.506** |
| 6×512 | 23.4M | 12.4 | 5151 | 84M | 1.513 |
| 8×512 (baseline shape) | 29.7M | 15.5 | 4133 | 68M | 1.519 |
| 8×640 | 44.9M | 21.1 | 3039 | 50M | 1.545 |
| 8×384 | 17.5M | 16.1 | 3979 | 65M | 1.583 |

- **At this budget, fewer layers win, but only slightly:** 4 layers 1.506, 6 layers 1.513, 8 layers 1.519.
  4×512 reads 1.7× the tokens of 8×512 and that just outweighs the lost depth.
- **Narrower doesn't pay on an H100:** 8×384 is *not* faster than 8×512 (16.1 vs 15.5 ms/step; ±5%
  between machines), despite 40% fewer params. At this size a step is bound by per-layer overhead
  (kernel launches, Muon's per-matrix work), not by matmul FLOPs. So it loses capacity for nothing:
  1.583, the worst. **Step time scales with layers, not width.**
- **Bigger loses:** 8×640 reads only 50M tokens; its extra capacity can't be used in 64 s.
- (Each run's actual training time was 69–76 s: the 3 mid-run evals add about 5–10 s, the same for all.)
- Cost $0.53 (two containers).

**The important number: $0.10 of training now gets to about 1.506, not 1.333.** Using Muon's slope
(≈0.146 lower loss per e-fold of tokens), 1.506 → 1.333 needs about **3.3× more training: about 210 s,
≈$0.25–0.28 end to end**. Caveat: the best model grows with the budget, so at 210 s the 4-layer
advantage may vanish. Measure it at that length.

### 2026-12-11: time to target, 210 s of training (H100, B32, full recipe)

Muon lr 0.04 + QK-norm + WSD + ReLU², 4×512 and 8×512, each in its own container, `--seconds 210`;
raw results: [2026-12-11_210s.jsonl](speedrun/results/2026-12-11_210s.jsonl).

| shape | ms/step (this machine) | steps | tokens | val at ¼ | ½ | ¾ | **final** | container |
|---|---|---|---|---|---|---|---|---|
| 4×512 | 11.7 (9.0 last time) | 17902 | 293M | 1.730 | 1.622 | 1.558 | **1.412** | $0.26 |
| 8×512 | 25.7 (15.5 last time) | 8180 | 134M | 1.833 | 1.678 | 1.591 | **1.427** | $0.26 |

- **Neither reached 1.333.** The $0.25–0.28 estimate from the 64 s runs was wrong: it assumed the loss
  keeps falling at the same rate, and it doesn't.
- **4×512 runs out of capacity.** 2.5× the tokens of its 64 s run (116M → 293M) bought only 0.095
  (1.506 → 1.412). The baseline was at about 1.449 after the same 293M tokens, so on equal tokens the
  small model is now barely ahead. It's cheap per token, so it's still about 2× cheaper to 1.41 (baseline:
  about step 20,300 ≈ $0.47 on the A100), but it's unlikely to reach 1.333 at any reasonable budget.
  **The shallow-model win at 64 s does not carry over to longer runs**, as Chinchilla predicts.
- **8×512 got a slow machine:** 25.7 ms/step timed vs 15.5 before, so only 134M tokens. Even so, 1.427
  at 134M beats the earlier Muon + cosine run (1.430 at 150M), and the baseline needed about 313M tokens
  (step ≈19,100) for 1.427: **about 2.3× fewer tokens**. (Its actual training took 195 s, not 210: the
  machine sped up after the timing pass.)
- **Modal H100s vary a lot:** the same model took 9.0 vs 11.7 ms/step (4×512) and 15.5 vs 25.7 (8×512) on
  different machines. A cost number from one run has about ±30% (or worse) error. `sweep.py` now records
  `torch.cuda.get_device_name()` in each result, to tell variants (e.g. PCIe vs SXM) apart.

**Where this leaves the goal (measured, not extrapolated):** 8×512 + the full recipe needs about 2–2.3×
fewer tokens than the baseline for the same loss. On a normal-speed H100 (15.5 ms/step), 1.333 then
needs about 220–250M tokens ≈ 13.5–15k steps ≈ 210–240 s, **≈ $0.25–0.30 end to end**. On a slow
machine, up to 1.7× that. Progress: **$0.70 → about $0.28**, still roughly 3× from $0.10.

### 2026-12-11: making each step cheaper (H100 80GB HBM3, full recipe, 8×512)

Script: [step_bench.py](speedrun/step_bench.py) (`uv run modal run src/speedrun/step_bench.py::bench`);
raw results: [2026-12-11_step_bench.json](speedrun/results/2026-12-11_step_bench.json). Muon + QK-norm +
ReLU², B32, 100 timed steps per variant. `nvidia-smi` on this machine: **H100 80GB HBM3** (SXM, the
fast kind).

| variant | ms/step | tok/s | 250M tokens | vs A |
|---|---|---|---|---|
| A: as in `sweep.py` (model compiled, fp32 logits + loss outside) | 15.44 | 1.06M | $0.258 | – |
| B: A + loss inside the compiled graph | 15.33 | 1.07M | $0.257 | −1% |
| C: B + Muon's Newton-Schulz compiled (`Muon(compile_ns=True)`) | 14.26 | 1.15M | $0.239 | −8% |
| D: C with 4 Newton-Schulz steps, not 5 | 14.55 | 1.13M | $0.244 | (noise) |
| **E: C + CUDA graphs** (`torch.compile(mode='reduce-overhead')`) | **13.74** | 1.19M | **$0.230** | **−11%** |
| F: C at B64 (per token) | 25.85 / 2 | **1.27M** | $0.216 | −16% per token |

Where a step goes (C, each part synced, so it adds to a bit more than a real step):

| part | ms | share |
|---|---|---|
| get_batch | 0.52 | 3% |
| forward + loss | 4.03 | 25% |
| backward | 7.91 | 49% |
| clip grad norm | 0.66 | 4% |
| AdamW step | 0.37 | 2% |
| Muon step | 2.74 (3.23 uncompiled) | 17% |

- **The model itself is 74% of a step** (forward + backward ≈ 12 ms for ≈3.3 TFLOP, ≈ 28% of the
  H100's dense bf16 peak). That share only shrinks with lower-level work (fused kernels, FP8).
- **Muon is the biggest overhead: 2.7 ms for math worth about 0.2 ms.** The rest is per-matrix kernel
  launches (momentum and update for each of 48 matrices separately) and Python bookkeeping. Fix:
  `torch._foreach_*` for the momentum and updates, and compiling (or CUDA-graphing) the whole optimizer
  step. Should bring it to about 1 ms: **another ~10%.**
- Loss in the graph: no gain. 4 Newton-Schulz steps: no gain (the math isn't the cost).
- **Available now: C + E = −11% per step**, the same math (no change to the loss).
- **B64 is 16% cheaper per token than A**, so with CUDA graphs it would be ~20%, but with AdamW B64 lost
  0.04 at equal tokens. It needs its own loss test with Muon before it counts.
- Cost $0.12.

### 2026-12-11: faster Muon, fast path in the sweep, and B64 with Muon (H100 80GB HBM3)

Changes:
- [muon.py](speedrun/muon.py): `Muon(compile_step=True)` compiles the whole update (momentum,
  Newton-Schulz per bucket, weight update, for all 48 matrices) as one function; learning rates go in as
  a tensor, so a new lr each step needs no recompile. Eager, compiled-NS and compiled-step paths give
  the same weights up to bf16 rounding (checked over 5 steps on a small GPT).
- [sweep.py](speedrun/sweep.py): `fast=True` by default (`--no-fast` for the old path): the model under
  CUDA graphs (`torch.compile(mode='reduce-overhead')`) and `Muon(compile_step=True)`. Same math.

Raw results: [2026-12-11_fast_b64.jsonl](speedrun/results/2026-12-11_fast_b64.jsonl). 49M tokens, Muon +
QK-norm + WSD + ReLU², 8×512.

| run | val | vs B32 (1.578 before) |
|---|---|---|
| B32, fast path, Muon lr 0.04 | 1.580 | +0.002 (bf16 noise: the fast path keeps the math) |
| B64, Muon lr 0.04 | 1.601 | +0.021 |
| B64, Muon lr 0.08 | 1.618 | +0.038 |

- **B64 doesn't pay with Muon either.** +0.021 costs about 15% more tokens (at ≈0.146 per e-fold), which
  cancels B64's 16% cheaper tokens; a higher Muon lr makes it worse. **Stay at B32.**
- B64's steady speed (second run in its container, compile cached): 37.8 s for 49M tokens incl. evals.
- **Compile time got bigger with the fast path:** the first run in a container took 91.9 s vs 73.6 s
  on the old path. CUDA graphs and the compiled Muon step add about 20 s of compiling, on top of
  about 25 s already. In a one-shot speedrun that's billed: ≈45 s ≈ **$0.05, half of a $0.10 budget.**
  Fix: keep the compile cache on a Modal Volume (`TORCHINDUCTOR_CACHE_DIR` / torch's compile
  cache) so a run reuses the last run's kernels.
- B32 fast path, from the log's quarter timestamps (60 s, 71 s, 81 s, 92 s at steps 750/1500/2250/3000):
  about 10.5–11 s per 750 steps including one eval, **about 14 ms/step steady vs 15.4 on the old path
  (≈ −10%)**, and **about 48 s before step 750 is reached, nearly all compiling.**
- Cost $0.27 (two containers).

### 2026-12-11: tied embed/unembed (H100 80GB HBM3, B32, 49M tokens, full recipe)

Question: does sharing one matrix between `embed` and `unembed` (the `tie` variant, AdamW on
it, getting both gradients) lower the loss at equal tokens? The step time doesn't change (the
output matmul is the same); it drops 2.1M of 29.7M params.

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants wsd+relu2+tie`

| tokens | untied (fast_b64 run) | tied | Δ |
|---|---|---|---|
| 12M (val 100) | 2.150 | 2.127 | −0.023 |
| 25M (val 100) | 1.915 | 1.892 | −0.024 |
| 37M (val 100) | 1.781 | 1.767 | −0.014 |
| 49M (val 800) | 1.580 | **1.574** | −0.006 |

Tied learns faster early and the lead shrinks as training goes on: −0.006 at the end is about
4% fewer tokens (by the slope in the RoPE section below; I first said 1–2%), inside run-to-run
noise (one seed each). At 250M tokens it probably goes to
zero or turns into a loss, as the speedrun found. Not worth giving up the separate W_U that
interp reads (direct logit attribution, logit lens). **Keep untied.** ~$0.10.
Raw: [2026-12-11_tie.jsonl](speedrun/results/2026-12-11_tie.jsonl).

### 2026-12-11: RoPE and a shorter context (H100 80GB HBM3, one container, 49M tokens, full recipe)

Question: does RoPE (`GPTConfig.rope`: q and k rotated by position in each layer, no learned
pos_embed; these runs used half-split pairs (i, i + Dh/2), since switched to adjacent pairs
(2i, 2i+1) like the llm repo's apply_rope: the same model up to a fixed reordering of head dims) beat learned positions, and does training at 256
instead of 512 save money, since stories are short?

Story lengths (tokens, train): median 189, 75% 229, 90% 331, 95% 432; 19% over 256, 2.8% over
512. A 512 window from a story's start holds 2–3 stories, the later ones attending to unrelated
text.

How a shorter context is scored: the same 800 val windows of 512 tokens, read in chunks of
n_ctx overlapping by half (each token after the first chunk sees at least n_ctx/2 before it);
same tokens per step (B64 at 256). The baseline checkpoint scored this way: 1.357 at 512, 1.376
in 256 chunks, 1.603 in 128 chunks; part of that is chunks starting mid-story, which a model
trained on story-start windows never saw. So 'anywhere' trains on windows starting at any token.
`steady_ms`: ms per step after the first quarter (compiling over), evals left out.

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants wsd+relu2,wsd+relu2+rope,wsd+relu2+rope+c256,wsd+relu2+rope+c256+anywhere`

| variant | ctx | 12M | 25M | 37M | 49M (val 800) | steady ms/step |
|---|---|---|---|---|---|---|
| learned pos | 512 | 2.157 | 1.914 | 1.784 | 1.579 | 14.29 |
| **RoPE** | 512 | 2.058 | 1.855 | 1.746 | **1.554** | 14.96 |
| RoPE | 256 | 2.062 | 1.858 | 1.744 | 1.562 | 14.94 |
| RoPE, windows anywhere | 256 | 2.053 | 1.855 | 1.747 | 1.564 | 14.96 |

- **RoPE: −0.026**, ≈13–16% fewer tokens (the loss falls ≈0.15–0.19 per e-fold of tokens here:
  Muon 1.595 at 49M → 1.430 at 150M), for +4.7% per step: **≈10% cheaper.** The lead shrinks
  along the run (−0.10, −0.06, −0.04, −0.03), like tying's, so at 250M it may be smaller.
  The learned baseline reproduced (1.579 vs 1.580).
- **Context 256: no saving.** The step time didn't move (14.94 vs 14.96): at 512 tokens and 64-dim
  heads FlashAttention is a small part of the step. And the loss is +0.008 worse. Starting
  windows anywhere doesn't fix it (1.564). **Keep 512.**
- RoPE's +0.67 ms/step is the rotation on q and k in 8 layers, forward and backward; maybe
  fusable, small.

Check after switching to adjacent pairs (2i, 2i+1), same command with `--variants wsd+relu2+rope`
(another container): 2.048 / 1.847 / 1.735 / **1.546** (vs half-split 1.554), 14.64 ms/step
(vs 14.96, a different machine). As good or slightly better; the −0.007 is about seed-noise
size. Raw: [2026-12-11_rope_interleaved.jsonl](speedrun/results/2026-12-11_rope_interleaved.jsonl), ~$0.10.

**Keep RoPE.** Interp cost: no W_pos; position lives in q·k (attention patterns still readable).
~$0.32. Raw: [2026-12-11_rope_ctx.jsonl](speedrun/results/2026-12-11_rope_ctx.jsonl).

### 2026-12-11: GPT-2 speedrun tricks (H100 80GB HBM3, one container, 49M tokens, recipe R = Muon + WSD + ReLU² + RoPE)

Question: which of RMSNorm, logit soft-cap (30), U-net skips, value embeddings (2 tables: blocks
0, 1 and 6, 7) pay here, alone and stacked? `steady_ms`: ms/step after compiling, evals left out.

`R=wsd+relu2+rope; uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants $R,$R+rmsnorm,$R+softcap,$R+unet,$R+valemb,$R+rmsnorm+softcap+unet+valemb`

| variant | params | 12M | 25M | 37M | 49M (val 800) | Δ | ms/step |
|---|---|---|---|---|---|---|---|
| R | 29.4M | 2.059 | 1.848 | 1.737 | 1.547 | | 14.71 |
| + RMSNorm | 29.4M | 2.053 | 1.849 | 1.737 | 1.547 | +0.001 | 14.72 |
| + soft-cap 30 | 29.4M | 2.043 | 1.840 | 1.727 | 1.544 | −0.003 | 15.61 |
| **+ U-net skips** | 29.4M | 2.058 | 1.841 | 1.721 | **1.535** | **−0.012** | 14.95 |
| + value embeds | 33.6M | 2.054 | 1.840 | 1.731 | 1.545 | −0.002 | **39.63** |
| all four | 33.6M | 2.059 | 1.831 | 1.714 | 1.529 | −0.018 | 40.25 |

- R reproduced (1.547 vs 1.546 in the interleaved RoPE check): noise between containers is small.
- **U-net skips: keep.** −0.012 ≈ 7% fewer tokens for +1.6% per step: ≈5% cheaper. The lead
  grows along the run (−0.007 at 25M, −0.016 at 37M) instead of shrinking.
- RMSNorm: nothing, loss or speed (compile already fuses LayerNorm). Keep LayerNorm.
- Soft-cap: −0.003 (noise) for +6% per step (tanh over [B T 4097] logits, forward and
  backward). Drop.
- Value embeddings: −0.002. Drop. The "2.7× slower step" was **not** value embeddings: by the
  5th model in one process, torch.compile hit dynamo's recompile_limit (8) for GPT.forward and
  fell back to eager (log: `hit config.recompile_limit (8)`), so runs 5 and 6 timed eager code.
  Their losses stand; their ms/step don't. Fixed: `torch._dynamo.reset()` at the start of each
  run_one. Other sweeps checked: no run's time jumps like this.
- Probe ([profile_embed.py](speedrun/profile_embed.py), RTX 4060, B16, compiled, no CUDA graphs):
  an embedding forward + backward alone (4097×512, 8192 tokens) is 0.18 ms, real batches no
  slower than uniform random ones (1263 distinct tokens, the commonest 489 times: no atomic
  pile-up). In the model's forward + backward, embedding-backward kernels are 0.30 ms of 80 ms
  (0.4%), 0.75 ms with 2 value embeds; the whole step +10% with them. **The main embedding
  costs nothing worth chasing.**
- Fix checked (4060, 6 runs of a 4×256 model in one process): no `recompile_limit`; ms/step R
  13.47, +unet 13.43, +softcap 14.15, +valemb 13.94, +rmsnorm 13.27, +unet+valemb 14.09. Value
  embeds really cost ≈3–4% per step, not 170%; with −0.002 they still don't pay.
- Pairing note (the user's question): skips go 0→7, 1→6, 2→5, and 3→4. The last isn't a real
  skip: block 4's input already is block 3's output, so it only scales the residual by
  (1 + w).

~$0.65 (the slow value-embed runs). Raw: [2026-12-11_tricks.jsonl](speedrun/results/2026-12-11_tricks.jsonl).

### 2026-12-11: 200M tokens, full recipe: target reached (H100 80GB HBM3, two containers)

Question: does the recipe reach the baseline's loss with 200M tokens instead of 492M, and what does
it cost? Two recipes, each in its own container, saving states for branching (below).

- all four: Muon + WSD + ReLU² + RoPE + U-net + value embeds + RMSNorm + soft-cap (33.6M params)
- U-net only: Muon + WSD + ReLU² + RoPE + U-net (29.4M params)

`uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants <recipe> --tokens 200000000 --save <name> --save-at 100,120,140`
(B32 × 512, 12,207 steps, decay from step 8,544 = 140M tokens.)

| recipe | 50M | 100M | 150M | 200M (val 800) | steady ms/step | to step 10 | container |
|---|---|---|---|---|---|---|---|
| all four | 1.679 | 1.557 | 1.487 | **1.3406** | 14.95 | 35.7 s | 237 s, $0.26 |
| U-net only | 1.680 | 1.563 | 1.492 | **1.3413** | 14.82 | 54.7 s | 257 s, $0.28 |

The same metric for the baseline checkpoint (800 story-start windows): **1.357**. Both beat it.

Checked the other way, with train.py's kind of eval (random story-start windows, here 400
batches × 32, the same windows for each model, ±0.003 standard error each, much less for the
paired differences):

| model | tokens | val |
|---|---|---|
| baseline (`tinystories_2026-11-29_01-38-50`) | 492M | 1.342 |
| all four | 200M | 1.327 |
| U-net only | 200M | 1.326 |

The baseline's "1.333" was its best of 60 evals of 50 random batches each: a lucky draw. Measured
with many more windows it is 1.342, and **both 200M runs beat it by ≈0.015.**

- **Goal reached at 2.46× fewer tokens: $0.26–0.28 per container vs $0.70.** Of that, training is
  12,207 × 14.9 ms = 182 s = **$0.20**; the rest is startup, compiling (36–55 s) and evals.
- At 200M the extra three tricks are worth nothing over U-net alone (−0.0007 / +0.0015): keep
  the simpler U-net recipe (also better for interp: no value-embedding path, LayerNorm).
- 1.341 is 0.016 below the target, so fewer tokens should do: branch decays from the saved
  states (state_99M → a 143M-token run, state_119M → 171M) find out, each ≈$0.10.
- Compile cache: **didn't help.** The cache check (all four, 49M tokens, a new container after the
  cache was filled) took 47.7 s to step 10, vs 35.7 s for the container that filled it. Files are
  on the Volume (`inductor/`, `triton/`); why they aren't used is open. Its loss: 1.531 (1.529
  before).

Saved (Volume `llm-interp-runs`; `checkpoint.pt` and `result.json` pulled to `runs/<name>/`):
`speedrun_200m/`, `speedrun_200m_unet/`, each with state_99M.pt, state_119M.pt, state_139M.pt.
~$0.66 for the three containers. Raw: [2026-12-11_200m.jsonl](speedrun/results/2026-12-11_200m.jsonl).

### 2026-12-11: WSD branch decays: fewest tokens that match the baseline (H100, U-net recipe)

Question: is 200M more than needed? Branches resume the U-net run's flat-phase states and decay
straight away (`--resume runs/speedrun_200m_unet/state_<n>M.pt`, `--tokens` set so the decay
starts at the saved step), giving the end of a shorter WSD run for the price of its last 30%.
(A run from scratch would have a slightly shorter warmup: 435 or 523 steps vs 610.)

| total tokens | from state | sweep val (800) | train.py-style val (12.8k windows) | vs baseline, paired | container |
|---|---|---|---|---|---|
| 143M | 99M | 1.377 | 1.3615 | +0.0193 ± 0.0003 | 79 s, $0.09 |
| **171M** | 119M | **1.357** | **1.3411** | **−0.0010 ± 0.0003** | 86 s, $0.09 |
| 200M | (full run) | 1.341 | 1.3259 | −0.0163 ± 0.0003 | 257 s, $0.28 |
| baseline, 492M | | 1.357 | 1.3422 | | $0.70 |

- **171M tokens is the threshold: it matches the baseline** (−0.001, just past it), 143M doesn't.
  2.9× fewer tokens than the baseline.
- A 171M run from scratch: 10,463 steps × 14.65 ms = 153 s of training = **$0.17**, plus
  startup/compile/evals ≈ $0.04–0.06 → **≈ $0.21–0.23 per run**, vs $0.70.
- `to_step10_s` 24.7 s in both branch containers (vs 35.7 / 54.7 s in the 200M runs): maybe the
  compile cache helping a little; the `cache` counters in results (added after these launched)
  will say.

~$0.18. Raw: [2026-12-11_branches.jsonl](speedrun/results/2026-12-11_branches.jsonl); models in
`runs/speedrun_143m_unet/`, `runs/speedrun_171m_unet/`.

### 2026-12-11: decay length and shape at 171M tokens (H100, U-net recipe, branches)

Question: is a 30% linear decay the right cool-down? Four more branches of the U-net run, all
ending at 171M tokens (10,463 steps), each resumed at the saved state where its decay starts
(`--decay-frac`, `--decay-shape` in sweep.py; 'sqrt' is 1 − √progress). Schedules plotted in
prac.ipynb.

| decay | shape | from | sweep val (800) | train.py-style, paired vs baseline | container |
|---|---|---|---|---|---|
| 30% (reference) | linear | state_119M | 1.3567 | −0.0010 ± 0.0003 | $0.09 |
| **42%** | **linear** | state_99M | **1.3548** | **−0.0029** | $0.09 |
| 18% | linear | state_139M | 1.3621 | +0.0044 | $0.05 |
| 30% | sqrt | state_119M | 1.3562 | −0.0016 | $0.07 |
| 42% | sqrt | state_99M | 1.3562 | −0.0016 | $0.09 |

- **Longer decay helps a little:** 42% linear −0.0019 vs 30% (≈1% fewer tokens); 18% clearly
  worse. sqrt ≈ linear at 30%, worse than linear at 42%. Use **42% linear** from now on.
  Small: the decay is not where the rest of the cost will come from.
- **Compile cache works now:** all four containers loaded every graph from the Volume
  (`fxgraph_cache_hit` 4, `autograd_cache_hit` 3, no misses) and reached step 10 in 8.8–11.5 s,
  vs 36–55 s compiling. Why the earlier 49M cache check missed is unclear (it ran right after
  the filling run's commit). Startup + compile is now ≈ $0.015 a run, not ≈ $0.05.
- (A2's steady 21.7 ms is a measuring artifact of a short run: few steps after its first eval.)

So a 171M run with a 42% decay: 153 s of training ($0.17) + ≈ $0.02–0.03 overhead ≈ **$0.19–0.20**.
~$0.31. Raw: [2026-12-11_decay.jsonl](speedrun/results/2026-12-11_decay.jsonl).

## Where this leaves the goal

- Systems: $0.70 → $0.34 for the same tokens.
- So the recipe must reach 1.333 with **about 3.4× fewer tokens** (about 145M instead of 492M).
- Catch: B128 means 4× fewer optimizer steps for the same tokens. The learning rate has to be
  retuned for it, and a bigger batch can need more tokens to reach the same loss. Tune batch size and
  learning rate together.

Update after the sweep: B128 loses too much at equal tokens, so the operating point is B32
($0.41 per 492M), and the recipe needs about 6× fewer tokens (see the sweep's section above).

## Next

1. ~~Learning-rate × batch-size sweep~~ done 2026-12-11: B32, lr 1e-3–2e-3; unstable at 4e-3 and above.
2. ~~QK-norm~~ done 2026-12-11: stable up to lr 1.6e-2 but no faster (best 1.764 vs 1.740). Keep it as a
   safety rail.
3. ~~Muon~~ done 2026-12-11: **1.589 vs 1.740 at 49M tokens** (about 3× fewer tokens), lr flat over
   0.01–0.08, 18% slower per step.
3b. ~~150M-token Muon run~~ done 2026-12-11: 1.430, not 1.333. About 2.1× fewer tokens than the
   baseline at that loss (3× at 49M): Muon alone ≈ $0.35. The rest has to come from stacking more changes.
3c. ~~Step-time overhead, first pass~~ done 2026-12-11: compiled Newton-Schulz + CUDA graphs = −11% per step;
   4 Newton-Schulz steps and loss-in-graph: no gain. Muon still 2.7 ms of a 14 ms step: foreach + compile
   the whole optimizer step next (≈ −10% more). B64 with Muon: 16% cheaper per token, loss untested.
3d. ~~Compiled Muon step + fast path in the sweep; B64 with Muon~~ done 2026-12-11: fast path keeps the loss
   (1.580 vs 1.578); B64 +0.021 → no gain, stay B32. New cost: compile ≈45 s per container (≈$0.05).
3e. Compile cache on a Modal Volume, so a run doesn't pay ≈45 s of compiling. Then measure the fast
   path's real step time and the 250M-token run.
4. ~~WSD schedule~~ and ~~ReLU²~~ done 2026-12-11: −0.007 and −0.004, together −0.014 (≈10% fewer tokens).
5. ~~Architecture: RoPE; shorter context~~ done 2026-12-11: RoPE −0.026 at 49M for +4.7% per step
   (≈10% cheaper), keep; context 256 no faster and +0.008, keep 512. Tied embed/unembed −0.006,
   noise, keep untied.
5b. ~~Speedrun tricks~~ done 2026-12-11: U-net skips −0.012 (≈5% cheaper), keep; RMSNorm,
   soft-cap, value embeddings no gain. (The value-embed runs' 2.7× slower step was
   torch.compile falling back to eager after 8 recompiles in one process; fixed in sweep.py.)
6. ~~Model size at equal cost (64 s)~~ done 2026-12-11: 4×512 1.506 < 6×512 1.513 < 8×512 1.519; narrower
   is no faster on an H100, bigger loses. $0.10 of training reaches about 1.506.
6b. ~~Time-to-target, 210 s~~ done 2026-12-11: 4×512 1.412 (out of capacity), 8×512 1.427 on a slow
   machine (134M tokens). Neither reached 1.333; current recipe ≈ $0.25–0.30.
7. Evals in the speedrun: one large eval at the end, plus a few late checks to stop early.
