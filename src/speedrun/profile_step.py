"""Where a TinyStories 8x512 training step spends its time: data, step (eager and compiled),
eval, snapshot. Results: src/notes.md, 2026-12-11.

    uv run python src/speedrun/profile_step.py [timed steps, default 50]
"""

import sys
import time

import torch

t_import = time.perf_counter()
from data import get_batch, tinystories_splits  # noqa: E402
from gpt import GPT, GPTConfig  # noqa: E402
from train import batch_loss, estimate_loss, save_snapshot  # noqa: E402

torch.manual_seed(0)
torch.set_float32_matmul_precision('high')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50


def timed(fn, n, sync=True):
    for _ in range(5):  # warmup
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


t = time.perf_counter()
data = tinystories_splits()
print(f'load data: {time.perf_counter() - t:.2f}s  (imports {t - t_import:.2f}s)')

cfg = GPTConfig(d_vocab=4097, n_ctx=512, d_model=512, n_heads=8, n_layers=8, tie_embed=False)


def make(compiled=False):
    m = GPT(cfg).cuda().train()
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.95), fused=True)
    return m, params, opt


def batch(bs):
    return get_batch(data.train, batch_size=bs, n_ctx=512, starts=data.train_starts)


print(f'get_batch B32 (CPU + copy): {timed(lambda: batch(32), N) * 1e3:.1f} ms')


def step_fn(model, params, opt, bs, fresh_batch, loss_fn=batch_loss):
    xy = batch(bs)

    def step():
        x, y = batch(bs) if fresh_batch else xy
        loss = loss_fn(model, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    return step


def flops_per_step(bs):
    n = sum(p.numel() for p in GPT(cfg).parameters()) - 512 * 512  # minus pos embed
    attn = 12 * cfg.n_layers * cfg.d_model * 512  # per token, fwd+bwd, causal ignored
    return bs * 512 * (6 * n + attn)


PEAK_4060 = 121e12 / 2  # dense bf16 ~60 TFLOPs (fp32 accumulate) on a 4060
model, params, opt = make()
for bs in (32,):
    for fresh in (False, True):
        s = timed(step_fn(model, params, opt, bs, fresh), N)
        tok = bs * 512 / s
        print(
            f'eager  B{bs} {"fresh batch" if fresh else "same batch "}: {s * 1e3:6.1f} ms/step'
            f'  {tok / 1e3:6.0f}k tok/s  MFU {flops_per_step(bs) / s / PEAK_4060:.0%}'
        )

# eval and snapshot costs, as main.py runs them (eval_iters 50, both splits)
s_eval = timed(lambda: estimate_loss(model, data, batch_size=32, n_iters=50), 2)
print(f'one eval (2 x 50 batches): {s_eval:.2f}s')
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    s_snap = timed(lambda: save_snapshot(Path(d), model, step=0), 3)
print(f'one snapshot save: {s_snap * 1e3:.0f} ms')

# compiled
del model, params, opt
torch.cuda.empty_cache()
model, params, opt = make()
t = time.perf_counter()
cmodel = torch.compile(model)
step = step_fn(cmodel, params, opt, 32, True)
step()
torch.cuda.synchronize()
print(f'compile (first step): {time.perf_counter() - t:.1f}s')
for bs in (32, 64):
  try:
    s = timed(step_fn(cmodel, params, opt, bs, True), N)
    print(
        f'compiled B{bs} fresh batch: {s * 1e3:6.1f} ms/step  {bs * 512 / s / 1e3:6.0f}k tok/s'
        f'  MFU {flops_per_step(bs) / s / PEAK_4060:.0%}'
    )
  except torch.OutOfMemoryError:
    print(f'compiled B{bs}: out of memory')
print(f'peak memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
