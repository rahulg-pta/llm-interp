"""Why value embeddings made the step 2.7x slower (2026-12-11 tricks run), and what the main
embedding's backward costs.

1. Embedding backward alone: a 4097 x 512 table, the gradient of B x T looked-up rows added
   back into it. Real TinyStories batches (frequent tokens repeat) vs uniform random tokens,
   eager and compiled.
2. The training forward + backward of the recipe with and without value embeddings, under
   torch.profiler: the top CUDA kernels, and the time in embedding-backward kernels.

Run from src/: uv run python -m speedrun.profile_embed [--batch-size 32]
"""

import argparse
import time

import torch
import torch.nn.functional as F

from data import get_batch, tinystories_splits
from gpt import GPT, GPTConfig
from train import batch_loss


def time_it(fn, n=30) -> float:
    """ms per call, after 5 warm-up calls."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def embed_alone(data, batch_size: int) -> None:
    table = torch.nn.Embedding(4097, 512).cuda()
    x_real, _ = get_batch(data.train, batch_size=batch_size, n_ctx=512, starts=data.train_starts)
    x_rand = torch.randint(0, 4097, x_real.shape, device='cuda')
    counts = torch.bincount(x_real.flatten(), minlength=4097)
    print(
        f'real batch: {x_real.numel()} tokens, {int((counts > 0).sum())} distinct;'
        f' most frequent token {int(counts.max())} times'
    )
    g = torch.randn(*x_real.shape, 512, device='cuda')

    def step(fwd, x):
        def run():
            table.weight.grad = None
            fwd(x).backward(g)
        return run

    compiled = torch.compile(table)
    for name, fwd in (('eager', table), ('compiled', compiled)):
        for kind, x in (('real', x_real), ('random', x_rand)):
            print(f'  embedding fwd+bwd, {name:8} {kind:6}: {time_it(step(fwd, x)):.3f} ms')


def profile_model(data, batch_size: int, value_embeds: int) -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(
        d_vocab=4097, n_ctx=512, d_model=512, n_heads=8, n_layers=8, tie_embed=False,
        qk_norm=True, mlp_act='relu2', rope=True, unet=True, value_embeds=value_embeds,
    )
    model = GPT(cfg).cuda().train()
    fwd = torch.compile(model)
    x, y = get_batch(data.train, batch_size=batch_size, n_ctx=512, starts=data.train_starts)

    def run():
        model.zero_grad(set_to_none=True)
        batch_loss(fwd, x, y).backward()

    ms = time_it(run, n=10)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            run()
        torch.cuda.synchronize()
    events = [e for e in prof.key_averages() if e.device_time_total > 0]
    events.sort(key=lambda e: -e.device_time_total)
    total = sum(e.device_time_total for e in events) / 5 / 1e3
    print(f'\nvalue_embeds={value_embeds}: fwd+bwd {ms:.2f} ms/step, kernels {total:.2f} ms')
    for e in events[:8]:
        print(f'  {e.device_time_total / 5 / 1e3:7.3f} ms  {e.key[:110]}')
    emb = [e for e in events if 'embedding' in e.key.lower() or 'index_put' in e.key.lower()
           or 'scatter' in e.key.lower()]
    emb_ms = sum(e.device_time_total for e in emb) / 5 / 1e3
    print(f'  embedding-backward-like kernels: {emb_ms:.3f} ms ({emb_ms / total:.0%})')


def main(batch_size: int = 32) -> None:
    torch.set_float32_matmul_precision('high')
    data = tinystories_splits()
    print(torch.cuda.get_device_name())
    embed_alone(data, batch_size)
    for n in (0, 2):
        profile_model(data, batch_size, n)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=32)
    main(p.parse_args().batch_size)
