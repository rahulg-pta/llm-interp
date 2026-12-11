"""Cost per token of the TinyStories 8x512 step on Modal GPUs: eager and compiled, B32/64/128,
each priced as the baseline run's 492M tokens. Results: src/notes.md, 2026-12-11 (~$0.12 for all
three).

From llm-interp/ (the image paths are relative to it; cache/modal_requirements.txt comes from
modal_app.py, so launch that once first):

    uv run modal run src/speedrun/modal_bench.py::bench_h100   # or bench_a100, bench_l40s
"""

import time

T_IMPORT = time.time()
import modal  # noqa: E402

R = '/root/llm-interp'
REQS = 'cache/modal_requirements.txt'  # written by the repo's modal_app.py

image = (
    modal.Image.debian_slim(python_version='3.15')
    .apt_install('tzdata')
    .uv_pip_install(requirements=[REQS])
    .env({'PYTHONUNBUFFERED': '1', 'TZ': 'Asia/Kolkata', 'FORCE_COLOR': '1', 'SHOW_STYLE': 'G'})
    .add_local_dir('src', f'{R}/src', ignore=['**/__pycache__', '**/*.ipynb', 'scratch.py'])
    .add_local_dir('tokenizer', f'{R}/tokenizer')
)
data = modal.Volume.from_name('llm-interp-data')
app = modal.App('llm-interp-bench', image=image)
PRICE = {'A100-40GB': 2.10, 'H100': 3.95, 'L40S': 1.95}
BASELINE_TOKENS = 30000 * 32 * 512


def _bench(gpu: str):
    t_start = time.time()
    import os
    import subprocess
    import sys

    sys.path.insert(0, f'{R}/src')
    os.chdir(R)
    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
    import torch

    from data import get_batch, tinystories_splits
    from gpt import GPT, GPTConfig
    from train import batch_loss

    torch.set_float32_matmul_precision('high')
    d = tinystories_splits()
    cfg = GPTConfig(d_vocab=4097, n_ctx=512, d_model=512, n_heads=8, n_layers=8, tie_embed=False)
    print(f'torch {torch.__version__}; startup to data loaded: {time.time() - t_start:.1f}s')
    price = PRICE[gpu]
    rows = []
    for compiled in (False, True):
        model = GPT(cfg).cuda().train()
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.95), fused=True)
        fwd = torch.compile(model) if compiled else model
        for bs in (32, 64, 128):

            def step():
                x, y = get_batch(d.train, batch_size=bs, n_ctx=512, starts=d.train_starts)
                loss = batch_loss(fwd, x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            t = time.perf_counter()
            for _ in range(5):
                step()
            torch.cuda.synchronize()
            warm = time.perf_counter() - t
            n = max(10, 640 // bs)  # ~20k sequences' worth of timing at B32
            t = time.perf_counter()
            for _ in range(n):
                step()
            torch.cuda.synchronize()
            s = (time.perf_counter() - t) / n
            tok_s = bs * 512 / s
            run_cost = BASELINE_TOKENS / tok_s * price / 3600
            rows.append((compiled, bs, s, tok_s, run_cost, warm))
            print(
                f'{gpu:10s} {"compiled" if compiled else "eager   "} B{bs:<4d} {s * 1e3:7.1f} ms/step'
                f'  {tok_s / 1e3:6.0f}k tok/s  baseline-run tokens: ${run_cost:.3f}'
                f'  (warmup {warm:.1f}s)  mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB'
            )
        del model, opt, fwd
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print(f'{gpu}: function ran {time.time() - t_start:.0f}s, ~${(time.time() - t_start) * price / 3600:.3f}')
    return rows


@app.function(gpu='A100-40GB', volumes={f'{R}/data': data}, timeout=900)
def bench_a100():
    return _bench('A100-40GB')


@app.function(gpu='H100', volumes={f'{R}/data': data}, timeout=900)
def bench_h100():
    return _bench('H100')


@app.function(gpu='L40S', volumes={f'{R}/data': data}, timeout=900)
def bench_l40s():
    return _bench('L40S')
