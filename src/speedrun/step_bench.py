"""Step time of the full recipe (8x512, Muon + QK-norm + ReLU², B32) on an H100, one fix at a
time, plus where a step's time goes. Results: src/notes.md.

From the repo root:

    uv run modal run src/speedrun/step_bench.py::bench

Locally (the 4060), the same with fewer timed steps:

    uv run python src/speedrun/step_bench.py
"""

import time

import modal

R = '/root/llm-interp'
REQS = 'cache/modal_requirements.txt'  # written by the repo's modal_app.py
H100_PER_S = 3.95 / 3600
N_CTX = 512


def _bench(n_timed: int = 100) -> list[dict]:
    import subprocess

    import torch

    from data import get_batch, tinystories_splits
    from gpt import GPT, GPTConfig
    from speedrun.muon import Muon
    from train import batch_loss

    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout, flush=True)
    torch.set_float32_matmul_precision('high')
    data = tinystories_splits()
    cfg = GPTConfig(
        d_vocab=4097, n_ctx=N_CTX, d_model=512, n_heads=8, n_layers=8, tie_embed=False,
        qk_norm=True, mlp_act='relu2',
    )

    def build(compile_ns: bool, ns_steps: int = 5):
        torch.manual_seed(0)
        model = GPT(cfg).cuda().train()
        named = list(model.named_parameters())
        params = [p for _, p in named]
        in_blocks = {id(p) for n, p in named if n.startswith('blocks.') and p.dim() == 2}
        adam = [p for p in params if id(p) not in in_blocks]
        qkv = [p for n, p in named if n.endswith('attn.qkv.weight')]
        rest = [p for n, p in named if id(p) in in_blocks and not n.endswith('attn.qkv.weight')]
        adamw = torch.optim.AdamW(
            [
                {'params': [p for p in adam if p.dim() >= 2], 'weight_decay': 0.1},
                {'params': [p for p in adam if p.dim() < 2], 'weight_decay': 0.0},
            ],
            lr=2e-3,
            betas=(0.9, 0.95),
            fused=True,
        )
        muon = Muon(
            [{'params': qkv, 'split': 3}, {'params': rest}],
            lr=0.04,
            ns_steps=ns_steps,
            compile_ns=compile_ns,
        )
        return model, params, adamw, muon

    def variant(name, *, loss_in_graph, compile_ns, mode=None, bs=32, ns_steps=5):
        import gc

        gc.collect()  # the previous variant's model and optimizer state
        torch.cuda.empty_cache()
        model, params, adamw, muon = build(compile_ns, ns_steps)
        if loss_in_graph:
            loss_fn = torch.compile(lambda x, y: batch_loss(model, x, y), mode=mode)
        else:
            fwd = torch.compile(model, mode=mode)
            loss_fn = lambda x, y: batch_loss(fwd, x, y)  # noqa: E731

        def step():
            x, y = get_batch(data.train, batch_size=bs, n_ctx=N_CTX, starts=data.train_starts)
            loss = loss_fn(x, y)
            adamw.zero_grad(set_to_none=True)
            muon.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            adamw.step()
            muon.step()

        t = time.perf_counter()
        for _ in range(15):
            step()
        torch.cuda.synchronize()
        warm = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(n_timed):
            step()
        torch.cuda.synchronize()
        s = (time.perf_counter() - t) / n_timed
        tok_s = bs * N_CTX / s
        cost = 250e6 / tok_s * H100_PER_S
        print(
            f'{name:44s} {s * 1e3:6.2f} ms/step  {tok_s / 1e6:5.2f}M tok/s'
            f'  250M tokens: ${cost:.3f}  (warmup {warm:.0f}s)',
            flush=True,
        )
        return {'variant': name, 'ms_step': round(s * 1e3, 2), 'tok_s': round(tok_s), 'warm_s': round(warm, 1)}

    def breakdown(*, compile_ns: bool):
        """Each part of a step on its own, synced, with the loss in the graph."""
        model, params, adamw, muon = build(compile_ns)
        loss_fn = torch.compile(lambda x, y: batch_loss(model, x, y))
        parts: dict[str, float] = {}

        def timed(name, fn):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            parts[name] = parts.get(name, 0) + time.perf_counter() - t
            return out

        for i in range(15 + n_timed):
            if i == 15:
                parts.clear()
            x, y = timed(
                'get_batch',
                lambda: get_batch(data.train, batch_size=32, n_ctx=N_CTX, starts=data.train_starts),
            )
            loss = timed('forward + loss', lambda: loss_fn(x, y))
            adamw.zero_grad(set_to_none=True)
            muon.zero_grad(set_to_none=True)
            timed('backward', lambda: loss.backward())
            timed('clip grad norm', lambda: torch.nn.utils.clip_grad_norm_(params, 1.0))
            timed('AdamW step', lambda: adamw.step())
            timed('Muon step', lambda: muon.step())
        total = sum(parts.values())
        print(f'breakdown (compile_ns={compile_ns}), synced, per step:', flush=True)
        for k, v in parts.items():
            print(f'  {k:16s} {v / n_timed * 1e3:6.2f} ms  {v / total:5.1%}', flush=True)
        return {k: round(v / n_timed * 1e3, 2) for k, v in parts.items()}

    out = [
        variant('A  current (model compiled, loss outside)', loss_in_graph=False, compile_ns=False),
        variant('B  A + loss inside the compiled graph', loss_in_graph=True, compile_ns=False),
        variant('C  B + Muon Newton-Schulz compiled', loss_in_graph=True, compile_ns=True),
        variant('D  C + 4 Newton-Schulz steps (not 5)', loss_in_graph=True, compile_ns=True, ns_steps=4),
        variant(
            'E  C + CUDA graphs (reduce-overhead)',
            loss_in_graph=True,
            compile_ns=True,
            mode='reduce-overhead',
        ),
        variant('F  C at B64', loss_in_graph=True, compile_ns=True, bs=64),
    ]
    out.append({'breakdown_eager_ns': breakdown(compile_ns=False)})
    out.append({'breakdown_compiled_ns': breakdown(compile_ns=True)})
    out.append({'gpu': torch.cuda.get_device_name()})
    return out


if modal.is_local():
    import os

    if os.path.exists('pyproject.toml'):  # launched from the repo root
        image = (
            modal.Image.debian_slim(python_version='3.15')
            .apt_install('tzdata')
            .uv_pip_install(requirements=[REQS])
            .env({'PYTHONUNBUFFERED': '1', 'TZ': 'Asia/Kolkata'})
            .add_local_dir(
                'src', f'{R}/src', ignore=['**/__pycache__', '**/*.ipynb', 'scratch.py']
            )
            .add_local_dir('tokenizer', f'{R}/tokenizer')
        )
    else:
        image = modal.Image.debian_slim()
else:
    image = modal.Image.debian_slim()
app = modal.App('llm-interp-step-bench', image=image)


@app.function(gpu='H100', volumes={f'{R}/data': modal.Volume.from_name('llm-interp-data')}, timeout=1200)
def bench():
    import json
    import os
    import sys

    t = time.time()
    sys.path.insert(0, f'{R}/src')
    os.chdir(R)
    out = _bench()
    print('RESULT ' + json.dumps(out), flush=True)
    s = time.time() - t
    print(f'container ran {s:.0f}s, ~${s * H100_PER_S:.3f}', flush=True)


if __name__ == '__main__':
    _bench(n_timed=20)
