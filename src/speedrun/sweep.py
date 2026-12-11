"""Learning rate x batch size sweep at equal tokens: each run trains the 8x512 TinyStories GPT
on the same number of tokens with its own full schedule (warmup 5% of steps, cosine down to a
tenth), compiled, then scores it on the same fixed val windows. Results: src/notes.md.

From the repo root, one H100 container per batch size, its learning rates one after another
(startup and compile paid once):

    uv run modal run src/speedrun/sweep.py::sweep --batch-size 32 --lrs 1e-3,2e-3,4e-3,8e-3
    uv run modal run src/speedrun/sweep.py::sweep --lrs 2e-3,4e-3,8e-3,1.6e-2 --qk-norm
    uv run modal run src/speedrun/sweep.py::sweep --lrs 0.01,0.02,0.04,0.08 --qk-norm --muon
    uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon \
        --variants base,wsd,relu2,wsd+relu2
    uv run modal run src/speedrun/sweep.py::sweep --lrs 0.04 --qk-norm --muon --variants wsd+relu2 \
        --shapes 8x512,6x512,4x512,8x384,8x640 --seconds 64

Locally (the 4060), a smoke test with few tokens:

    uv run python src/speedrun/sweep.py --batch-size 8 --lrs 1e-3 --tokens 200000
"""

import json
import time

import modal

R = '/root/llm-interp'
REQS = 'cache/modal_requirements.txt'  # written by the repo's modal_app.py
H100_PER_S = 3.95 / 3600
TOKENS = 3000 * 32 * 512  # 49M: a tenth of the baseline's 492M
N_CTX = 512


def run_one(
    data,
    *,
    batch_size: int,
    max_lr: float,
    tokens: int,
    val_windows,
    compile: bool = True,
    qk_norm: bool = False,
    muon: bool = False,
    adam_lr: float = 2e-3,
    schedule: str = 'cosine',
    mlp_act: str = 'relu',
    tie: bool = False,
    shape: str = '8x512',
    seconds: float = 0,
    fast: bool = True,
) -> dict:
    """Train a fresh GPT of shape '<layers>x<d_model>' (64-dim heads) on tokens tokens; its
    val loss at each quarter of the run.

    seconds: an equal-cost budget instead. 30 compiled steps are timed on a throwaway
    copy first, then a fresh model trains for as many steps as fit in seconds (tokens
    is then ignored).

    fast: the cheaper step with the same math (step_bench.py, 2026-12-11): the model under
    CUDA graphs (torch.compile mode 'reduce-overhead') and Muon's whole update compiled.

    muon: the blocks' matrices on Muon at max_lr, everything else (embeddings, unembed,
    norm gains, biases) on AdamW at adam_lr. Both follow the same schedule shape.

    schedule 'cosine': warmup 5% of steps, cosine down to 0.1 x. 'wsd' (warmup-stable-decay):
    warmup 5%, flat at the peak, then linear down to 0 over the last 30%.
    mlp_act: 'relu' or 'relu2' (GPTConfig.mlp_act). tie: unembed shares embed's weight
    (on AdamW, getting both gradients).
    """
    import torch

    from data import get_batch
    from gpt import GPT, GPTConfig
    from train import LRSchedule, batch_loss, lr_at

    n_layers, d_model = (int(v) for v in shape.split('x'))
    cfg = GPTConfig(
        d_vocab=4097, n_ctx=N_CTX, d_model=d_model, n_heads=d_model // 64, n_layers=n_layers,
        tie_embed=tie, qk_norm=qk_norm, mlp_act=mlp_act,
    )

    def build():
        """A fresh model (seed 0: the same init every time), its optimizers, its forward."""
        torch.manual_seed(0)  # also the same batches after it, for a given batch size
        model = GPT(cfg).cuda().train()
        params = list(model.parameters())
        named = list(model.named_parameters())
        # the blocks' 2-D weights: Muon's, when it's on
        in_blocks = {id(p) for n, p in named if n.startswith('blocks.') and p.dim() == 2}
        adam_params = [p for p in params if not (muon and id(p) in in_blocks)]
        opts = [
            torch.optim.AdamW(
                [
                    {'params': [p for p in adam_params if p.dim() >= 2], 'weight_decay': 0.1},
                    {'params': [p for p in adam_params if p.dim() < 2], 'weight_decay': 0.0},
                ],
                lr=adam_lr if muon else max_lr,
                betas=(0.9, 0.95),
                fused=True,
            )
        ]
        if muon:
            from speedrun.muon import Muon

            qkv = [p for n, p in named if n.endswith('attn.qkv.weight')]
            rest = [
                p for n, p in named if id(p) in in_blocks and not n.endswith('attn.qkv.weight')
            ]
            opts.append(
                Muon(
                    [{'params': qkv, 'split': 3}, {'params': rest}],
                    lr=max_lr,
                    momentum=0.95,
                    compile_step=fast,
                )
            )
        for o in opts:
            for g in o.param_groups:
                g['base_lr'] = g['lr']
        mode = 'reduce-overhead' if fast else None
        fwd = torch.compile(model, mode=mode) if compile else model
        return model, params, opts, fwd

    def train_step(params, opts, fwd, frac: float) -> torch.Tensor:
        for o in opts:
            for g in o.param_groups:
                g['lr'] = g['base_lr'] * frac
        x, y = get_batch(data.train, batch_size=batch_size, n_ctx=N_CTX, starts=data.train_starts)
        loss = batch_loss(fwd, x, y)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for o in opts:
            o.step()
        return loss

    step_s = None
    if seconds:
        _, t_params, t_opts, t_fwd = build()
        for _ in range(10):  # compile and warm up
            train_step(t_params, t_opts, t_fwd, 0.1)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(30):
            train_step(t_params, t_opts, t_fwd, 0.1)
        torch.cuda.synchronize()
        step_s = (time.perf_counter() - t) / 30
        tokens = int(seconds / step_s) * batch_size * N_CTX
        del t_params, t_opts, t_fwd
    model, params, opts, fwd = build()
    n_params = sum(p.numel() for p in params)
    steps = tokens // (batch_size * N_CTX)
    if seconds:
        print(
            f'  {shape}: {n_params / 1e6:.1f}M params, {step_s * 1e3:.1f} ms/step'
            f' -> {steps} steps, {tokens / 1e6:.0f}M tokens in {seconds:.0f}s',
            flush=True,
        )
    cosine = LRSchedule(max_lr=max_lr, warmup=max(1, steps // 20), min_lr_frac=0.1)
    decay_from = int(steps * 0.7)

    def lr_frac(step: int) -> float:
        """The schedule as a fraction of the peak learning rate."""
        if schedule == 'cosine':
            return lr_at(step, steps, cosine) / max_lr
        assert schedule == 'wsd', schedule
        if step < cosine.warmup:
            return (step + 1) / cosine.warmup
        if step < decay_from:
            return 1.0
        return 1 - (step - decay_from) / (steps - decay_from)

    @torch.no_grad()
    def val_loss(windows) -> float:
        model.eval()
        losses = []
        for i in range(0, len(windows), 64):
            ix = windows[i : i + 64]
            x = torch.stack([data.val[j : j + N_CTX] for j in ix]).cuda().long()
            y = torch.stack([data.val[j + 1 : j + 1 + N_CTX] for j in ix]).cuda().long()
            losses.append(batch_loss(fwd, x, y).item() * len(ix))
        model.train()
        return sum(losses) / len(windows)

    curve = []
    quarters = {steps * k // 4 for k in (1, 2, 3)}
    t0 = time.perf_counter()
    train_loss = float('nan')
    for step in range(steps):
        loss = train_step(params, opts, fwd, lr_frac(step))
        done = step + 1
        if done in quarters:
            train_loss = loss.item()
            if train_loss != train_loss or train_loss > 20:  # nan or blown up
                print(f'  B{batch_size} lr {max_lr:.0e}: diverged at step {done}', flush=True)
                return {'batch_size': batch_size, 'max_lr': max_lr, 'qk_norm': qk_norm, 'muon': muon, 'diverged_at': done}
            v = val_loss(val_windows[:100])
            curve.append((done * batch_size * N_CTX, round(v, 4)))
            print(
                f'  B{batch_size} lr {max_lr:.0e} step {done}/{steps}  train {train_loss:.3f}'
                f'  val(100) {v:.3f}  {time.perf_counter() - t0:.0f}s',
                flush=True,
            )
    train_s = time.perf_counter() - t0
    final = val_loss(val_windows)
    curve.append((steps * batch_size * N_CTX, round(final, 4)))
    return {
        'batch_size': batch_size,
        'max_lr': max_lr,
        'qk_norm': qk_norm,
        'muon': muon,
        'schedule': schedule,
        'mlp_act': mlp_act,
        'shape': shape,
        'fast': fast,
        'params': n_params,
        'seconds_budget': seconds or None,
        'step_ms': round(step_s * 1e3, 2) if step_s else None,
        'adam_lr': adam_lr if muon else None,
        'tokens': steps * batch_size * N_CTX,
        'steps': steps,
        'val': round(final, 4),
        'train_s': round(train_s, 1),
        'curve': curve,
    }


def _sweep(
    batch_size: int,
    lrs: str,
    tokens: int,
    compile: bool = True,
    qk_norm: bool = False,
    muon: bool = False,
    adam_lr: float = 2e-3,
    variants: str = 'base',
    shapes: str = '8x512',
    seconds: float = 0,
    fast: bool = True,
) -> list[dict]:
    """Every learning rate in lrs for every variant and shape: comma-separated lists.
    A variant is 'base' or a '+'-joined set of 'wsd' (schedule), 'relu2' (MLP
    activation) and 'tie' (tied embed/unembed); a shape is '<layers>x<d_model>'.
    seconds: equal-time budget per run.
    """
    t_start = time.time()
    import torch

    from data import tinystories_splits

    torch.set_float32_matmul_precision('high')
    data = tinystories_splits()
    # the same 800 val windows for every run, each starting at a story
    g = torch.Generator().manual_seed(1234)
    starts = data.val_starts[data.val_starts < len(data.val) - N_CTX - 1]
    val_windows = starts[torch.randperm(len(starts), generator=g)[:800]].tolist()
    out = []
    runs = [
        (v, sh, float(lr))
        for v in variants.split(',')
        for sh in shapes.split(',')
        for lr in lrs.split(',')
    ]
    for variant, shape, lr in runs:
        parts = set(variant.split('+')) - {'base'}
        assert parts <= {'wsd', 'relu2', 'tie'}, variant
        r = run_one(
            data,
            batch_size=batch_size,
            max_lr=lr,
            tokens=tokens,
            val_windows=val_windows,
            compile=compile,
            qk_norm=qk_norm,
            muon=muon,
            adam_lr=adam_lr,
            schedule='wsd' if 'wsd' in parts else 'cosine',
            mlp_act='relu2' if 'relu2' in parts else 'relu',
            tie='tie' in parts,
            shape=shape,
            seconds=seconds,
            fast=fast,
        )
        r['variant'] = variant
        # H100s on Modal differed by up to 1.7x per step (2026-12-11): record which one ran it
        r['gpu'] = torch.cuda.get_device_name()
        print('RESULT ' + json.dumps(r), flush=True)
        out.append(r)
    s = time.time() - t_start
    print(f'B{batch_size}: container ran {s:.0f}s, ~${s * H100_PER_S:.3f} on an H100', flush=True)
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
        image = modal.Image.debian_slim()  # a local smoke test: no app is launched
else:
    image = modal.Image.debian_slim()  # inside the container the image is already built
app = modal.App('llm-interp-sweep', image=image)


@app.function(gpu='H100', volumes={f'{R}/data': modal.Volume.from_name('llm-interp-data')}, timeout=1800)
def sweep(
    batch_size: int = 32,
    lrs: str = '1e-3,2e-3,4e-3,8e-3',
    tokens: int = TOKENS,
    qk_norm: bool = False,
    muon: bool = False,
    adam_lr: float = 2e-3,
    variants: str = 'base',
    shapes: str = '8x512',
    seconds: float = 0,
    fast: bool = True,
):
    import os
    import sys

    sys.path.insert(0, f'{R}/src')
    os.chdir(R)
    return _sweep(
        batch_size,
        lrs,
        tokens,
        qk_norm=qk_norm,
        muon=muon,
        adam_lr=adam_lr,
        variants=variants,
        shapes=shapes,
        seconds=seconds,
        fast=fast,
    )


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lrs', default='1e-3')
    p.add_argument('--tokens', type=int, default=200_000)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--qk-norm', action='store_true')
    p.add_argument('--muon', action='store_true')
    p.add_argument('--adam-lr', type=float, default=2e-3)
    p.add_argument('--variants', default='base')
    p.add_argument('--shapes', default='8x512')
    p.add_argument('--seconds', type=float, default=0)
    p.add_argument('--no-fast', action='store_true')
    a = p.parse_args()
    _sweep(
        a.batch_size,
        a.lrs,
        a.tokens,
        compile=not a.no_compile,
        qk_norm=a.qk_norm,
        muon=a.muon,
        adam_lr=a.adam_lr,
        variants=a.variants,
        shapes=a.shapes,
        seconds=a.seconds,
        fast=not a.no_fast,
    )
