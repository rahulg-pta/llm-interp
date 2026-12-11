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
N_CTX = 512  # the baseline's context, and every run's eval windows
CACHE = '/compile_cache'  # torch.compile's kernel caches, on a Modal Volume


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
    decay_frac: float = 0.3,
    decay_shape: str = 'linear',
    mlp_act: str = 'relu',
    tie: bool = False,
    rope: bool = False,
    anywhere: bool = False,
    extras: tuple[str, ...] = (),
    save_dir: str = '',
    save_at: tuple[int, ...] = (),
    resume: str = '',
    n_ctx: int = N_CTX,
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
    warmup 5%, flat at the peak, then down to 0 over the last decay_frac (30%): decay_shape
    'linear', or 'sqrt' (1 - sqrt(progress): drops fast, then eases into 0).
    mlp_act: 'relu' or 'relu2' (GPTConfig.mlp_act). tie: unembed shares embed's weight
    (on AdamW, getting both gradients). rope: RoPE in attention, no learned pos_embed.
    anywhere: training windows start at any token, not only at a story's first.
    extras: GPTConfig switches from the GPT-2 speedrun: 'rmsnorm' (norm 'rms'), 'softcap'
    (30), 'unet' (skips), 'valemb' (2 value embeddings: blocks 0, 1 and L-2, L-1).

    save_dir: where to save checkpoint.pt at the end (train.py's format: load_checkpoint
    opens it) and, at each token count in save_at, state_<n>M.pt: the whole training
    state (model, optimizers, step, the batch sampler's RNG), to resume from. resume: a
    state_<n>M.pt to continue from; with WSD, saved in the flat phase, a run of any
    total length whose decay starts after it continues exactly as if never stopped.

    n_ctx: the training context. Every run is scored on the same N_CTX-token val
    windows; a shorter context reads each in chunks of n_ctx overlapping by half, so
    every token after the first chunk is predicted from at least n_ctx/2 tokens before it.
    """
    import os
    from dataclasses import asdict

    import torch
    import torch.nn.functional as F

    from data import get_batch
    from gpt import GPT, GPTConfig
    from train import LRSchedule, batch_loss, lr_at

    # every run compiles its own model: without a reset, runs in one process pile up
    # compiled versions of GPT.forward until dynamo's recompile_limit (8) makes it fall back
    # to eager (the 5th and 6th runs of the 2026-12-11 tricks sweep: 40 ms/step, not 15)
    torch._dynamo.reset()
    n_layers, d_model = (int(v) for v in shape.split('x'))
    cfg = GPTConfig(
        d_vocab=4097, n_ctx=n_ctx, d_model=d_model, n_heads=d_model // 64, n_layers=n_layers,
        tie_embed=tie, qk_norm=qk_norm, mlp_act=mlp_act, rope=rope,
        norm='rms' if 'rmsnorm' in extras else 'layer',
        softcap=30.0 if 'softcap' in extras else 0.0,
        unet='unet' in extras,
        value_embeds=2 if 'valemb' in extras else 0,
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
        x, y = get_batch(
            data.train,
            batch_size=batch_size,
            n_ctx=n_ctx,
            starts=None if anywhere else data.train_starts,
        )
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
        tokens = int(seconds / step_s) * batch_size * n_ctx
        del t_params, t_opts, t_fwd
    t_build = time.perf_counter()
    model, params, opts, fwd = build()
    n_params = sum(p.numel() for p in params)
    start = 0
    if resume:
        st = torch.load(resume, map_location='cuda', weights_only=False)
        assert st['gpt_cfg'] == asdict(cfg), 'resume: a different model'
        model.load_state_dict(st['model'])
        for o, o_state in zip(opts, st['opts'], strict=True):
            o.load_state_dict(o_state)
        torch.set_rng_state(st['rng'].cpu())  # the batches continue where they stopped
        start = st['step']
        print(f'  resumed at step {start} ({st["tokens"] / 1e6:.0f}M tokens)', flush=True)
    save_steps = {t // (batch_size * n_ctx) for t in save_at}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    steps = tokens // (batch_size * n_ctx)
    if seconds:
        print(
            f'  {shape}: {n_params / 1e6:.1f}M params, {step_s * 1e3:.1f} ms/step'
            f' -> {steps} steps, {tokens / 1e6:.0f}M tokens in {seconds:.0f}s',
            flush=True,
        )
    cosine = LRSchedule(max_lr=max_lr, warmup=max(1, steps // 20), min_lr_frac=0.1)
    decay_from = round(steps * (1 - decay_frac))
    assert decay_shape in ('linear', 'sqrt'), decay_shape
    if start or save_steps:  # resuming is exact only from the flat phase
        assert schedule == 'wsd', 'checkpoints to resume from: WSD only'
        for s_ in [start, *save_steps]:
            assert s_ == 0 or cosine.warmup <= s_ <= decay_from, (s_, cosine.warmup, decay_from)

    def lr_frac(step: int) -> float:
        """The schedule as a fraction of the peak learning rate."""
        if schedule == 'cosine':
            return lr_at(step, steps, cosine) / max_lr
        assert schedule == 'wsd', schedule
        if step < cosine.warmup:
            return (step + 1) / cosine.warmup
        if step < decay_from:
            return 1.0
        progress = (step - decay_from) / (steps - decay_from)
        return 1 - (progress if decay_shape == 'linear' else progress**0.5)

    # val windows read in chunks of n_ctx: offsets 0, stride, 2 stride, ...; the first
    # chunk scores all its tokens, each later one only its last stride (new) tokens
    stride = n_ctx if n_ctx == N_CTX else n_ctx // 2
    offsets = list(range(0, N_CTX - n_ctx + 1, stride))
    assert offsets[-1] + n_ctx == N_CTX, (n_ctx, stride)
    scored = torch.zeros(len(offsets), n_ctx, dtype=torch.bool, device='cuda')  # [C T]
    scored[0] = True
    scored[1:, n_ctx - stride :] = True

    @torch.no_grad()
    def val_loss(windows) -> float:
        """Mean next-token loss over every token of the N_CTX-token windows."""
        model.eval()
        total = 0.0
        for i in range(0, len(windows), 64):
            ix = windows[i : i + 64]
            x = torch.stack([data.val[j + o : j + o + n_ctx] for j in ix for o in offsets])
            y = torch.stack(
                [data.val[j + o + 1 : j + o + 1 + n_ctx] for j in ix for o in offsets]
            )
            x, y = x.cuda().long(), y.cuda().long()  # each long[(W C) T]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = fwd(x)  # [(W C) T V]
            nll = F.cross_entropy(logits.float().transpose(1, 2), y, reduction='none')
            total += nll.view(len(ix), len(offsets), n_ctx)[:, scored].sum().item()
        model.train()
        return total / (len(windows) * N_CTX)

    curve = []
    quarters = {q for q in (steps * k // 4 for k in (1, 2, 3)) if q > start}
    first_q = min(quarters, default=start)
    t0 = time.perf_counter()
    t_q1 = 0.0  # when the first quarter's step was done (compiling is over by then)
    eval_s = 0.0  # time in evals after it
    train_loss = float('nan')
    for step in range(start, steps):
        loss = train_step(params, opts, fwd, lr_frac(step))
        done = step + 1
        if done in save_steps:
            t_s = time.perf_counter()
            tok = done * batch_size * n_ctx
            torch.save(
                {
                    'gpt_cfg': asdict(cfg),
                    'model': model.state_dict(),
                    'opts': [o.state_dict() for o in opts],
                    'step': done,
                    'tokens': tok,
                    'rng': torch.get_rng_state(),
                },
                f'{save_dir}/state_{tok // 10**6}M.pt',
            )
            eval_s += time.perf_counter() - t_s  # left out of steady_ms, like evals
            print(f'  saved state_{tok // 10**6}M.pt at step {done}', flush=True)
        if done == start + 10:  # compiling (or loading it from the cache) and CUDA graphs are done
            loss.item()
            to_step10_s = time.perf_counter() - t_build
        if done in quarters:
            train_loss = loss.item()
            if train_loss != train_loss or train_loss > 20:  # nan or blown up
                print(f'  B{batch_size} lr {max_lr:.0e}: diverged at step {done}', flush=True)
                return {'batch_size': batch_size, 'max_lr': max_lr, 'qk_norm': qk_norm, 'muon': muon, 'diverged_at': done}
            t_e = time.perf_counter()
            if done == first_q:
                t_q1 = t_e
            v = val_loss(val_windows[:100])
            eval_s += time.perf_counter() - t_e
            curve.append((done * batch_size * n_ctx, round(v, 4)))
            print(
                f'  B{batch_size} lr {max_lr:.0e} step {done}/{steps}  train {train_loss:.3f}'
                f'  val(100) {v:.3f}  {time.perf_counter() - t0:.0f}s',
                flush=True,
            )
    t_end = time.perf_counter()
    train_s = t_end - t0
    # ms per training step after compiling: from the first quarter on, evals left out
    steady_ms = (t_end - t_q1 - eval_s) / max(1, steps - first_q) * 1e3
    final = val_loss(val_windows)
    curve.append((steps * batch_size * n_ctx, round(final, 4)))
    if save_dir:
        torch.save({'gpt_cfg': asdict(cfg), 'model': model.state_dict()}, f'{save_dir}/checkpoint.pt')
    return {
        'batch_size': batch_size,
        'max_lr': max_lr,
        'qk_norm': qk_norm,
        'muon': muon,
        'schedule': schedule,
        'decay_frac': decay_frac,
        'decay_shape': decay_shape,
        'mlp_act': mlp_act,
        'shape': shape,
        'fast': fast,
        'params': n_params,
        'seconds_budget': seconds or None,
        'step_ms': round(step_s * 1e3, 2) if step_s else None,
        'adam_lr': adam_lr if muon else None,
        'tie': tie,
        'rope': rope,
        'anywhere': anywhere,
        'extras': sorted(extras),
        'n_ctx': n_ctx,
        'steady_ms': round(steady_ms, 2),
        'to_step10_s': round(to_step10_s, 1),
        # compile cache use: *_hit means loaded from TORCHINDUCTOR_CACHE_DIR, *_miss compiled
        'cache': {
            k: v
            for name in ('inductor', 'aot_autograd')
            for k, v in torch._dynamo.utils.counters[name].items()
            if 'cache_hit' in k or 'cache_miss' in k
        },
        'resumed_from_step': start or None,
        'tokens': steps * batch_size * n_ctx,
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
    ctxs: str = '512',
    save: str = '',
    save_at: str = '',
    resume: str = '',
    decay_frac: float = 0.3,
    decay_shape: str = 'linear',
) -> list[dict]:
    """Every learning rate in lrs for every variant and shape: comma-separated lists.
    A variant is 'base' or a '+'-joined set of 'wsd' (schedule), 'relu2' (MLP
    activation), 'tie' (tied embed/unembed), 'rope' and
    'anywhere' (training windows start at any token), 'c<n>' (context n),
    'rmsnorm', 'softcap', 'unet', 'valemb' (run_one's extras); a shape is '<layers>x<d_model>'.
    seconds: equal-time budget per run. ctxs: training contexts; batch_size is for N_CTX,
    and a shorter context gets more windows per step (the same tokens per step).
    save: a run name: one run only, saved to runs/<save>/ (run_one's save_dir); save_at:
    comma-separated token counts in millions for its state_<n>M.pt; resume: a state file.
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
        (v, sh, float(lr), int(c))
        for c in ctxs.split(',')
        for v in variants.split(',')
        for sh in shapes.split(',')
        for lr in lrs.split(',')
    ]
    assert not (save or resume) or len(runs) == 1, 'save / resume: one run per call'
    for variant, shape, lr, ctx in runs:
        parts = set(variant.split('+')) - {'base'}
        # 'c<n>': this variant trains at context n, whatever ctxs says
        for part in [q for q in parts if q[0] == 'c' and q[1:].isdigit()]:
            ctx = int(part[1:])
            parts.remove(part)
        extras = {'rmsnorm', 'softcap', 'unet', 'valemb'}
        assert parts <= {'wsd', 'relu2', 'tie', 'rope', 'anywhere'} | extras, variant
        r = run_one(
            data,
            batch_size=batch_size * N_CTX // ctx,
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
            rope='rope' in parts,
            anywhere='anywhere' in parts,
            extras=tuple(sorted(parts & extras)),
            save_dir=f'runs/{save}' if save else '',
            save_at=tuple(int(float(m) * 10**6) for m in save_at.split(',') if m),
            resume=resume,
            decay_frac=decay_frac,
            decay_shape=decay_shape,
            n_ctx=ctx,
            shape=shape,
            seconds=seconds,
            fast=fast,
        )
        r['variant'] = variant
        # H100s on Modal differed by up to 1.7x per step (2026-12-11): record which one ran it
        r['gpu'] = torch.cuda.get_device_name()
        print('RESULT ' + json.dumps(r), flush=True)
        if save:
            with open(f'runs/{save}/result.json', 'w') as f:
                json.dump(r, f, indent=1)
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
            .env(
                {
                    'PYTHONUNBUFFERED': '1',
                    'TZ': 'Asia/Kolkata',
                    # compiled kernels kept on a Volume: a new container loads them
                    'TORCHINDUCTOR_CACHE_DIR': f'{CACHE}/inductor',
                    'TRITON_CACHE_DIR': f'{CACHE}/triton',
                }
            )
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


compile_cache = modal.Volume.from_name('llm-interp-compile-cache', create_if_missing=True)
# saved models and training states: pull with `modal volume get llm-interp-runs /<name> runs/`
runs_vol = modal.Volume.from_name('llm-interp-runs', create_if_missing=True)


@app.function(
    gpu='H100',
    volumes={
        f'{R}/data': modal.Volume.from_name('llm-interp-data'),
        f'{R}/runs': runs_vol,
        CACHE: compile_cache,
    },
    timeout=1800,
)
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
    ctxs: str = '512',
    save: str = '',
    save_at: str = '',
    resume: str = '',
    decay_frac: float = 0.3,
    decay_shape: str = 'linear',
):
    import os
    import sys

    sys.path.insert(0, f'{R}/src')
    os.chdir(R)
    out = _sweep(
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
        ctxs=ctxs,
        save=save,
        save_at=save_at,
        resume=resume,
        decay_frac=decay_frac,
        decay_shape=decay_shape,
    )
    compile_cache.commit()  # what this run compiled, for the next container
    runs_vol.commit()
    return out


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
    p.add_argument('--ctxs', default='512')
    p.add_argument('--save', default='')
    p.add_argument('--save-at', default='')
    p.add_argument('--resume', default='')
    p.add_argument('--decay-frac', type=float, default=0.3)
    p.add_argument('--decay-shape', default='linear')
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
        ctxs=a.ctxs,
        save=a.save,
        save_at=a.save_at,
        resume=a.resume,
        decay_frac=a.decay_frac,
        decay_shape=a.decay_shape,
    )
