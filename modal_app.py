"""llm-interp training on Modal: a GPU per call, billed per second, nothing while idle.

From the repo root:

    uv run modal run modal_app.py::check   # the GPU, and 50 TinyStories steps timed
    uv run modal run --detach modal_app.py::train --data tinystories --steps 30000

The image is uv.lock's runtime dependencies (exported without the dev group: ruffgrid
is a path dependency here). src/ and tokenizer/ are copied in at each launch, so an
edit needs no rebuild. Data and runs live on two Volumes, mounted where the code
already looks (R = /root/llm-interp):

    llm-interp-data  -> R/data   (tinystories/{train,val}.bin; uploaded once with
                                  `modal volume put llm-interp-data data/tinystories
                                  /tinystories`)
    llm-interp-runs  -> R/runs   (run folders; pull one with
                                  `modal volume get llm-interp-runs /<run> runs/`)
"""

import subprocess

import modal

R = '/root/llm-interp'
REQS = 'cache/modal_requirements.txt'
if modal.is_local():
    subprocess.run(
        [
            'uv',
            'export',
            '--no-dev',
            '--frozen',
            '--no-emit-project',
            '--no-hashes',
            '-o',
            REQS,
        ],
        check=True,
        capture_output=True,
    )

image = (
    modal.Image.debian_slim(python_version='3.15')
    .apt_install('tzdata')
    .uv_pip_install(requirements=[REQS])
    # TZ: local time, so run folders (named by start time) sort with the ones made
    # here. FORCE_COLOR: show colours its output as in a terminal (Modal's log renders
    # ANSI; run.log strips it). SHOW_STYLE G: the terminal's cyan as RGB, since Modal
    # draws plain ANSI cyan as a darker blue
    .env(
        {
            'PYTHONUNBUFFERED': '1',
            'TZ': 'Asia/Kolkata',
            'FORCE_COLOR': '1',
            'SHOW_STYLE': 'G',
        }
    )
    # the code goes in last: an edit needs no rebuild
    .add_local_dir(
        'src', f'{R}/src', ignore=['**/__pycache__', '**/*.ipynb', 'scratch.py']
    )
    .add_local_dir('tokenizer', f'{R}/tokenizer')
)
data = modal.Volume.from_name('llm-interp-data', create_if_missing=True)
runs = modal.Volume.from_name('llm-interp-runs', create_if_missing=True)
app = modal.App('llm-interp', image=image)
VOLUMES = {f'{R}/data': data, f'{R}/runs': runs}
# the first free one, in order (a type can run out). Small models gain little from big
# cards: per-step overhead dominates
GPUS = ['L40S', 'A100-40GB', 'A10', 'L4']


@app.function(gpu=GPUS, volumes=VOLUMES, timeout=600)
def check():
    """The GPU, the data Volume, and the TinyStories model's speed per step."""
    import os
    import sys
    import time

    sys.path.insert(0, f'{R}/src')
    os.chdir(R)
    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
    import torch

    from data import get_batch, tinystories_splits
    from gpt import GPT, GPTConfig
    from train import batch_loss

    torch.set_float32_matmul_precision('high')
    d = tinystories_splits()
    print(f'torch {torch.__version__}, train {len(d.train):,} tokens')
    cfg = GPTConfig(
        d_vocab=4097, n_ctx=512, d_model=512, n_heads=8, n_layers=8, tie_embed=False
    )
    model = GPT(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    for i in range(60):
        if i == 10:  # after warmup (allocator, kernels)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        x, y = get_batch(d.train, batch_size=32, n_ctx=512, starts=d.train_starts)
        loss = batch_loss(model, x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(f'{(time.perf_counter() - t0) / 50:.3f} s/step (RTX 4060: 0.193)')


# eager 30M GPT at B32: the same $ per token on H100, L40S and A100, but ~2x faster
@app.function(gpu=['H100', *GPUS], volumes=VOLUMES, timeout=6 * 3600)
def train(data: str = 'tinystories', steps: int = 0, rope: bool = False):
    """src/main.py, its run folder on the runs Volume. steps 0: main.py's default;
    rope: RoPE instead of learned positions (main.py --rope)."""
    cmd = ['python', 'src/main.py', '--data', data]
    if steps:
        cmd += ['--steps', str(steps)]
    if rope:
        cmd += ['--rope']
    try:
        subprocess.run(cmd, cwd=R, check=True)
    finally:
        runs.commit()  # what a failed run wrote survives too
