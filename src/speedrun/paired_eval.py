"""Val loss of checkpoints on the same random story-start windows (train.py's kind of eval,
with many more windows), and each one's paired difference from the first.

Every model sees identical windows (400 batches x 32, seed 0: 12.8k windows), so the
difference between two models has a far smaller error than either loss alone.

From the repo root (local GPU, free):

    uv run python src/speedrun/paired_eval.py runs/tinystories_2026-11-29_01-38-50 runs/speedrun_171m_unet
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import get_batch, tinystories_splits  # noqa: E402
from train import load_checkpoint  # noqa: E402

N_BATCHES, BATCH, N_CTX = 400, 32, 512


@torch.no_grad()
def window_losses(model, batches) -> torch.Tensor:
    """Mean next-token loss of each batch: [N_BATCHES]."""
    out = []
    for x, y in batches:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)  # [B T V]
        out.append(F.cross_entropy(logits.float().flatten(0, 1), y.flatten()))
    return torch.stack(out)  # [N]


def main(run_dirs: list[str]) -> None:
    data = tinystories_splits()
    torch.manual_seed(0)  # the same windows for every model, every time
    batches = [
        get_batch(data.val, batch_size=BATCH, n_ctx=N_CTX, starts=data.val_starts)
        for _ in range(N_BATCHES)
    ]
    first = None
    for d in run_dirs:
        losses = window_losses(load_checkpoint(Path(d)), batches)  # [N]
        line = f'{d:48s} val {losses.mean():.4f} ± {losses.std() / N_BATCHES**0.5:.4f}'
        if first is None:
            first = losses
        else:
            diff = losses - first  # [N]
            line += f'   vs first {diff.mean():+.4f} ± {diff.std() / N_BATCHES**0.5:.4f}'
        print(line, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
