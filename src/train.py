"""Training: AdamW with warmup + cosine decay, train/val loss along the way, the best
checkpoint in the run's folder (logger.Run), sampling.

Shape letters: [tool.basedpyright.dims] in pyproject.toml.
"""

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from data import Splits, get_batch
from gpt import GPT, GPTConfig
from logger import EvalRow, Run
from nbtools import show


@dataclass
class LRSchedule:
    """Linear warmup to max_lr over warmup steps, then cosine down to
    min_lr_frac * max_lr at the last step.
    """

    max_lr: float = 1e-3
    warmup: int = 100
    min_lr_frac: float = 0.1


def lr_at(step: int, steps: int, schedule: LRSchedule) -> float:
    """The learning rate at step of a steps-long run."""
    s = schedule
    if step < s.warmup:
        return s.max_lr * (step + 1) / s.warmup
    min_lr = s.min_lr_frac * s.max_lr
    progress = (step - s.warmup) / max(1, steps - s.warmup)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))  # 1 -> 0
    return min_lr + coeff * (s.max_lr - min_lr)


@dataclass
class TrainConfig:
    # more steps overfit Shakespeare chars: val is 1.50 after 1000, 3.67 after 5000
    steps: int = 1000
    batch_size: int = 64
    schedule: LRSchedule = field(default_factory=LRSchedule)
    weight_decay: float = 0.1  # on the matrices only
    grad_clip: float = 1.0  # max global grad norm
    eval_every: int = 100
    eval_iters: int = 50  # batches per split in each loss estimate


def batch_loss(model: GPT, x: Tensor, y: Tensor) -> Tensor:
    """Next-token cross entropy, the forward pass in bf16."""
    # x: long[B T]
    # y: long[B T]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(x)  # [?]
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


@torch.no_grad()
def estimate_loss(
    model: GPT, data: Splits, *, batch_size: int, n_iters: int = 50
) -> dict[str, float]:
    """Mean loss over n_iters random batches of each split."""
    was_training = model.training
    model.eval()
    out = {}
    for name, d in {'train': data.train, 'val': data.val}.items():
        losses = [
            batch_loss(
                model, *get_batch(d, batch_size=batch_size, n_ctx=model.n_ctx)
            ).item()
            for _ in range(n_iters)
        ]
        out[name] = sum(losses) / n_iters
    model.train(was_training)
    return out


def train(
    model: GPT, data: Splits, cfg: TrainConfig, run: Run | None = None
) -> list[EvalRow]:
    """Train in place; returns a row per evaluation. With a run, each row goes to its
    run.jsonl, and the model to its checkpoint.pt at every new best val loss.
    """
    params = list(model.parameters())  # the tied embed/unembed weight once
    opt = torch.optim.AdamW(
        [
            # decay the matrices only, not LayerNorm weights and biases
            {
                'params': [p for p in params if p.dim() >= 2],
                'weight_decay': cfg.weight_decay,
            },
            {'params': [p for p in params if p.dim() < 2], 'weight_decay': 0.0},
        ],
        lr=cfg.schedule.max_lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    history: list[EvalRow] = []
    best: EvalRow | None = None
    # the largest pre-clip grad norm since the last eval, so a spike shows even when it
    # falls between evals. Kept on the GPU, so no host sync per step
    max_grad_norm = torch.zeros((), device='cuda')
    t0 = time.perf_counter()
    model.train()
    for step in range(cfg.steps + 1):
        lr = lr_at(step, cfg.steps, cfg.schedule)
        if step % cfg.eval_every == 0 or step == cfg.steps:
            losses = estimate_loss(
                model, data, batch_size=cfg.batch_size, n_iters=cfg.eval_iters
            )
            grad_norm = max_grad_norm.item() if step > 0 else math.nan
            max_grad_norm.zero_()
            row = EvalRow(step, lr, losses['train'], losses['val'], grad_norm)
            history.append(row)
            is_best = best is None or row.val_loss < best.val_loss
            elapsed = time.perf_counter() - t0
            star = '  *' if is_best else ''
            # numbers in backticks: show colours them in a terminal or notebook. One
            # literal f-string, so show prints it as is
            show(
                f'step `{step:5d}`  lr `{lr:.1e}`'
                f'  train `{row.train_loss:.3f}`  val `{row.val_loss:.3f}`'
                f'  grad `{grad_norm:5.2f}`  `{elapsed:4.0f}`s{star}'
            )
            if is_best:
                best = row
            if run is not None:
                run.log(row, elapsed_s=elapsed)
                if is_best:
                    # at every new best, not only at the end: val can rise again later
                    save_checkpoint(
                        run.checkpoint_path,
                        model,
                        cfg,
                        step=step,
                        val_loss=row.val_loss,
                    )
        if step == cfg.steps:
            break
        for group in opt.param_groups:
            group['lr'] = lr
        x, y = get_batch(data.train, batch_size=cfg.batch_size, n_ctx=model.n_ctx)
        loss = batch_loss(model, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        torch.maximum(max_grad_norm, grad_norm, out=max_grad_norm)
        opt.step()
    model.eval()
    if best is not None:
        show(f'best val `{best.val_loss:.3f}` at step `{best.step}`')
        if run is not None:
            run.summary(best_val_loss=best.val_loss, best_step=best.step)
    return history


def save_checkpoint(
    path: Path, model: GPT, train_cfg: TrainConfig, *, step: int, val_loss: float
) -> None:
    """The model's config and weights, how it was trained, and when it was saved."""
    ckpt = {
        'gpt_cfg': asdict(model.cfg),
        'train_cfg': asdict(train_cfg),
        'model': model.state_dict(),
        'step': step,
        'val_loss': val_loss,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # write aside, then rename, so a crash mid-write leaves the old file intact
    tmp = path.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(run_dir: Path, device: str = 'cuda') -> GPT:
    """The model in run_dir/checkpoint.pt (the run's best), in eval mode."""
    ckpt = torch.load(run_dir / 'checkpoint.pt', map_location=device)
    model = GPT(GPTConfig(**ckpt['gpt_cfg'])).to(device)
    model.load_state_dict(ckpt['model'])  # strict: a missing or extra key raises
    return model.eval()


@torch.no_grad()
def generate(
    model: GPT, idx: Tensor, n_new: int, *, temperature: float = 1.0
) -> Tensor:
    """idx with n_new sampled tokens appended, each from the last n_ctx tokens."""
    # idx: long[B T]
    # out: [?]
    for _ in range(n_new):
        logits = model(idx[:, -model.n_ctx :])[:, -1] / temperature  # [?]
        probs = F.softmax(logits, dim=-1)  # [?]
        next_id = torch.multinomial(probs, num_samples=1)  # [?]
        idx = torch.cat([idx, next_id], dim=1)
    return idx  # long[B T+n_new]


if __name__ == '__main__':
    import tempfile

    from data import CharTokenizer, load_text, splits

    torch.manual_seed(0)  # the same weights and batches every run
    text = load_text()
    tok = CharTokenizer(text)
    data = splits(tok, text)

    # the schedule: warmup to max_lr, then cosine down to a tenth of it
    schedule = LRSchedule()
    show(
        f'`lr`: { {s: f"{lr_at(s, 1000, schedule):.1e}" for s in (0, 99, 500, 1000)} }'
    )

    # a tiny model for a few steps, with no run: nothing written to runs/
    cfg = GPTConfig(d_vocab=tok.vocab_size, n_ctx=64, d_model=64, n_heads=4, n_layers=2)
    model = GPT(cfg).to('cuda')
    history = train(model, data, TrainConfig(steps=200, eval_every=100, eval_iters=10))
    show(history[-1])

    # a checkpoint round trip gives the same logits
    with tempfile.TemporaryDirectory() as d:
        save_checkpoint(
            Path(d) / 'checkpoint.pt',
            model,
            TrainConfig(),
            step=200,
            val_loss=history[-1].val_loss,
        )
        loaded = load_checkpoint(Path(d))
    x, _ = get_batch(data.val, batch_size=2, n_ctx=cfg.n_ctx)
    show(torch.equal(model(x), loaded(x)))

    idx = torch.tensor([tok.encode('\n')], device='cuda')
    show('\n`generation:`')
    print(tok.decode(generate(model, idx, 200)[0].tolist()))
