"""Training runs: train a GPT on Shakespeare chars, log it to
runs/<prefix>_<timestamp>/, then sample from its best checkpoint.

    uv run python src/main.py --steps 200
"""

import argparse
from dataclasses import asdict

import torch

from data import CharTokenizer, load_text, splits
from gpt import GPT, GPTConfig
from logger import Run
from nbtools import show
from train import TrainConfig, generate, load_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description='Train a GPT on Shakespeare chars.')
    parser.add_argument(
        '--steps',
        type=int,
        default=TrainConfig.steps,
        help='optimizer steps (default: %(default)s)',
    )
    args = parser.parse_args()

    torch.manual_seed(0)  # the same weights and batches every run
    torch.set_float32_matmul_precision('high')
    text = load_text()
    tok = CharTokenizer(text)
    data = splits(tok, text)

    gpt_cfg = GPTConfig(
        d_vocab=tok.vocab_size, n_ctx=256, d_model=256, n_heads=8, n_layers=6
    )
    train_cfg = TrainConfig(steps=args.steps)
    model = GPT(gpt_cfg).to('cuda')
    config = {'gpt': asdict(gpt_cfg), 'train': asdict(train_cfg)}
    with Run('shakespeare_char', config) as run:
        show(f'`params`: {sum(p.numel() for p in model.parameters()):,}')
        train(model, data, train_cfg, run)
        # inside the run, so the sample lands in its run.log too. The best val loss
        # can come before the last step, so sample from that model
        model = load_checkpoint(run.dir)
        idx = torch.tensor([tok.encode('\n')], device='cuda')
        show('\n`generation:`')
        print(tok.decode(generate(model, idx, 500)[0].tolist()))


if __name__ == '__main__':
    main()
