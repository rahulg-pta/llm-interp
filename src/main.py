"""Training runs: train a GPT on Shakespeare chars or TinyStories, log it to
runs/<prefix>_<timestamp>/, then sample from its best checkpoint.

    uv run python src/main.py --steps 200
    uv run python src/main.py --data tinystories  # tokenizes data/ on first use
    uv run python src/main.py --data tinystories --rope  # runs/tinystories_rope_<time>
"""

import argparse
from dataclasses import asdict

import torch

from data import CharTokenizer, load_text, splits, tinystories_splits
from gpt import GPT, GPTConfig
from logger import Run
from nbtools import show
from tokenizer import ENDOFTEXT, tinystories_tokenizer
from train import TrainConfig, generate, load_checkpoint, train

# per dataset: the steps when --steps is not given, and the prefix of its runs
# TinyStories: 30000 steps x 32 x 512 = 492M tokens, about one pass over train
DEFAULT_STEPS = {'shakespeare': TrainConfig.steps, 'tinystories': 30000}
PREFIX = {'shakespeare': 'shakespeare_char', 'tinystories': 'tinystories'}


def main():
    parser = argparse.ArgumentParser(
        description='Train a GPT on Shakespeare chars or TinyStories.'
    )
    parser.add_argument(
        '--data',
        choices=list(PREFIX),
        default='shakespeare',
        help='dataset (default: %(default)s)',
    )
    parser.add_argument(
        '--steps',
        type=int,
        help=f'optimizer steps (default: {DEFAULT_STEPS})',
    )
    parser.add_argument(
        '--rope',
        action='store_true',
        help='RoPE in attention instead of learned positions; runs/<prefix>_rope_<time>',
    )
    args = parser.parse_args()

    torch.manual_seed(0)  # the same weights and batches every run
    torch.set_float32_matmul_precision('high')
    if args.data == 'tinystories':
        tok = tinystories_tokenizer()
        data = tinystories_splits()
        # the shape llm/src/interp's lectures were read off (8 x 512, context 512),
        # with plain LayerNorm, GELU MLP and learned positions, as TransformerLens has
        gpt_cfg = GPTConfig(
            d_vocab=tok.vocab_size,
            n_ctx=512,
            d_model=512,
            n_heads=8,
            n_layers=8,
            tie_embed=False,  # W_U its own matrix, for interp
            rope=args.rope,
        )
        # 16k tokens a step either way; an eval is 100 batches, so not every 100 steps
        train_kw = {'batch_size': 32, 'eval_every': 500, 'snapshots': True}
        prompt = [tok.specials[ENDOFTEXT]]  # a story starts after an eot
    else:
        text = load_text()
        tok = CharTokenizer(text)
        data = splits(tok, text)
        gpt_cfg = GPTConfig(
            d_vocab=tok.vocab_size,
            n_ctx=256,
            d_model=256,
            n_heads=8,
            n_layers=6,
            rope=args.rope,
        )
        prompt = tok.encode('\n')
        train_kw = {}

    train_cfg = TrainConfig(steps=args.steps or DEFAULT_STEPS[args.data], **train_kw)
    model = GPT(gpt_cfg).to('cuda')
    config = {'data': args.data, 'gpt': asdict(gpt_cfg), 'train': asdict(train_cfg)}
    # its own prefix: latest_run('tinystories') still finds the learned-positions run
    prefix = PREFIX[args.data] + ('_rope' if args.rope else '')
    with Run(prefix, config) as run:
        show(f'`params`: {sum(p.numel() for p in model.parameters()):,}')
        train(model, data, train_cfg, run)
        # inside the run, so the sample lands in its run.log too. The best val loss
        # can come before the last step, so sample from that model
        model = load_checkpoint(run.dir)
        idx = torch.tensor([prompt], device='cuda')
        show('\n`generation:`')
        out = generate(model, idx, 500, temperature=0.8, top_p=0.95)
        print(tok.decode(out[0].tolist()))


if __name__ == '__main__':
    main()
