"""Text data: a char tokenizer, train/val splits, random batches.

dims:
    N = tokens in a split
    B = batch_size          rows in a batch
    T = block_size          context length
"""

from pathlib import Path
from types import SimpleNamespace as namespace
from typing import Protocol

import torch
from torch import Tensor

DATA = Path(__file__).parents[1] / 'data'


class CharTokenizer:
    """One token per distinct character of the text it was built from."""

    def __init__(self, text: str):
        self.itoc = sorted(set(text))
        self.ctoi = {c: i for i, c in enumerate(self.itoc)}
        self.vocab_size = len(self.itoc)

    def encode(self, s: str) -> list[int]:
        return [self.ctoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.itoc[i] for i in ids)


def load_text(path: Path = DATA / 'input.txt') -> str:
    return path.read_text()


class Splits(Protocol):  # what splits returns
    train: Tensor  # long[N]
    val: Tensor  # long[N]


def splits(tok: CharTokenizer, text: str, *, val_frac: float = 0.1) -> Splits:
    """text as one token stream, the last val_frac of it held out for validation."""
    data = torch.tensor(tok.encode(text), dtype=torch.long)  # [N]
    n = int((1 - val_frac) * len(data))
    return namespace(train=data[:n], val=data[n:])


def get_batch(
    d: Tensor, *, batch_size: int, block_size: int, device: str = 'cuda'
) -> tuple[Tensor, Tensor]:
    """batch_size random windows of d; y is x shifted one token ahead."""
    # d: long[N]
    # out: x, y [?]
    ix = torch.randint(len(d) - block_size, (batch_size,))  # [?]
    x = torch.stack([d[i : i + block_size] for i in ix])  # [B, T]
    y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])  # [B, T]
    return x.to(device), y.to(device)  # [?]


if __name__ == '__main__':
    from nbtools import show

    torch.manual_seed(0)  # the same batch every run
    text = load_text()
    tok = CharTokenizer(text)
    data = splits(tok, text)
    show(
        f'`vocab`: {tok.vocab_size}',
        f'`train tokens`: {len(data.train):,}',
        f'`val tokens`: {len(data.val):,}',
    )

    ids = tok.encode('hello world')
    show(ids, f'`decoded`: {tok.decode(ids)!r}')

    x, y = get_batch(data.train, batch_size=4, block_size=8)
    show(x.shape, y.shape)
    # the same window, one character later
    show(
        f'`x[0]`: {tok.decode(x[0].tolist())!r}',
        f'`y[0]`: {tok.decode(y[0].tolist())!r}',
    )
