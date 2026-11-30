"""Text data: Shakespeare as chars, TinyStories as BPE token bins, random batches.

N = tokens in a split. The other letters: [tool.basedpyright.dims] in pyproject.toml.
"""

from pathlib import Path
from types import SimpleNamespace as namespace
from typing import Protocol

import numpy as np
import regex
import torch
from torch import Tensor

from tokenizer import ENDOFTEXT, tinystories_tokenizer

DATA = Path(__file__).parents[1] / 'data'
TINYSTORIES = DATA / 'tinystories'  # train.bin, val.bin: uint16 token ids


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


class Splits(Protocol):  # what splits and tinystories_splits return
    # long[N] for chars; uint16[N] for TinyStories, read off disk (get_batch casts)
    train: Tensor  # [N]
    val: Tensor  # [N]
    # where windows may start: each story's eot for TinyStories; None for anywhere
    train_starts: Tensor | None
    val_starts: Tensor | None


def splits(tok: CharTokenizer, text: str, *, val_frac: float = 0.1) -> Splits:
    """text as one token stream, the last val_frac of it held out for validation."""
    data = torch.tensor(tok.encode(text), dtype=torch.long)  # [N]
    n = int((1 - val_frac) * len(data))
    return namespace(train=data[:n], val=data[n:], train_starts=None, val_starts=None)


# UTF-8 read as cp1252 in the source (about 1.3% of lines): a closing quote became "â€"
# plus a byte cp1252 has no character for, which got dropped. So a "â€" not followed
# by the rest of a sequence is a lost "”"
LOST_CLOSE_QUOTE = regex.compile(r'â€(?=[\x00-\x7f]|â|$)')
# one UTF-8 character read as cp1252: a lead byte (Â-ô) and its 1-3 continuation
# bytes (0x80-0xBF), each shown as its cp1252 character
_CONT = '[' + regex.escape(bytes(range(0x80, 0xC0)).decode('cp1252', 'ignore')) + ']'
MOJIBAKE = regex.compile(
    f'[\xc2-\xdf]{_CONT}|[\xe0-\xef]{_CONT}{{2}}|[\xf0-\xf4]{_CONT}{{3}}'
)
# what the other 98.7% of stories write instead: ASCII quotes, dashes and spaces
TO_ASCII = str.maketrans(
    {
        '“': '"',
        '”': '"',
        '„': '"',
        '‘': "'",
        '’': "'",
        '′': "'",
        '´': "'",
        '–': '-',
        '—': '-',
        '―': '-',
        '−': '-',
        '…': '...',
        '\xa0': ' ',
        '\u2005': ' ',
        '\u2009': ' ',
        '\u200a': ' ',
        '\u200b': '',
        '\xad': '',
        '\ufeff': '',
    }
)


def _redecode(m: regex.Match) -> str:
    try:
        return m[0].encode('cp1252').decode('utf-8')
    except UnicodeError:  # not mojibake after all: leave it
        return m[0]


def clean_story(s: str) -> str:
    """Undo the source's mis-decoded UTF-8, then ASCII quotes and dashes:
    'Mom said, â€œHi!â€' -> 'Mom said, "Hi!"'. Real accents (é, ñ) stay.
    """
    s = LOST_CLOSE_QUOTE.sub('”', s)
    for _ in range(2):  # a few were mis-decoded twice: Ã¢â‚¬â„¢ -> â€™ -> ’
        s = MOJIBAKE.sub(_redecode, s)
    return s.translate(TO_ASCII)


def write_tinystories_bin(src: Path, dst: Path, *, chunk_chars: int = 1 << 26) -> int:
    """src's stories as one stream of ids, each story followed by eot -> tokens written.

    Reads chunk_chars at a time: the whole file as one list of ints would not fit.
    """
    tok = tinystories_tokenizer()
    eot = tok.specials[ENDOFTEXT]
    n = 0
    rest = ''
    tmp = dst.with_suffix('.tmp')
    with src.open() as f, tmp.open('wb') as out:
        while chunk := f.read(chunk_chars):
            docs = (rest + chunk).split(ENDOFTEXT)
            rest = docs.pop()  # may be cut mid-story: it leads the next chunk
            stories = [clean_story(d).strip() for d in docs if d.strip()]
            for ids in tok.encode_batch(stories):
                ids.append(eot)
                np.array(ids, dtype=np.uint16).tofile(out)
                n += len(ids)
        if rest.strip():
            ids = [*tok.encode_ordinary(clean_story(rest).strip()), eot]
            np.array(ids, dtype=np.uint16).tofile(out)
            n += len(ids)
    tmp.replace(dst)  # a crash mid-write leaves no half bin behind
    return n


def tinystories_splits() -> Splits:
    """TinyStories train and validation as token ids, tokenized on first use, and
    the position of every eot: a window starting there begins a story, as a prompt
    starting with eot does.
    """
    TINYSTORIES.mkdir(parents=True, exist_ok=True)
    eot = tinystories_tokenizer().specials[ENDOFTEXT]
    out = {}
    for split, txt in {'train': 'train', 'val': 'validation'}.items():
        path = TINYSTORIES / f'{split}.bin'
        if not path.exists():
            from nbtools import show

            show(f'tokenizing `{txt}` (once)')
            n = write_tinystories_bin(DATA / f'tinystories_{txt}.txt', path)
            show(f'`{split}`: {n:,} tokens')
        # mode 'c': copy-on-write, so torch gets a writable array and no warning;
        # nothing is read until a batch asks for it
        ids = np.memmap(path, dtype=np.uint16, mode='c')
        out[split] = torch.from_numpy(ids)
        # one pass over the file, about a second for train
        out[f'{split}_starts'] = torch.from_numpy(np.flatnonzero(ids == eot))
    return namespace(
        train=out['train'],
        val=out['val'],
        train_starts=out['train_starts'],
        val_starts=out['val_starts'],
    )


def get_batch(
    d: Tensor,
    *,
    batch_size: int,
    n_ctx: int,
    starts: Tensor | None = None,
    device: str = 'cuda',
) -> tuple[Tensor, Tensor]:
    """batch_size random windows of d; y is x shifted one token ahead. With starts,
    each window begins at one of them.
    """
    # d: long[N]
    # out: x, y each long[B T]
    if starts is None:
        ix = torch.randint(len(d) - n_ctx, (batch_size,))  # long[B]
    else:
        ix = starts[torch.randint(len(starts), (batch_size,))]
        # the last few stories have no full window after them: pull it back
        ix = ix.clamp(max=len(d) - n_ctx - 1)
    x = torch.stack([d[i : i + n_ctx] for i in ix])  # [B T]
    y = torch.stack([d[i + 1 : i + 1 + n_ctx] for i in ix])  # [B T]
    # long, whatever d holds (TinyStories is uint16 on disk)
    return x.to(device).long(), y.to(device).long()  # each long[B T]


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

    x, y = get_batch(data.train, batch_size=4, n_ctx=8)
    show(x.shape, y.shape)
    # the same window, one character later
    show(
        f'`x[0]`: {tok.decode(x[0].tolist())!r}',
        f'`y[0]`: {tok.decode(y[0].tolist())!r}',
    )
