"""Byte-level BPE: regex pre-split, count adjacent pairs, merge the most frequent,
repeat.

`Tokenizer` keeps the merge table (trained here, saved as json) and encodes and
decodes with tiktoken built from that table: Rust, threaded, so the whole corpus
tokenizes in under a minute.

Ported from llm/src/video/tokenizer.py, without the GPT-2 table and the backend flag.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import regex
import tiktoken

TOKENIZERS = Path(__file__).parents[1] / 'tokenizer'
# TinyStories' table: 3840 merges learned on the stories, then <|endoftext|> as 4096
TINYSTORIES = TOKENIZERS / 'bpe_ts_4097.json'

# GPT-2's pre-tokenizer. Merges never cross a chunk boundary, which is what stops
# "dog." and " the" from becoming single tokens.
GPT2_PAT = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
# GPT-4's: case-insensitive contractions, digits capped at 3, punctuation keeps its
# trailing newlines. The TinyStories table was trained with this one.
GPT4_PAT = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

ENDOFTEXT = '<|endoftext|>'


def merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
    """Replace every occurrence of `pair` with `idx`.

    The `i += 2` is what makes [1,1,1] merge to [99,1] and not [99,99]: a token
    consumed by one merge cannot also feed the next.
    """
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(
        self,
        pat: str = GPT2_PAT,
        *,
        merges: dict[tuple[int, int], int] | None = None,  # (a, b) -> new id
        byte_ids: list[int] | None = None,  # byte value -> id
        specials: dict[str, int] | None = None,
    ):
        self.pat = pat
        self.merges = dict(merges or {})
        self.byte_ids = list(byte_ids or range(256))
        self.specials = dict(specials or {})
        self._build()

    def _build(self) -> None:
        """vocab from the merges, then tiktoken over it."""
        # merges are in learned order, so both halves of an id always exist first
        self.vocab = {i: bytes([b]) for b, i in enumerate(self.byte_ids)}
        for (a, b), idx in self.merges.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        self.enc = tiktoken.Encoding(
            name='llm_interp',
            pat_str=self.pat,
            mergeable_ranks={b: i for i, b in self.vocab.items()},
            special_tokens=self.specials,
        )

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def train(self, text: str, vocab_size: int) -> None:
        """Learn vocab_size - 256 merges, most frequent pair first.

        Counting unique chunks once and carrying their multiplicity is the only
        reason this finishes: a corpus of N chunks collapses to its distinct ones.
        """
        self.merges = {}
        self.byte_ids = list(range(256))
        chunks = Counter(regex.findall(self.pat, text))
        corpus = [(list(c.encode()), n) for c, n in chunks.items()]
        for i in range(vocab_size - 256):
            stats: dict[tuple[int, int], int] = {}
            for ids, n in corpus:
                for a, b in pairwise(ids):
                    stats[(a, b)] = stats.get((a, b), 0) + n
            if not stats:
                break
            pair = max(stats, key=lambda p: stats[p])
            idx = 256 + i
            corpus = [(merge(ids, pair, idx), n) for ids, n in corpus]
            self.merges[pair] = idx
        self._build()

    def encode(self, text: str) -> list[int]:
        """Special tokens ("<|endoftext|>") as their one id each."""
        return self.enc.encode(text, allowed_special='all')

    def encode_ordinary(self, text: str) -> list[int]:
        """No special tokens: "<|endoftext|>" comes back as its literal characters."""
        return self.enc.encode_ordinary(text)

    def encode_batch(self, texts: list[str], num_threads: int = 8) -> list[list[int]]:
        """encode_ordinary on each text, in threads."""
        return self.enc.encode_ordinary_batch(texts, num_threads=num_threads)

    def decode(self, ids: list[int]) -> str:
        # a slice of ids can cut a multi-byte character in half: it decodes to �
        return self.enc.decode(ids)

    def save(self, path: str | Path) -> None:
        # merges carry explicit ids, so a table needn't number them 256, 257, ...
        Path(path).write_text(
            json.dumps(
                {
                    'pat': self.pat,
                    'byte_ids': self.byte_ids,
                    'merges': [[a, b, idx] for (a, b), idx in self.merges.items()],
                    'specials': self.specials,
                }
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        obj = json.loads(Path(path).read_text())
        return cls(
            obj['pat'],
            merges={(a, b): idx for a, b, idx in obj['merges']},
            byte_ids=obj['byte_ids'],
            specials=obj['specials'],
        )


def tinystories_tokenizer() -> Tokenizer:
    """The table the TinyStories bins are written with: ids mean nothing without it."""
    return Tokenizer.load(TINYSTORIES)


if __name__ == '__main__':
    import tempfile

    from nbtools import show

    # merge: one merge step. It does not reuse a token it just consumed
    show(merge([1, 2, 1, 2, 3], (1, 2), 99), merge([1, 1, 1], (1, 1), 99))

    # train: learn vocab_size - 256 merges; a bigger vocab is fewer tokens
    text = Path(__file__).with_name('gpt.py').read_text() * 4
    for vocab_size in (320, 512):
        tok = Tokenizer()
        tok.train(text, vocab_size)
        n_tokens = len(tok.encode(text))
        show(f'`vocab {vocab_size}`: {len(text) / n_tokens:.2f} chars/token')
    show(list(tok.merges.items())[:3], tok.vocab[256], tok.vocab[511])

    # tinystories_tokenizer: the table the TinyStories bins are written with
    ts = tinystories_tokenizer()
    show(f'`vocab`: {ts.vocab_size}', ts.specials)

    # encode keeps <|endoftext|> as one id; encode_ordinary spells it out
    story = f'Once upon a time, Lily saw a big red ball.\n{ENDOFTEXT}\nThe end.'
    ids = ts.encode(story)
    show(ids, [ts.decode([i]) for i in ids])
    show(ts.encode_ordinary(ENDOFTEXT))
    show(ts.encode_batch(['Once upon a time', 'The end.']))

    # decode: ids back to text; a cut multi-byte character becomes � instead of raising
    show(ts.decode(ids) == story, ts.decode(ts.encode('🚀')[:1]))

    # save / load: the same table back from json
    with tempfile.TemporaryDirectory() as d:
        ts.save(Path(d) / 'tok.json')
        back = Tokenizer.load(Path(d) / 'tok.json')
    show(back.encode(story) == ids)
