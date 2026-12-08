"""Tests for the lecture 4 (attention patterns) milestones you build in my.py.

uv run pytest src/interp/ai/test_04_milestones.py                 # every milestone
uv run pytest src/interp/ai/test_04_milestones.py -k milestone1   # one milestone
"""

import pytest
import torch
from einops import einsum
from torch import Tensor

from gpt import GPT
from interp.ai.my import Cache, encode, load_tinystories, run_with_cache
from tokenizer import ENDOFTEXT, Tokenizer

TEXT = (
    'Once upon a time, there was a little girl named Lily. She loved to play with her'
)


@pytest.fixture(scope='session')
def loaded() -> tuple[GPT, Tokenizer]:
    """Loaded once for the whole run: loading the checkpoint takes a few seconds."""
    return load_tinystories()


@pytest.fixture
def model(loaded: tuple[GPT, Tokenizer]) -> GPT:
    return loaded[0]


@pytest.fixture
def cache(loaded: tuple[GPT, Tokenizer]) -> Cache:
    model, tok = loaded
    return run_with_cache(model, encode(tok, TEXT))


# ---- milestone 1: rebuild a head's attention pattern ----

from interp.ai.my import attention_pattern


def test_milestone1_shape(model: GPT, cache: Cache):
    B, T, _ = cache.final.shape
    assert attention_pattern(model, cache, 3).shape == (B, model.cfg.n_heads, T, T)


def test_milestone1_rows_sum_to_one_and_no_future(model: GPT, cache: Cache):
    pattern = attention_pattern(model, cache, 5)  # [B H T T]
    T = pattern.shape[-1]
    torch.testing.assert_close(pattern.sum(-1), torch.ones_like(pattern[..., 0]))
    future = torch.ones(T, T, dtype=torch.bool, device=pattern.device).triu(1)
    assert (pattern[..., future] == 0).all()


def test_milestone1_pattern_times_values_gives_z(
    model: GPT, loaded: tuple[GPT, Tokenizer]
):
    """In every layer: weighting each head's values by its pattern is what the head
    output in the forward pass."""
    tok = loaded[1]
    idx = encode(tok, TEXT)
    seen = {}  # what each attention got as input, caught by a hook

    def catch(i: int):
        def hook(module, args):
            seen[i] = args[0]

        return hook

    handles = [
        block.attn.register_forward_pre_hook(catch(i))
        for i, block in enumerate(model.blocks)
    ]
    try:
        cache = run_with_cache(model, idx)
    finally:
        for h in handles:
            h.remove()
    for i, block in enumerate(model.blocks):
        v = einsum(seen[i], block.attn.W_V, 'B T D, H D Dh -> B H T Dh')
        z = einsum(
            attention_pattern(model, cache, i), v, 'B H Tq Tk, B H Tk Dh -> B Tq H Dh'
        )
        torch.testing.assert_close(z.detach(), cache.z[i], atol=1e-4, rtol=1e-3)


def test_milestone1_no_gradient_graph(model: GPT, cache: Cache):
    assert not attention_pattern(model, cache, 0).requires_grad


# ---- milestone 2: habits ----

from interp.ai.my import habit_scores


def test_milestone2_shapes(model: GPT, cache: Cache):
    patterns = torch.stack(
        [attention_pattern(model, cache, i) for i in range(model.n_layers)]
    )  # [L B H T T]
    scores = habit_scores(patterns)
    for s in (scores.prev, scores.first, scores.own):
        assert s.shape == (model.n_layers, model.cfg.n_heads)  # [L H]
        assert ((s >= 0) & (s <= 1)).all()


def test_milestone2_hand_built_heads():
    """Four heads with T = 6, each the same in 2 prompts and 2 layers:
    0 looks one back, 1 looks at position 0, 2 looks at itself, 3 spreads evenly."""
    T = 6
    back = torch.zeros(T, T)
    back[0, 0] = 1
    back[torch.arange(1, T), torch.arange(T - 1)] = 1
    first = torch.zeros(T, T)
    first[:, 0] = 1
    own = torch.eye(T)
    even = torch.ones(T, T).tril()
    even = even / even.sum(-1, keepdim=True)
    heads = torch.stack([back, first, own, even])  # [H T T]
    patterns = heads.expand(2, 2, 4, T, T)  # [L B H T T]

    scores = habit_scores(patterns)
    # at query 1, the previous token IS position 0: that one counts for both
    q = torch.arange(1, T)  # the query positions scored
    spread = (1 / (q + 1)).mean()  # an even head gives each key 1 / (q + 1)
    p = 1 / (T - 1)
    expected = {
        'prev': [1, p, 0, spread],
        'first': [p, 1, 0, spread],
        'own': [0, 0, 1, spread],
    }
    for name, row in expected.items():
        torch.testing.assert_close(
            getattr(scores, name), torch.tensor(row).expand(2, 4), msg=name
        )


# ---- milestone 3: looking for the same token ----

from interp.ai.my import duplicate_scores

N = 20


@pytest.fixture
def repeated(loaded: tuple[GPT, Tokenizer]) -> Tensor:
    """3 rows: eot, N random tokens, the same N again."""
    model, tok = loaded
    g = torch.Generator().manual_seed(0)
    rand = torch.randint(100, 4000, (3, N), generator=g)  # long[3 N]
    eot = torch.tensor(tok.specials[ENDOFTEXT])
    return torch.cat([eot.expand(3, 1), rand, rand], 1).cuda()  # long[3 2N+1]


def test_milestone3_shape(model: GPT, repeated: Tensor):
    scores = duplicate_scores(model, repeated, N)
    assert scores.shape == (model.n_layers, model.cfg.n_heads)  # [L H]
    assert ((scores >= 0) & (scores <= 1)).all()


def test_milestone3_the_right_entries(model: GPT, repeated: Tensor):
    """Token i of the second copy (position N + 1 + i) looks at position 1 + i."""
    scores = duplicate_scores(model, repeated, N)
    cache = run_with_cache(model, repeated)
    for layer in (0, 3, 7):
        pattern = attention_pattern(model, cache, layer)  # [B H T T]
        for h in (0, 2, 5):
            entries = [
                pattern[b, h, N + 1 + i, 1 + i] for b in range(3) for i in range(N)
            ]
            expected = torch.stack(entries).mean()
            torch.testing.assert_close(scores[layer, h], expected, atol=1e-5, rtol=1e-4)


# ---- milestone 4: the name task, who looks where? ----

from interp.ai.my import name_attention

TEMPLATES = [  # different lengths
    '{A} and {B} went to the park. {B} gave the ball to',
    'One day, {A} and {B} found a shiny stone. {B} showed the stone to',
]
PAIRS = [('Sue', 'Tom'), ('Max', 'Lily'), ('Tom', 'Sue')]


def test_milestone4_shapes(model: GPT, loaded: tuple[GPT, Tokenizer]):
    res = name_attention(model, loaded[1], TEMPLATES, PAIRS)
    for name in ('io', 's1', 's2', 's2_to_s1'):
        out = getattr(res, name)
        assert out.shape == (model.n_layers, model.cfg.n_heads, 6), name  # [L H N]
        assert out.device.type == 'cpu', name


def test_milestone4_same_as_each_prompt_alone(
    model: GPT, loaded: tuple[GPT, Tokenizer]
):
    """In order: all pairs of the first template, then all pairs of the second."""
    tok = loaded[1]
    res = name_attention(model, tok, TEMPLATES, PAIRS)
    prompts = [(t, a, b) for t in TEMPLATES for a, b in PAIRS]
    for n, (t, a, b) in enumerate(prompts):
        idx = encode(tok, t.format(A=a, B=b))  # long[1 T]
        # a name at the start has no space in front: compare stripped strings
        words = [tok.decode([i]).strip() for i in idx[0].tolist()]
        io = words.index(a)
        s1, s2 = [k for k, w in enumerate(words) if w == b]
        cache = run_with_cache(model, idx)
        for layer in range(model.n_layers):
            pattern = attention_pattern(model, cache, layer)[0].cpu()  # [H T T]
            expected = {
                'io': pattern[:, -1, io],
                's1': pattern[:, -1, s1],
                's2': pattern[:, -1, s2],
                's2_to_s1': pattern[:, s2, s1],
            }  # each [H]
            for name, want in expected.items():
                torch.testing.assert_close(
                    getattr(res, name)[layer, :, n],
                    want,
                    atol=1e-4,
                    rtol=1e-3,
                    msg=f'{name}, layer {layer}, prompt {n}',
                )
