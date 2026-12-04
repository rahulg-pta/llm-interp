"""Tests for the lecture 3 (direct logit attribution) milestones you build in my.py.

uv run pytest src/interp/ai/test_03_milestones.py                 # every milestone
uv run pytest src/interp/ai/test_03_milestones.py -k milestone1   # one milestone
"""

import pytest
import torch
from torch import Tensor

from gpt import GPT
from interp.ai.my import Cache, encode, load_tinystories, run_with_cache
from tokenizer import Tokenizer

TEXT = 'Tom and Sue went to the park. Tom gave the ball to'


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


# ---- milestone 1: split an attention write into its heads ----

from interp.ai.my import head_writes


def test_milestone1_cache_keeps_z(model: GPT, cache: Cache):
    cfg = model.cfg
    B, T, _ = cache.final.shape
    assert len(cache.z) == cfg.n_layers
    for z in cache.z:
        assert z.shape == (B, T, cfg.n_heads, cfg.d_head)  # [B T H Dh]


def test_milestone1_no_hooks_left(model: GPT, cache: Cache):
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_milestone1_shape(model: GPT, cache: Cache):
    B, T, D = cache.final.shape
    assert head_writes(model, cache, 3).shape == (B, T, model.cfg.n_heads, D)


def test_milestone1_heads_and_bias_give_attn(model: GPT, cache: Cache):
    """In every layer. The bias is added once, and belongs to no head."""
    for i, block in enumerate(model.blocks):
        total = head_writes(model, cache, i).sum(2) + block.attn.out.bias  # [B T D]
        torch.testing.assert_close(total.detach(), cache.attn[i], atol=1e-4, rtol=1e-3)


def test_milestone1_each_head_alone(model: GPT, cache: Cache):
    """Zero the other heads, and attn.out gives this head's write plus the bias."""
    layer = 6
    out = model.blocks[layer].attn.out
    writes = head_writes(model, cache, layer)  # [B T H D]
    for h in range(model.cfg.n_heads):
        alone = torch.zeros_like(cache.z[layer])  # [B T H Dh]
        alone[:, :, h] = cache.z[layer][:, :, h]
        expected = (out(alone.flatten(2)) - out.bias).detach()  # [B T D]
        torch.testing.assert_close(writes[:, :, h], expected, atol=1e-4, rtol=1e-3)


def test_milestone1_no_gradient_graph(model: GPT, cache: Cache):
    """Only reading: no graph kept behind the writes (memory; .numpy() fails)."""
    assert not head_writes(model, cache, 0).requires_grad


# ---- milestone 2: who pushes for Sue? ----

from interp.ai.my import decompose_heads, dla


@pytest.fixture
def names(loaded: tuple[GPT, Tokenizer]) -> tuple[Cache, Tensor, Tensor]:
    """Two prompts with their own pair of names: the cache, the right and wrong ids."""
    model, tok = loaded
    prompt = '{0} and {1} went to the park. {0} gave the ball to'
    pairs = [('Tom', 'Sue'), ('Lily', 'Max')]
    idx = torch.cat([encode(tok, prompt.format(*p)) for p in pairs])  # long[B T]
    right = torch.tensor([tok.encode(' ' + b)[0] for _, b in pairs], device=idx.device)
    wrong = torch.tensor([tok.encode(' ' + a)[0] for a, _ in pairs], device=idx.device)
    return run_with_cache(model, idx), right, wrong


def test_milestone2_names_in_order(model: GPT, cache: Cache):
    expected = ['embed', 'pos']
    for i in range(model.n_layers):
        expected += [f'L{i}H{h}' for h in range(model.cfg.n_heads)]
        expected += [f'b{i}', f'mlp{i}']
    assert list(decompose_heads(model, cache).names) == expected


def test_milestone2_writes_add_up_to_final(model: GPT, cache: Cache):
    stack = decompose_heads(model, cache).stack
    assert stack.shape == (82, *cache.final.shape)  # [C B T D]
    torch.testing.assert_close(stack.sum(0), cache.final, atol=1e-3, rtol=1e-3)


def test_milestone2_each_write_in_its_place(model: GPT, cache: Cache):
    comps = decompose_heads(model, cache)
    write = dict(zip(comps.names, comps.stack, strict=True))  # {str: [B T D]}
    bias = model.blocks[5].attn.out.bias.detach().expand_as(cache.final)
    torch.testing.assert_close(write['embed'], cache.embed)
    torch.testing.assert_close(write['pos'][0], cache.pos)
    torch.testing.assert_close(write['L6H2'], head_writes(model, cache, 6)[:, :, 2])
    torch.testing.assert_close(write['b5'], bias)
    torch.testing.assert_close(write['mlp7'], cache.mlp[7])


def test_milestone2_shares_give_the_logit_difference(
    model: GPT, names: tuple[Cache, Tensor, Tensor]
):
    """In each prompt, with its own names. ln_final's bias belongs to no write."""
    cache, right, wrong = names
    shares = dla(model, cache, right, wrong)
    assert shares.shape == (82, 2)  # [C B]
    logit_bias = (model.ln_final.bias @ model.W_U).detach()  # [V]
    for b, (r, w) in enumerate(zip(right, wrong, strict=True)):
        logits = cache.logits[b, -1]  # [V]
        total = shares[:, b].sum() + logit_bias[r] - logit_bias[w]
        torch.testing.assert_close(total, logits[r] - logits[w], atol=1e-2, rtol=1e-2)


def test_milestone2_swapping_the_names_flips_the_sign(
    model: GPT, names: tuple[Cache, Tensor, Tensor]
):
    cache, right, wrong = names
    torch.testing.assert_close(
        dla(model, cache, right, wrong), -dla(model, cache, wrong, right)
    )


def test_milestone2_no_gradient_graph(model: GPT, names: tuple[Cache, Tensor, Tensor]):
    assert not decompose_heads(model, names[0]).stack.requires_grad
    assert not dla(model, *names).requires_grad


# ---- milestone 3: is it the same heads every time? ----

from interp.ai.my import name_dla

TEMPLATES = [  # different lengths
    '{A} and {B} went to the park. {B} gave the ball to',
    'One day, {A} and {B} found a shiny stone. {B} showed the stone to',
]
PAIRS = [('Sue', 'Tom'), ('Max', 'Lily'), ('Tom', 'Sue')]


def test_milestone3_shapes(model: GPT, loaded: tuple[GPT, Tokenizer]):
    res = name_dla(model, loaded[1], TEMPLATES, PAIRS)
    assert res.shares.shape == (82, 6)  # [C N]
    assert res.diffs.shape == (6,)  # [N]
    assert res.shares.device.type == res.diffs.device.type == 'cpu'


def test_milestone3_same_as_each_prompt_alone(
    model: GPT, loaded: tuple[GPT, Tokenizer]
):
    """In order: all pairs of the first template, then all pairs of the second."""
    tok = loaded[1]
    res = name_dla(model, tok, TEMPLATES, PAIRS)
    prompts = [(t, a, b) for t in TEMPLATES for a, b in PAIRS]
    for n, (t, a, b) in enumerate(prompts):
        cache = run_with_cache(model, encode(tok, t.format(A=a, B=b)))
        right, wrong = tok.encode(' ' + a), tok.encode(' ' + b)  # one token each
        ids = torch.tensor([right, wrong], device=cache.logits.device)  # long[2 1]
        shares = dla(model, cache, ids[0], ids[1])[:, 0].cpu()  # [C]
        logits = cache.logits[0, -1]  # [V]
        diff = (logits[right[0]] - logits[wrong[0]]).cpu()
        torch.testing.assert_close(res.shares[:, n], shares, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(res.diffs[n], diff, atol=1e-2, rtol=1e-2)


def test_milestone3_shares_give_the_diffs(model: GPT, loaded: tuple[GPT, Tokenizer]):
    tok = loaded[1]
    res = name_dla(model, tok, TEMPLATES, PAIRS)
    logit_bias = (model.ln_final.bias @ model.W_U).detach().cpu()  # [V]
    bias = torch.stack(
        [
            logit_bias[tok.encode(' ' + a)[0]] - logit_bias[tok.encode(' ' + b)[0]]
            for _ in TEMPLATES
            for a, b in PAIRS
        ]
    )  # [N]
    torch.testing.assert_close(res.shares.sum(0) + bias, res.diffs, atol=1e-2, rtol=0)
