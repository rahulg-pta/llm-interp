"""Tests for the lecture milestones you build in my.py.

uv run pytest                 # every milestone
uv run pytest -k milestone1   # one milestone
"""

import pytest
import torch
from torch import Tensor

from gpt import GPT
from nbtools import show
from tokenizer import ENDOFTEXT, Tokenizer

TEXT = 'Once upon a time, there was a little'


@pytest.fixture(scope='session')
def loaded() -> tuple[GPT, Tokenizer]:
    """Loaded once for the whole run: loading the checkpoint takes a few seconds."""
    return load_tinystories()


@pytest.fixture
def model(loaded: tuple[GPT, Tokenizer]) -> GPT:
    return loaded[0]


@pytest.fixture
def tok(loaded: tuple[GPT, Tokenizer]) -> Tokenizer:
    return loaded[1]


@pytest.fixture
def idx(tok: Tokenizer) -> Tensor:
    return encode(tok, TEXT)


# ---- milestone 1: load the model, turn text into tokens ----

from interp.ai.my import encode, load_tinystories


def test_milestone1_model_is_the_tinystories_run(model: GPT):
    cfg = model.cfg
    assert (cfg.n_layers, cfg.d_model, cfg.n_heads) == (8, 512, 8)
    assert not cfg.tie_embed  # W_U its own matrix


def test_milestone1_model_is_ready_for_inference(model: GPT):
    assert not model.training  # eval mode
    assert next(model.parameters()).device.type == 'cuda'


def test_milestone1_encode_gives_one_row(idx: Tensor, tok: Tokenizer):
    assert idx.shape == (1, len(tok.encode(TEXT)) + 1)  # one row, the text plus the eot
    assert idx.dtype == torch.long  # nn.Embedding wants long ids
    assert idx.device.type == 'cuda'


def test_milestone1_encode_starts_with_eot(idx: Tensor, tok: Tokenizer):
    assert idx[0, 0].item() == tok.specials[ENDOFTEXT]
    assert tok.decode(idx[0, :1].tolist()) == ENDOFTEXT


def test_milestone1_encode_keeps_the_text(idx: Tensor, tok: Tokenizer):
    assert idx[0, 1:].tolist() == tok.encode(TEXT)
    assert tok.decode(idx[0, 1:].tolist()) == TEXT  # nothing lost on the way back


def test_milestone1_model_predicts_girl(model: GPT, tok: Tokenizer, idx: Tensor):
    """The right checkpoint, fed the right tokens, ends 'there was a little' well."""
    with torch.no_grad():
        logits = model(idx)  # [B T V]
    assert logits.shape == (1, idx.shape[1], model.cfg.d_vocab)
    assert tok.decode([int(logits[0, -1].argmax())]) == ' girl'


# ---- milestone 2: catch one activation with a hook ----

from interp.ai.my import get_act


def test_milestone2_catches_attn0_output(model: GPT, idx: Tensor):
    act = get_act(model, model.blocks[0].attn, idx)
    assert act.shape == (1, idx.shape[1], model.cfg.d_model)  # [B T D]


def test_milestone2_no_gradient_graph(model: GPT, idx: Tensor):
    """Only reading: no graph kept behind the activation (memory; .numpy() fails)."""
    act = get_act(model, model.blocks[0].attn, idx)
    assert not act.requires_grad


def test_milestone2_embed_is_a_row_lookup(model: GPT, idx: Tensor):
    """hook_embed's output is W_E's rows for the ids: nothing computed yet."""
    act = get_act(model, model.hook_embed, idx)
    show(act.shape, model.W_E.shape, idx.shape)
    assert torch.equal(act[0], model.W_E[idx[0]])


def test_milestone2_attn_adds_to_the_residual(model: GPT, idx: Tensor):
    """resid_mid = resid_pre + attn(...): the residual is added to, not replaced."""
    block = model.blocks[0]
    pre = get_act(model, block.hook_resid_pre, idx)
    mid = get_act(model, block.hook_resid_mid, idx)
    attn = get_act(model, block.attn, idx)
    torch.testing.assert_close(mid - pre, attn)


def test_milestone2_hook_is_removed(model: GPT, idx: Tensor):
    module = model.blocks[3].mlp
    get_act(model, module, idx)
    assert not module._forward_hooks  # a leftover hook would fire on every later run


def test_milestone2_hook_is_removed_after_an_error(model: GPT, idx: Tensor):
    """The forward pass fails (ids on cpu, model on cuda); the hook still goes."""
    module = model.blocks[3].mlp
    with pytest.raises(RuntimeError):
        get_act(model, module, idx.cpu())
    assert not module._forward_hooks


def test_milestone2_model_output_unchanged(model: GPT, idx: Tensor):
    """Hooks only look: get_act's own forward pass gives the usual logits. A hook that
    returned something would replace attn5's output, and the logits would change."""
    with torch.no_grad():
        clean = model(idx)
    # a hook on the model itself catches the logits of the pass inside get_act
    seen = []
    h = model.register_forward_hook(lambda module, args, out: seen.append(out))
    try:
        get_act(model, model.blocks[5].attn, idx)
    finally:
        h.remove()
    assert len(seen) == 1  # get_act runs the model once
    assert torch.equal(seen[0], clean)


# ---- milestone 3: run_with_cache, every write in one forward pass ----

from interp.ai.my import run_with_cache


def no_hooks_left(model: GPT) -> bool:
    return not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_milestone3_shapes(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    T, D, V, L = idx.shape[1], model.cfg.d_model, model.cfg.d_vocab, model.n_layers
    assert cache.logits.shape == (1, T, V)
    assert cache.embed.shape == (1, T, D)
    assert cache.pos.shape == (T, D)  # the same for every row: no batch dim
    assert len(cache.attn) == len(cache.mlp) == L
    assert all(a.shape == (1, T, D) for a in cache.attn + cache.mlp)
    assert cache.final.shape == (1, T, D)


def test_milestone3_logits_are_the_models(model: GPT, idx: Tensor):
    with torch.no_grad():
        assert torch.equal(run_with_cache(model, idx).logits, model(idx))


def test_milestone3_one_forward_pass(model: GPT, idx: Tensor):
    """Every write from the same pass: 18 get_act calls would run the model 18 times."""
    seen = []
    h = model.register_forward_hook(lambda module, args, out: seen.append(out))
    try:
        run_with_cache(model, idx)
    finally:
        h.remove()
    assert len(seen) == 1


def test_milestone3_writes_match_get_act(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(cache.embed, get_act(model, model.hook_embed, idx))
    torch.testing.assert_close(cache.pos, get_act(model, model.hook_pos_embed, idx))
    for i in (0, 3, 7):
        block = model.blocks[i]
        torch.testing.assert_close(cache.attn[i], get_act(model, block.attn, idx))
        torch.testing.assert_close(cache.mlp[i], get_act(model, block.mlp, idx))


def test_milestone3_final_is_what_enters_ln_final(model: GPT, idx: Tensor):
    """The residual stream after the last block, before ln_final normalizes it."""
    cache = run_with_cache(model, idx)
    last = get_act(model, model.blocks[-1].hook_resid_post, idx)
    torch.testing.assert_close(cache.final, last)


def test_milestone3_batch_of_two(model: GPT, tok: Tokenizer):
    """Two prompts of the same length as one batch: [2 T ...], pos still [T D]."""
    # 5 tokens each: rows of one tensor must be the same length
    idx = torch.cat(
        [encode(tok, 'Lily had a red ball'), encode(tok, 'Tom saw a big dog')]
    )
    cache = run_with_cache(model, idx)
    assert cache.embed.shape == (2, idx.shape[1], model.cfg.d_model)
    assert cache.pos.shape == (idx.shape[1], model.cfg.d_model)
    assert cache.attn[0].shape == cache.embed.shape


def test_milestone3_no_gradient_graph(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    assert not cache.logits.requires_grad
    assert not any(a.requires_grad for a in cache.attn + cache.mlp)


def test_milestone3_hooks_removed(model: GPT, idx: Tensor):
    run_with_cache(model, idx)
    assert no_hooks_left(model)


def test_milestone3_hooks_removed_after_an_error(model: GPT, idx: Tensor):
    with pytest.raises(RuntimeError):
        run_with_cache(model, idx.cpu())
    assert no_hooks_left(model)


# ---- milestone 4: the writes add up to the residual stream ----

from interp.ai.my import resid_before


def test_milestone4_shape(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    assert resid_before(cache, 3).shape == cache.embed.shape  # [B T D]


def test_milestone4_block0_input_is_embed_plus_pos(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    pre = get_act(model, model.blocks[0].hook_resid_pre, idx)
    torch.testing.assert_close(resid_before(cache, 0), pre)


def test_milestone4_every_block_input(model: GPT, idx: Tensor):
    """The residual entering block i is the sum of every write before it."""
    cache = run_with_cache(model, idx)
    for i in range(1, model.n_layers):
        pre = get_act(model, model.blocks[i].hook_resid_pre, idx)
        torch.testing.assert_close(resid_before(cache, i), pre)


def test_milestone4_all_writes_give_final(model: GPT, idx: Tensor):
    """Past the last block: all 18 writes add up to what enters ln_final."""
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(resid_before(cache, model.n_layers), cache.final)


def test_milestone4_batch_of_two(model: GPT, tok: Tokenizer):
    idx = torch.cat(
        [encode(tok, 'Lily had a red ball'), encode(tok, 'Tom saw a big dog')]
    )
    show(idx.shape)
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(resid_before(cache, model.n_layers), cache.final)


def test_milestone4_cache_untouched(model: GPT, idx: Tensor):
    """Summing must not change the writes it adds up (an in-place += on one would)."""
    cache = run_with_cache(model, idx)
    before = [t.clone() for t in (cache.embed, cache.pos, *cache.attn, *cache.mlp)]
    resid_before(cache, model.n_layers)
    resid_before(cache, 2)
    after = (cache.embed, cache.pos, *cache.attn, *cache.mlp)
    assert all(torch.equal(b, a) for b, a in zip(before, after, strict=True))


# ---- milestone 5: decompose, every write as one stacked tensor ----

from interp.ai.my import decompose


def test_milestone5_names_in_write_order(model: GPT, idx: Tensor):
    names = decompose(run_with_cache(model, idx)).names
    assert names[:4] == ['embed', 'pos', 'attn0', 'mlp0']
    assert names[-2:] == ['attn7', 'mlp7']
    assert len(names) == 2 + 2 * model.n_layers  # C = 18


def test_milestone5_stack_shape(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    stack = decompose(cache).stack
    C = 2 + 2 * model.n_layers
    assert stack.shape == (C, *cache.embed.shape)  # [C B T D]


def test_milestone5_names_match_rows(model: GPT, idx: Tensor):
    """stack[k] is the write names[k] names."""
    cache = run_with_cache(model, idx)
    d = decompose(cache)
    writes = {'embed': cache.embed}
    for i in range(model.n_layers):
        writes[f'attn{i}'] = cache.attn[i]
        writes[f'mlp{i}'] = cache.mlp[i]
    for name, row in zip(d.names, d.stack, strict=True):
        if name == 'pos':
            continue
        assert torch.equal(row, writes[name]), name


def test_milestone5_pos_row_is_pos_for_every_batch_row(model: GPT, tok: Tokenizer):
    """pos has no batch dim; its row in the stack is pos repeated per prompt."""
    idx = torch.cat(
        [encode(tok, 'Lily had a red ball'), encode(tok, 'Tom saw a big dog')]
    )
    cache = run_with_cache(model, idx)
    d = decompose(cache)
    row = d.stack[d.names.index('pos')]
    assert row.shape == cache.embed.shape
    assert torch.equal(row[0], cache.pos) and torch.equal(row[1], cache.pos)


def test_milestone5_stack_sums_to_final(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(decompose(cache).stack.sum(0), cache.final)


def test_milestone5_partial_sums_are_resid_before(model: GPT, idx: Tensor):
    """The first 2 + 2i rows add up to what enters block i (milestone 4)."""
    cache = run_with_cache(model, idx)
    stack = decompose(cache).stack
    for i in (0, 1, 4, model.n_layers):
        torch.testing.assert_close(stack[: 2 + 2 * i].sum(0), resid_before(cache, i))


# ---- milestone 6: how big is each write, over many prompts ----

from interp.ai.my import mean_write_norms

PROMPTS = [
    'Once upon a time, there was a little girl named Lily. She loved to play with her',
    'The cat was very hungry. She looked for food in the kitchen, but',
    'Tom saw a big dog',
]


def test_milestone6_one_number_per_write(model: GPT, tok: Tokenizer):
    norms = mean_write_norms(model, tok, PROMPTS)
    assert norms.shape == (2 + 2 * model.n_layers,)  # [C]


def test_milestone6_one_prompt(model: GPT, tok: Tokenizer):
    """Each write's norm per position (over D), mean over positions 1: (no eot)."""
    stack = decompose(run_with_cache(model, encode(tok, PROMPTS[0]))).stack
    expected = stack[:, 0, 1:].norm(dim=-1).mean(-1).cpu()  # [C]
    torch.testing.assert_close(mean_write_norms(model, tok, PROMPTS[:1]), expected)


def test_milestone6_eot_left_out(model: GPT, tok: Tokenizer):
    """Position 0 is the same eot in every prompt: counting it would pull every mean
    toward the eot's norms."""
    stack = decompose(run_with_cache(model, encode(tok, PROMPTS[2]))).stack
    with_eot = stack[:, 0].norm(dim=-1).mean(-1).cpu()  # [C]
    assert not torch.allclose(mean_write_norms(model, tok, PROMPTS[2:]), with_eot)


def test_milestone6_each_prompt_counts_once(model: GPT, tok: Tokenizer):
    """Prompts of different lengths (20, 16, 6 tokens with the eot): each prompt's mean,
    then the mean of those. A long prompt doesn't outweigh a short one."""
    per_prompt = [mean_write_norms(model, tok, [p]) for p in PROMPTS]
    torch.testing.assert_close(
        mean_write_norms(model, tok, PROMPTS), torch.stack(per_prompt).mean(0)
    )


def test_milestone6_order_of_prompts_doesnt_matter(model: GPT, tok: Tokenizer):
    torch.testing.assert_close(
        mean_write_norms(model, tok, PROMPTS),
        mean_write_norms(model, tok, PROMPTS[::-1]),
    )


def test_milestone6_ready_to_plot(model: GPT, tok: Tokenizer):
    """matplotlib wants cpu tensors without a graph."""
    norms = mean_write_norms(model, tok, PROMPTS)
    assert norms.device.type == 'cpu'
    assert not norms.requires_grad
    assert no_hooks_left(model)


# ---- milestone 7: how much of each write points along the final residual ----

from interp.ai.my import project_on_final


def test_milestone7_shape(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    proj = project_on_final(cache)
    assert proj.shape == (2 + 2 * model.n_layers, *cache.final.shape[:2])  # [C B T]


def test_milestone7_projections_add_up_to_final_norm(model: GPT, idx: Tensor):
    """Projection onto one fixed direction is linear, so the writes' projections add up
    to the projection of their sum: the final residual onto itself, its norm."""
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(project_on_final(cache).sum(0), cache.final.norm(dim=-1))


def test_milestone7_one_write_by_hand(model: GPT, idx: Tensor):
    """mlp0 at the last position: its dot with the final residual's unit vector."""
    cache = run_with_cache(model, idx)
    k = decompose(cache).names.index('mlp0')
    x = cache.final[0, -1]  # [D]
    expected = cache.mlp[0][0, -1] @ (x / x.norm())
    torch.testing.assert_close(project_on_final(cache)[k, 0, -1], expected)


def test_milestone7_at_most_the_write_norm(model: GPT, idx: Tensor):
    """|c · x̂| <= |c|: a write can't put more along a direction than its own length."""
    cache = run_with_cache(model, idx)
    proj = project_on_final(cache)
    norms = decompose(cache).stack.norm(dim=-1)  # [C B T]
    assert (proj.abs() <= norms + 1e-4).all()


def test_milestone7_some_writes_point_against(model: GPT, idx: Tensor):
    """Projections are signed: a write pointing away from the final residual is
    negative, which is the cancellation from milestone 3."""
    assert (project_on_final(run_with_cache(model, idx)) < 0).any()


def test_milestone7_scaling_final_changes_nothing(model: GPT, idx: Tensor):
    """Only final's direction matters, not its length."""
    cache = run_with_cache(model, idx)
    proj = project_on_final(cache)
    cache.final = cache.final * 3
    torch.testing.assert_close(project_on_final(cache), proj)


# ---- milestone 8: ln_final with its scale frozen, so the logits are a sum too ----

from interp.ai.my import frozen_ln


def test_milestone8_shape(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    stack = decompose(cache).stack
    assert frozen_ln(model, stack, cache.final).shape == stack.shape  # [C B T D]


def test_milestone8_adds_up_to_ln_final(model: GPT, idx: Tensor):
    """Summed over the writes, plus ln_final's bias, it's ln_final of the final residual."""
    cache = run_with_cache(model, idx)
    out = frozen_ln(model, decompose(cache).stack, cache.final)  # [C B T D]
    with torch.no_grad():
        expected = model.ln_final(cache.final)  # [B T D]
    torch.testing.assert_close(out.sum(0) + model.ln_final.bias, expected)


def test_milestone8_adds_up_to_the_logits(model: GPT, idx: Tensor):
    """Through W_U, each write gets its own logit vector; they add up to the logits."""
    cache = run_with_cache(model, idx)
    out = frozen_ln(model, decompose(cache).stack, cache.final)  # [C B T D]
    with torch.no_grad():
        per_write = out @ model.W_U  # [C B T V]
        bias = model.ln_final.bias @ model.W_U  # [V]
    torch.testing.assert_close(
        per_write.sum(0) + bias, cache.logits, atol=1e-3, rtol=1e-4
    )


def test_milestone8_one_write_by_hand(model: GPT, idx: Tensor):
    """mlp0 at the last position: centered, divided by final's std there, scaled by w."""
    cache = run_with_cache(model, idx)
    d = decompose(cache)
    k = d.names.index('mlp0')
    ln = model.ln_final
    c = cache.mlp[0][0, -1]  # [D]
    x = cache.final[0, -1]  # [D]
    sigma = (x.var(unbiased=False) + ln.eps).sqrt()
    with torch.no_grad():
        expected = (c - c.mean()) / sigma * ln.weight  # [D]
    torch.testing.assert_close(
        frozen_ln(model, d.stack, cache.final)[k, 0, -1], expected
    )


def test_milestone8_is_linear(model: GPT, idx: Tensor):
    """With the scale frozen, two writes in give the same as their sum in."""
    cache = run_with_cache(model, idx)
    a, b = cache.attn[3], cache.mlp[5]  # [B T D]
    two = frozen_ln(model, torch.stack([a, b]), cache.final)  # [2 B T D]
    one = frozen_ln(model, (a + b)[None], cache.final)  # [1 B T D]
    torch.testing.assert_close(two.sum(0), one[0])


def test_milestone8_constant_write_vanishes(model: GPT, idx: Tensor):
    """A write that adds the same number to every dim is removed by the centering."""
    cache = run_with_cache(model, idx)
    flat = torch.full_like(cache.final, 5.0)[None]  # [1 B T D]
    out = frozen_ln(model, flat, cache.final)
    torch.testing.assert_close(out, torch.zeros_like(out))


def test_milestone8_scale_comes_from_final_not_the_write(model: GPT, idx: Tensor):
    """Doubling a write doubles its output (the std is final's, not the write's own)."""
    cache = run_with_cache(model, idx)
    c = cache.mlp[7][None]  # [1 B T D]
    out = frozen_ln(model, c, cache.final)
    torch.testing.assert_close(frozen_ln(model, 2 * c, cache.final), 2 * out)


def test_milestone8_no_gradient_graph(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    assert not frozen_ln(model, decompose(cache).stack, cache.final).requires_grad
