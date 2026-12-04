"""Tests for the lecture 2 (logit lens) milestones you build in my.py.

uv run pytest src/interp/ai/test_02_milestones.py                 # every milestone
uv run pytest src/interp/ai/test_02_milestones.py -k milestone1   # one milestone
"""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical, kl_divergence

from data import get_batch, tinystories_splits
from gpt import GPT
from interp.ai.my import Cache, encode, load_tinystories, resid_before, run_with_cache
from tokenizer import Tokenizer

TEXT = 'Once upon a time, there was a little'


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


# ---- milestone 1: read a prediction from any depth ----

from interp.ai.my import logit_lens


def test_milestone1_shape(model: GPT, cache: Cache):
    lens = logit_lens(model, resid_before(cache, 3))
    assert lens.shape == cache.logits.shape  # [B T V]


def test_milestone1_takes_a_stack_of_residuals(model: GPT, cache: Cache):
    """Several depths at once give the same as one at a time."""
    resids = [resid_before(cache, i) for i in [0, 4]]  # 2 * [[B T D]]
    lens = logit_lens(model, torch.stack(resids))
    assert lens.shape == (2, *cache.logits.shape)  # [N B T V]
    for got, resid in zip(lens, resids, strict=True):
        torch.testing.assert_close(got, logit_lens(model, resid), atol=1e-3, rtol=1e-3)


def test_milestone1_final_residual_gives_the_logits(model: GPT, cache: Cache):
    """At full depth the lens is just the end of the model's forward pass."""
    torch.testing.assert_close(
        logit_lens(model, cache.final), cache.logits, atol=1e-3, rtol=1e-3
    )


def test_milestone1_one_position_by_hand(model: GPT, cache: Cache):
    """An early residual is scaled by its own std, not the final residual's."""
    resid = resid_before(cache, 2)
    x = resid[0, -1]  # [D]
    ln = model.ln_final
    std = (x.var(unbiased=False) + ln.eps).sqrt()
    normed = (x - x.mean()) / std * ln.weight + ln.bias  # [D]
    expected = (normed @ model.W_U).detach()  # [V]
    torch.testing.assert_close(
        logit_lens(model, resid)[0, -1], expected, atol=1e-3, rtol=1e-3
    )


def test_milestone1_doubling_the_residual_changes_nothing(model: GPT, cache: Cache):
    """The residual's length is divided out; only its direction matters."""
    resid = resid_before(cache, 4)
    torch.testing.assert_close(
        logit_lens(model, 2 * resid), logit_lens(model, resid), atol=1e-2, rtol=1e-2
    )


def test_milestone1_no_gradient_graph(model: GPT, cache: Cache):
    """Only reading: no graph kept behind the logits (memory; .numpy() fails)."""
    assert not logit_lens(model, cache.final).requires_grad


# ---- milestone 2: how good is each depth's prediction, over many stories? ----

from interp.ai.my import lens_stats


@pytest.fixture(scope='session')
def batch() -> tuple[Tensor, Tensor]:
    """A few validation stories: x, and y one token ahead."""
    torch.manual_seed(0)
    data = tinystories_splits()
    return get_batch(data.val, batch_size=4, n_ctx=64, starts=data.val_starts)


@pytest.fixture
def stories(model: GPT, batch: tuple[Tensor, Tensor]) -> Cache:
    return run_with_cache(model, batch[0])


def test_milestone2_three_floats(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    stats = lens_stats(model, resid_before(stories, 3), stories.logits, batch[1])
    assert len(stats) == 3
    assert all(type(s) is float for s in stats)


def test_milestone2_final_residual_is_the_model(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """At full depth the lens is the model: its own loss, full agreement, no KL."""
    y = batch[1]
    loss, agree, kl = lens_stats(model, stories.final, stories.logits, y)
    model_loss = F.cross_entropy(stories.logits.flatten(0, 1), y.flatten()).item()
    assert loss == pytest.approx(model_loss, abs=1e-3)
    assert agree == pytest.approx(1, abs=0.01)  # a near tie may flip
    assert kl == pytest.approx(0, abs=1e-3)


def test_milestone2_early_depth(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """Each number at one early depth, against a reference."""
    y = batch[1]
    resid = resid_before(stories, 4)
    lens = logit_lens(model, resid)  # [B T V]
    loss, agree, kl = lens_stats(model, resid, stories.logits, y)

    hits = [
        int(a.argmax()) == int(b.argmax())
        for a, b in zip(lens.flatten(0, 1), stories.logits.flatten(0, 1), strict=True)
    ]
    ref_kl = kl_divergence(Categorical(logits=stories.logits), Categorical(logits=lens))
    ref_loss = F.cross_entropy(lens.flatten(0, 1), y.flatten()).item()
    assert loss == pytest.approx(ref_loss, rel=1e-3)
    assert agree == pytest.approx(sum(hits) / len(hits), abs=0.01)
    assert kl == pytest.approx(ref_kl.mean().item(), rel=1e-3)


def test_milestone2_kl_is_the_right_way_round(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """KL isn't symmetric: final || lens, not lens || final."""
    resid = resid_before(stories, 1)
    final = Categorical(logits=stories.logits)
    lens = Categorical(logits=logit_lens(model, resid))
    right = kl_divergence(final, lens).mean().item()
    wrong = kl_divergence(lens, final).mean().item()
    assert abs(right - wrong) > 0.1  # the two can be told apart here
    kl = lens_stats(model, resid, stories.logits, batch[1])[2]
    assert kl == pytest.approx(right, rel=1e-3)


def test_milestone2_y_only_changes_the_loss(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """Agreement and KL compare with the model's answer, not the text."""
    resid = resid_before(stories, 4)
    y = batch[1]
    loss, agree, kl = lens_stats(model, resid, stories.logits, y)
    loss2, agree2, kl2 = lens_stats(model, resid, stories.logits, y.roll(1, dims=1))
    assert (agree, kl) == (agree2, kl2)
    assert loss != loss2


# ---- milestone 3: which writes do the work, attention or MLP? ----

from interp.ai.my import loss_drops


def test_milestone3_one_drop_per_write(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    drops = loss_drops(model, stories, batch[1])
    assert drops.shape == (2 * model.n_layers,)  # embed and pos get none
    assert drops.device.type == 'cpu'


def test_milestone3_drops_add_up(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """All the drops together take the loss from embed+pos's to the model's."""
    y = batch[1]
    start = lens_stats(model, resid_before(stories, 0), stories.logits, y)[0]
    end = F.cross_entropy(stories.logits.flatten(0, 1), y.flatten()).item()
    total = loss_drops(model, stories, y).sum().item()
    assert total == pytest.approx(start - end, abs=1e-2)


def test_milestone3_each_block_adds_up(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """A block's attn and mlp drops together are the block's drop from milestone 2."""
    y = batch[1]
    losses = [
        lens_stats(model, resid_before(stories, i), stories.logits, y)[0]
        for i in range(model.n_layers + 1)
    ]
    per_block = loss_drops(model, stories, y).view(-1, 2).sum(-1).tolist()
    expected = [a - b for a, b in zip(losses[:-1], losses[1:], strict=True)]
    assert per_block == pytest.approx(expected, abs=1e-2)


def test_milestone3_first_two_by_hand(
    model: GPT, stories: Cache, batch: tuple[Tensor, Tensor]
):
    """Block 0: attn0 first, then mlp0. Positive means the loss went down."""
    y = batch[1]

    def loss(resid: Tensor) -> float:
        return lens_stats(model, resid, stories.logits, y)[0]

    before = resid_before(stories, 0)
    mid = before + stories.attn[0]
    after = mid + stories.mlp[0]
    drops = loss_drops(model, stories, y).tolist()
    assert drops[0] == pytest.approx(loss(before) - loss(mid), abs=1e-2)
    assert drops[1] == pytest.approx(loss(mid) - loss(after), abs=1e-2)
