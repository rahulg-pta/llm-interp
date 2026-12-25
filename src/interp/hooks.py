"""Read the TinyStories model's activations with torch forward hooks.

C = writes into the residual stream (embed, pos, attn0, mlp0, ...: 2 + 2L). The other
letters: [tool.basedpyright.dims] in pyproject.toml.

    uv run python src/interp/hooks.py
"""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace as namespace
from typing import Protocol

import torch
from einops import einsum
from torch import Tensor, nn

from gpt import GPT
from logger import latest_run
from tokenizer import ENDOFTEXT, Tokenizer, tinystories_tokenizer
from train import load_checkpoint


def load_tinystories(device: str = 'cuda') -> tuple[GPT, Tokenizer]:
    """The newest TinyStories run's best model, in eval mode, with its tokenizer."""
    return load_checkpoint(latest_run('tinystories'), device), tinystories_tokenizer()


def encode(tok: Tokenizer, text: str, device: str = 'cuda') -> Tensor:
    """text as one row, after an eot: every training window starts at one, so a story
    without it is off the training distribution."""
    # out: long[1 T]
    return torch.tensor([[tok.specials[ENDOFTEXT], *tok.encode(text)]], device=device)


def tokens(tok: Tokenizer, idx: Tensor) -> list[str]:
    """Each token of row idx [T] as its own string, to label positions."""
    return [tok.decode([i]) for i in idx.tolist()]


class Cache(Protocol):  # what run_with_cache returns
    logits: Tensor  # [B T V]
    embed: Tensor  # [B T D]
    pos: Tensor | None  # [T D], None for a RoPE model (no learned positions)
    attn: list[Tensor]  # L * [[B T D]]
    mlp: list[Tensor]  # L * [[B T D]]
    q: list[Tensor]  # L * [[B H T Dh]], as attention sees them (after qk_norm, RoPE)
    k: list[Tensor]  # L * [[B H T Dh]]
    z: list[Tensor]  # L * [[B T H Dh]], each head's output before attn.out mixes them
    final: Tensor  # [B T D]
    unet: bool  # U-net skips: the residual stream is then not a sum of the writes


@torch.no_grad()
def run_with_cache(model: GPT, idx: Tensor) -> Cache:
    """One forward pass, keeping every write into the residual stream."""
    # idx: long[B T]
    acts = {}

    def save(name: str):
        def hook(module, args, out):
            acts[name] = out

        return hook

    def save_in(module, args):
        acts['final'] = args[0]

    handles = [
        model.hook_embed.register_forward_hook(save('embed')),
        model.hook_pos_embed.register_forward_hook(save('pos')),
        model.ln_final.register_forward_pre_hook(save_in),
    ]
    for i, block in enumerate(model.blocks):
        handles.append(block.attn.register_forward_hook(save(f'attn{i}')))
        handles.append(block.mlp.register_forward_hook(save(f'mlp{i}')))
        handles.append(block.attn.hook_q.register_forward_hook(save(f'q{i}')))
        handles.append(block.attn.hook_k.register_forward_hook(save(f'k{i}')))
        handles.append(block.attn.hook_z.register_forward_hook(save(f'z{i}')))
    try:
        logits = model(idx)  # [B T V]
    finally:
        for h in handles:
            h.remove()

    L = model.n_layers
    return namespace(
        logits=logits,  # [B T V]
        embed=acts['embed'],  # [B T D]
        pos=acts.get('pos'),  # [T D] or None
        attn=[acts[f'attn{i}'] for i in range(L)],  # L * [[B T D]]
        mlp=[acts[f'mlp{i}'] for i in range(L)],  # L * [[B T D]]
        q=[acts[f'q{i}'] for i in range(L)],  # L * [[B H T Dh]]
        k=[acts[f'k{i}'] for i in range(L)],  # L * [[B H T Dh]]
        z=[acts[f'z{i}'] for i in range(L)],  # L * [[B T H Dh]]
        final=acts['final'],  # [B T D], the residual stream entering ln_final
        unet=model.cfg.unet,
    )


def _start(cache: Cache) -> tuple[list[str], list[Tensor]]:
    """The writes before block 0: embed, and pos if the model has learned positions.
    Refuses a U-net model, whose blocks also get earlier blocks' outputs again, so the
    residual stream is not the sum of the writes and the sums below would be wrong."""
    assert not cache.unet, 'U-net skips: the residual stream is not a sum of the writes'
    if cache.pos is None:
        return ['embed'], [cache.embed]
    return ['embed', 'pos'], [cache.embed, cache.pos.expand_as(cache.embed)]


def decompose(cache: Cache) -> namespace:
    """Every write into the residual stream, in order: embed, pos, attn0, mlp0, ...
    (no pos for a RoPE model)."""
    names, parts = _start(cache)
    for i, (a, m) in enumerate(zip(cache.attn, cache.mlp, strict=True)):
        names += [f'attn{i}', f'mlp{i}']
        parts += [a, m]
    return namespace(
        names=names,
        stack=torch.stack(parts),  # [C B T D]
    )


def head_writes(model: GPT, cache: Cache, layer: int) -> Tensor:
    """What each head of one layer adds to the residual stream: z[h] @ W_O[h]. They sum
    to that layer's attn output minus attn.out.bias."""
    # out: [B T H D]
    attn = model.blocks[layer].attn
    return einsum(cache.z[layer], attn.W_O, 'B T H Dh, H Dh D -> B T H D')  # [B T H D]


def decompose_heads(model: GPT, cache: Cache) -> namespace:
    """decompose with every attn split into its heads (L0H0, ...) and its bias (b0):
    embed, pos (not for RoPE), then per layer L{i}H0..L{i}H{H-1}, b{i}, mlp{i}."""
    names, parts = _start(cache)
    for i, m in enumerate(cache.mlp):
        heads = head_writes(model, cache, i)  # [B T H D]
        names += [f'L{i}H{h}' for h in range(heads.shape[2])] + [f'b{i}', f'mlp{i}']
        parts += [*heads.unbind(2), model.blocks[i].attn.out.bias.expand_as(m), m]
    return namespace(
        names=names,
        stack=torch.stack(parts),  # [C B T D]
    )


def accumulated_resid(cache: Cache) -> Tensor:
    """The residual stream before block 0 (embed + pos) and after each block: L + 1
    partial sums of the writes, the last one final."""
    # out: [L+1 B T D]
    resid = sum(_start(cache)[1])  # [B T D]
    out = [resid]
    for a, m in zip(cache.attn, cache.mlp, strict=True):
        resid = resid + a + m
        out.append(resid)
    return torch.stack(out)  # [L+1 B T D]


def logit_lens(model: GPT, resid: Tensor) -> Tensor:
    """What the model would predict if resid went straight to ln_final and unembed:
    the full ln_final, with resid's own scale (not frozen as in frozen_ln)."""
    # resid: [... D]
    # out: [... V]
    return model.unembed(model.ln_final(resid))


def resid_pre(cache: Cache, layer: int) -> Tensor:
    """The residual stream entering block layer, rebuilt from the writes before it."""
    # out: [B T D]
    resid = sum(_start(cache)[1])  # [B T D]
    for a, m in zip(cache.attn[:layer], cache.mlp[:layer], strict=True):
        resid = resid + a + m
    return resid  # [B T D]


def attention_pattern(model: GPT, cache: Cache, layer: int) -> Tensor:
    """How much each head of one layer attends from each query position (row, summing
    to 1) to each key position: softmax(q k / sqrt(Dh)), causal. The fused kernel never
    builds it, so it is rebuilt from the q and k the cache caught (after qk_norm and
    RoPE, so it holds for every variant); pattern @ v gives back cache.z. model is not
    needed any more: kept so older notebooks still call it the same way."""
    # out: [B H T T]
    q, k = cache.q[layer], cache.k[layer]  # each [B H T Dh]
    scores = einsum(q, k, 'B H Tq Dh, B H Tk Dh -> B H Tq Tk') / q.shape[-1] ** 0.5
    T = scores.shape[-1]
    future = torch.ones(T, T, dtype=torch.bool, device=scores.device).triu(
        1
    )  # bool[T T]
    return scores.masked_fill(future, float('-inf')).softmax(-1)  # [B H T T]


@contextmanager
def ablate_heads(
    model: GPT,
    heads: Sequence[tuple[int, int]],
    means: Sequence[Tensor] | None = None,
) -> Generator[None]:
    """Inside the block, each (layer, head) in heads outputs means[layer][..., head, :]
    instead of its own z: zero with means None. means[layer] is [T H Dh] (a mean per
    position) or [H Dh]; anything run_with_cache catches is after the ablation."""
    handles = []
    for layer in sorted({layer for layer, _ in heads}):
        hs = [h for at, h in heads if at == layer]

        def hook(
            module, args, z: Tensor, layer: int = layer, hs: list[int] = hs
        ) -> Tensor:
            # z: [B T H Dh]
            z = z.clone()
            z[:, :, hs] = 0.0 if means is None else means[layer][..., hs, :]
            return z

        handles.append(model.blocks[layer].attn.hook_z.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_acts(*patches: tuple[nn.Module, Tensor, tuple]) -> Generator[None]:
    """Inside the block, each (module, value, at) makes the module's output equal
    value[at] at index `at` and leaves the rest alone. value is the same module's output
    on another prompt: (model.blocks[3].attn, clean.attn[3], np.s_[:, 9]) is layer 3's
    attention write at position 9, taken from the clean run."""
    handles = []
    for module, value, at in patches:

        def hook(
            module, args, out: Tensor, value: Tensor = value, at: tuple = at
        ) -> Tensor:
            out = out.clone()
            out[at] = value[at]
            return out

        handles.append(module.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def frozen_ln(model: GPT, stack: Tensor, final: Tensor) -> Tensor:
    """ln_final applied to each write on its own, with the scale of the whole residual
    final [B T D]: the results add up to ln_final(final) minus its bias. The scale is
    the one nonlinear step in ln_final, and freezing it makes the rest linear.
    """
    # stack: [C B T D]
    # final: [B T D]
    # out: [C B T D]
    ln = model.ln_final
    std = (final.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()  # [B T 1]
    centered = stack - stack.mean(-1, keepdim=True)  # [C B T D]
    return centered / std * ln.weight  # [C B T D]


if __name__ == '__main__':
    from nbtools import show

    model, tok = load_tinystories()
    idx = encode(tok, 'Once upon a time, there was a little')
    cache = run_with_cache(model, idx)
    components = decompose(cache)
    err = (components.stack.sum(0) - cache.final).abs().max()
    show(
        idx.shape,
        components.names,
        components.stack.shape,
        f'`max |sum - final|`: {err:.1e}',
    )

    # through ln_final with its scale frozen, the writes add up to the logits too
    per_write = frozen_ln(model, components.stack, cache.final) @ model.W_U  # [C B T V]
    bias = model.ln_final.bias @ model.W_U  # [V]
    err = (per_write.sum(0) + bias - cache.logits).abs().max()
    show(per_write.shape, f'`max |sum - logits|`: {err:.1e}')
    show(f'`prediction`: {tok.decode([int(cache.logits[0, -1].argmax())])!r}')
