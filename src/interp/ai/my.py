from types import SimpleNamespace as namespace
from typing import Protocol

import torch
from einops import einsum
from torch import Tensor, nn

from gpt import GPT
from logger import latest_run
from nbtools import show
from tokenizer import ENDOFTEXT, Tokenizer, tinystories_tokenizer
from train import load_checkpoint


def load_tinystories(device='cuda') -> tuple[GPT, Tokenizer]:
    """the newest tinystories run's best model, and its tokenizer"""
    return load_checkpoint(latest_run('tinystories'), device), tinystories_tokenizer()


def encode(tok: Tokenizer, text: str, device='cuda') -> Tensor:
    """text as one row [1, T], with the eot id in front"""
    # out: long[1 T]
    return torch.tensor([[tok.specials[ENDOFTEXT], *tok.encode(text)]], device=device)


def tokens(tok: Tokenizer, idx: Tensor) -> list[str]:
    """Each token of row idx [T] as its own string, to label positions."""
    return [tok.decode([i]) for i in idx.tolist()]


@torch.no_grad()
def get_act(model: GPT, module: nn.Module, idx: Tensor) -> Tensor:
    """module's output during one forward pass of model on idx"""
    acts = {}

    def save(module, args, out):
        acts['res'] = out

    h = module.register_forward_hook(save)
    try:
        model(idx)
    finally:
        h.remove()
    return acts['res']


class Cache(Protocol):  # what run_with_cache returns
    logits: Tensor  # [B T V]
    embed: Tensor  # [B T D]
    pos: Tensor  # [T D]
    attn: list[Tensor]  # L * [[B T D]]
    mlp: list[Tensor]  # L * [[B T D]]
    z: list[Tensor]  # L * [[B T H Dh]], each head's output before attn.out mixes them
    final: Tensor  # [B T D]


@torch.no_grad()
def run_with_cache(model: GPT, idx: Tensor) -> Cache:
    """One forward pass, keeping every write into the residual stream."""
    # idx: long[B T]
    acts = {}

    def save(name: str):
        def hook(module, args, out):
            acts[name] = out

        return hook

    handles = [
        model.hook_embed.register_forward_hook(save('embed')),
        model.hook_pos_embed.register_forward_hook(save('pos')),
        model.blocks[-1].hook_resid_post.register_forward_hook(save('final')),
    ]
    for i, block in enumerate(model.blocks):
        handles.append(block.attn.register_forward_hook(save(f'attn{i}')))
        handles.append(block.mlp.register_forward_hook(save(f'mlp{i}')))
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
        pos=acts['pos'],  # [T D]
        attn=[acts[f'attn{i}'] for i in range(L)],  # L * [[B T D]]
        mlp=[acts[f'mlp{i}'] for i in range(L)],  # L * [[B T D]]
        z=[acts[f'z{i}'] for i in range(L)],  # L * [[B T H Dh]]
        final=acts['final'],  # [B T D], the residual stream entering ln_final
    )


def resid_before(cache: Cache, i: int) -> Tensor:
    """the residual stream entering block i, rebuilt from the cache's writes alone;
    i = L (past the last block) gives what enters ln_final"""
    # out: [B T D]
    res = cache.embed + cache.pos
    for j in range(i):
        res += cache.attn[j] + cache.mlp[j]
    return res


def decompose(cache: Cache) -> namespace:
    """Every write into the residual stream, in order: embed, pos, attn0, mlp0, ..."""
    names = ['embed', 'pos']
    parts = [cache.embed, cache.pos.expand_as(cache.embed)]
    for i, (a, m) in enumerate(zip(cache.attn, cache.mlp, strict=True)):
        names += [f'attn{i}', f'mlp{i}']
        parts += [a, m]
    return namespace(
        names=names,
        stack=torch.stack(parts),  # [C B T D]
    )


def mean_write_norms(model: GPT, tok: Tokenizer, prompts: list[str]) -> Tensor:
    """Each write's norm (over D), averaged over positions 1: and then over prompts."""
    # out: [C], on cpu

    norms = []  # [[C]]
    for text in prompts:
        c = run_with_cache(model, encode(tok, text))
        norms.append(decompose(c).stack[:, 0, 1:].norm(dim=-1).mean(-1))
    return torch.stack(norms).mean(0).cpu()  # [C]


def project_on_final(cache: Cache) -> Tensor:
    """Each write's signed length along the final residual's direction, per position."""
    # out: [C B T]
    components = decompose(cache)
    final_dir = cache.final / cache.final.norm(dim=-1, keepdim=True)  # [B T D]
    proj = (components.stack * final_dir).sum(-1)  # [C B T]
    return proj  # [C B T]


@torch.no_grad()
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


def accumulated_resid(cache: Cache) -> Tensor:
    """The residual stream before block 0 (embed + pos) and after each block: L + 1
    partial sums of the writes, the last one final."""
    # out: [L+1 B T D]
    resid = cache.embed + cache.pos  # [B T D]
    out = [resid]
    for a, m in zip(cache.attn, cache.mlp, strict=True):
        resid = resid + a + m
        out.append(resid)
    return torch.stack(out)  # [L+1 B T D]


@torch.no_grad()
def logit_lens(model: GPT, resid: Tensor) -> Tensor:
    """What the model would predict if resid went straight to ln_final and unembed:
    the full ln_final, with resid's own scale (not frozen as in frozen_ln)."""
    # resid: [... D]
    # out: [... V]
    return model.unembed(model.ln_final(resid))  # [... V]


from typing import NamedTuple


class LensStats(NamedTuple):
    loss: float
    agree: float
    kl: float


def lens_stats(model: GPT, resid: Tensor, logits: Tensor, y: Tensor) -> LensStats:
    """One depth's loss, agreement with the final top-1, and KL(final || lens),
    each averaged over all positions."""
    # resid: [B T D], the residual stream at one depth
    # logits: [B T V], the full model's
    # y: long[B T], the real next tokens
    lp = logit_lens(model, resid).log_softmax(-1)  # [B T V]
    final_lp = logits.log_softmax(-1)  # [B T V]
    loss = -lp.gather(-1, y[..., None]).mean()
    agree = (lp.argmax(-1) == final_lp.argmax(-1)).float().mean()
    kl = (final_lp.exp() * (final_lp - lp)).sum(-1).mean()
    return LensStats(loss.item(), agree.item(), kl.item())


def loss_drops(model: GPT, cache: Cache, y: Tensor) -> Tensor:
    """How much each attn and mlp write lowers the lens's loss, in order:
    attn0, mlp0, attn1, ..."""
    # y: long[B T], the real next tokens
    # out: [2*L], on cpu

    components = decompose(cache)
    partial = components.stack.cumsum(0)  # [C B T D]
    loss = torch.tensor(
        [lens_stats(model, r, cache.logits, y).loss for r in partial[1:]]
    )  # pos, attn0, mlp0, ...
    drop = -loss.diff()  # [2*L], how much each write lowers the loss
    return drop  # [2*L]


@torch.no_grad()
def head_writes(model: GPT, cache: Cache, layer: int) -> Tensor:
    """What each head of one layer adds to the residual stream: z[h] @ W_O[h]. They sum
    to that layer's attn output minus attn.out.bias."""
    # out: [B T H D]
    attn = model.blocks[layer].attn
    return einsum(cache.z[layer], attn.W_O, 'B T H Dh, H Dh D -> B T H D')  # [B T H D]


@torch.no_grad()
def decompose_heads(model: GPT, cache: Cache) -> namespace:
    """decompose with every attn split into its heads (L0H0, ...) and its bias (b0):
    embed, pos, then per layer L{i}H0..L{i}H{H-1}, b{i}, mlp{i}."""
    names = ['embed', 'pos']
    parts = [cache.embed, cache.pos.expand_as(cache.embed)]
    for l, mlp in enumerate(cache.mlp):
        heads = head_writes(model, cache, l)  # [B T H D]
        names += [f'L{l}H{h}' for h in range(heads.shape[2])] + [f'b{l}', f'mlp{l}']
        parts += [*heads.unbind(2), model.blocks[l].attn.out.bias.expand_as(mlp), mlp]
    return namespace(
        names=names,
        stack=torch.stack(parts),  # [C B T D]
    )


@torch.no_grad()
def dla(model: GPT, cache: Cache, right: Tensor, wrong: Tensor) -> Tensor:
    """Each write's share of logit(right) - logit(wrong) at the last position."""
    # right, wrong: long[B], one token id per prompt
    # out: [C B]
    comps = decompose_heads(model, cache)
    stack = frozen_ln(model, comps.stack[:, :, -1:], cache.final[:, -1:])[
        :, :, 0
    ]  # [C B D]
    direction = (model.W_U[:, right] - model.W_U[:, wrong]).T  # [B D]
    return (stack * direction).sum(-1)  # [C B]


def name_id(tok: Tokenizer, name: str) -> int:
    ids = tok.encode(' ' + name)
    assert len(ids) == 1, f'{name!r} is {len(ids)} tokens'
    return ids[0]


def name_dla(
    model: GPT, tok: Tokenizer, templates: list[str], pairs: list[tuple[str, str]]
) -> namespace:
    """dla on every template filled with every (A, B) pair: all pairs of the first
    template, then all pairs of the second, ..."""
    # K templates, B pairs, N=K*B
    # shares: [C N], on cpu
    # diffs: [N], on cpu, the model's logit(A) - logit(B)
    per_template = []  # [[C B]]
    diffs = []  # [[B]]
    for template in templates:
        idx = torch.cat(
            [encode(tok, template.format(A=a, B=b)) for a, b in pairs]
        )  # long[B T]
        right = torch.tensor(
            [name_id(tok, a) for a, _ in pairs], device=idx.device
        )  # long[B]
        wrong = torch.tensor(
            [name_id(tok, b) for _, b in pairs], device=idx.device
        )  # long[B]
        cache = run_with_cache(model, idx)
        last = cache.logits[:, -1]  # [B V]
        diffs.append(
            (last.gather(-1, right[:, None]) - last.gather(-1, wrong[:, None]))[
                :, 0
            ]  # [B]
        )
        per_template.append(
            dla(model, cache, right, wrong)  # [C B]
        )
    return namespace(
        shares=torch.cat(per_template, 1).cpu(),  # [C N]
        diffs=torch.cat(diffs).cpu(),  # [N]
    )


if __name__ == '__main__':
    model, tok = load_tinystories()
    idx = encode(tok, 'Once upon a time, there was a little')
    show(
        idx,
        idx.shape,
        f'`decoded`:{[tok.decode([i]) for i in idx[0].tolist()]}',
    )
