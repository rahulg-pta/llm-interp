"""A GPT: token + position embeddings, then n_layers pre-norm blocks (attention + MLP).

Shape letters (B, T, D, V, H, Dh, M, L): [tool.basedpyright.dims] in pyproject.toml.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention


class ResidualProj(nn.Linear):
    """A Linear that writes into the residual stream: init std scaled by 1/sqrt(2L)."""


def make_norm(kind: str, d_model: int) -> nn.Module:
    """'layer': LayerNorm (subtract the mean, divide by the std, gain and bias); 'rms':
    RMSNorm (divide by the root mean square, gain only).
    """
    assert kind in ('layer', 'rms'), kind
    return nn.LayerNorm(d_model) if kind == 'layer' else nn.RMSNorm(d_model)


class FlashAttention(nn.Module):
    """Causal self-attention, all heads at once in one fused kernel.

    Hook points (nn.Identity, for register_forward_hook): hook_q and hook_k, each head's
    query and key [B H T Dh] as the dot product sees them (after qk_norm and RoPE);
    hook_z, each head's output [B T H Dh] before out mixes the heads. W_Q, W_K, W_V, W_O: the weights per head,
    as TransformerLens shapes them.

    qk_norm: RMSNorm each head's q and k (a learned gain per dim) before the dot
    product, so attention logits stay bounded however large W_Q and W_K grow. Then
    q = q_norm(x @ W_Q[h]), not x @ W_Q[h].

    rope_ctx: rotary position embedding up to that many positions (0: none). Each
    head's q and k (after qk_norm) are rotated by an angle that grows with the position,
    pair of dims by pair of dims at different speeds, so q·k depends on how far apart
    the two tokens are, not on where they sit.
    """

    def __init__(
        self, *, d_model: int, n_heads: int, qk_norm: bool = False, rope_ctx: int = 0
    ):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must divide by n_heads'
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = ResidualProj(d_model, d_model)
        self.hook_q = nn.Identity()
        self.hook_k = nn.Identity()
        self.hook_z = nn.Identity()
        d_head = d_model // n_heads
        self.q_norm = nn.RMSNorm(d_head) if qk_norm else None
        self.k_norm = nn.RMSNorm(d_head) if qk_norm else None
        self.rope = rope_ctx > 0
        if self.rope:
            # dim pair i turns at 10000^(-i/(Dh/2)) radians per position
            freqs = 10000.0 ** -(torch.arange(d_head // 2) / (d_head // 2))  # [Dh/2]
            angles = torch.outer(torch.arange(rope_ctx).float(), freqs)  # [T Dh/2]
            self.register_buffer('rope_cos', angles.cos(), persistent=False)
            self.register_buffer('rope_sin', angles.sin(), persistent=False)

    def forward(
        self, x: Tensor, ve: Tensor | None = None, block_mask: BlockMask | None = None
    ) -> Tensor:
        # x: [B T D]
        # ve: [B T D] or None
        # out: [B T D]
        q, k, v = rearrange(
            self.qkv(x),
            'B T (three H Dh) -> three B H T Dh',
            three=3,
            H=self.n_heads,
        )  # each [B H T Dh]
        if ve is not None:  # a value embedding: the token itself, straight into v
            v = v + rearrange(ve, 'B T (H Dh) -> B H T Dh', H=self.n_heads)  # [B H T Dh]
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)  # each [B H T Dh]
        if self.rope:
            q, k = self._rotate(q), self._rotate(k)  # each [B H T Dh]
        q, k = self.hook_q(q), self.hook_k(k)  # each [B H T Dh]
        if block_mask is None:
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [B H T Dh]
        else:  # document masking: causal, and only within the token's own story
            z = flex_attention(q, k, v, block_mask=block_mask)  # [B H T Dh]
        z = self.hook_z(rearrange(z, 'B H T Dh -> B T H Dh'))  # [B T H Dh]
        return self.out(rearrange(z, 'B T H Dh -> B T (H Dh)'))  # [B T D]

    def _rotate(self, x: Tensor) -> Tensor:
        """RoPE: rotate each adjacent dim pair (2i, 2i+1) of each position by its
        angle (interleaved pairs, as in the RoFormer paper; pair i is dims 2i, 2i+1).
        """
        # x: [B H T Dh]
        # out: [B H T Dh]
        T = x.shape[-2]
        cos = self.rope_cos[:T].to(x.dtype)  # [T Dh/2]
        sin = self.rope_sin[:T].to(x.dtype)  # [T Dh/2]
        x1, x2 = x[..., 0::2], x[..., 1::2]  # each [B H T Dh/2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)  # [B H T Dh/2 2]
        return out.flatten(-2)  # [B H T Dh]

    def _qkv_heads(self) -> Tensor:
        # out: [3 H D Dh]
        return rearrange(
            self.qkv.weight,
            '(three H Dh) D -> three H D Dh',
            three=3,
            H=self.n_heads,
        )  # [3 H D Dh]

    @property
    def W_Q(self) -> Tensor:
        """q = x @ W_Q[h] for head h."""
        # out: [H D Dh]
        return self._qkv_heads()[0]  # [H D Dh]

    @property
    def W_K(self) -> Tensor:
        """k = x @ W_K[h] for head h."""
        # out: [H D Dh]
        return self._qkv_heads()[1]  # [H D Dh]

    @property
    def W_V(self) -> Tensor:
        """v = x @ W_V[h] for head h."""
        # out: [H D Dh]
        return self._qkv_heads()[2]  # [H D Dh]

    @property
    def W_O(self) -> Tensor:
        """out(z) = sum over h of z[..., h, :] @ W_O[h], plus out.bias."""
        # out: [H Dh D]
        return rearrange(
            self.out.weight, 'D (H Dh) -> H Dh D', H=self.n_heads
        )  # [H Dh D]


class MLP(nn.Module):
    """fc_in, ReLU (act 'relu2': ReLU squared), fc_out. W_in, W_out: the weights as
    TransformerLens shapes them.
    """

    def __init__(self, *, d_model: int, d_mlp: int, act: str = 'relu'):
        super().__init__()
        assert act in ('relu', 'relu2'), act
        self.act = act
        self.fc_in = nn.Linear(d_model, d_mlp)
        self.fc_out = ResidualProj(d_mlp, d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B T D]
        # out: [B T D]
        h = F.relu(self.fc_in(x))  # [B T M]
        if self.act == 'relu2':
            h = h.square()  # [B T M]
        return self.fc_out(h)  # [B T D]

    @property
    def W_in(self) -> Tensor:
        # out: [D M]
        return self.fc_in.weight.T  # [D M]

    @property
    def W_out(self) -> Tensor:
        # out: [M D]
        return self.fc_out.weight.T  # [M D]


class Block(nn.Module):
    """resid_mid = resid_pre + attn(ln1(resid_pre)), then
    resid_post = resid_mid + mlp(ln2(resid_mid)).

    Hook points: hook_resid_pre, hook_resid_mid, hook_resid_post, each [B, T, D].
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        d_mlp: int,
        qk_norm: bool = False,
        mlp_act: str = 'relu',
        rope_ctx: int = 0,
        norm: str = 'layer',
    ):
        super().__init__()
        self.ln1 = make_norm(norm, d_model)
        self.ln2 = make_norm(norm, d_model)
        self.attn = FlashAttention(
            d_model=d_model, n_heads=n_heads, qk_norm=qk_norm, rope_ctx=rope_ctx
        )
        self.mlp = MLP(d_model=d_model, d_mlp=d_mlp, act=mlp_act)
        self.hook_resid_pre = nn.Identity()
        self.hook_resid_mid = nn.Identity()
        self.hook_resid_post = nn.Identity()

    def forward(
        self, resid_pre: Tensor, ve: Tensor | None = None, block_mask: BlockMask | None = None
    ) -> Tensor:
        # resid_pre: [B T D]
        # ve: [B T D] or None
        # out: [B T D]
        resid_pre = self.hook_resid_pre(resid_pre)
        resid_mid = self.hook_resid_mid(
            resid_pre + self.attn(self.ln1(resid_pre), ve, block_mask)
        )
        resid_post = self.hook_resid_post(resid_mid + self.mlp(self.ln2(resid_mid)))
        return resid_post  # [B T D]


@dataclass
class GPTConfig:
    d_vocab: int
    n_ctx: int
    d_model: int
    n_heads: int
    n_layers: int
    # unembed shares embed's weight. Untied, W_U is its own matrix, which interp reads
    # more cleanly (direct logit attribution, logit lens). True: checkpoints saved
    # before this field load as they were trained
    tie_embed: bool = True
    # RMSNorm on each head's q and k (FlashAttention): trains stably at higher learning
    # rates. False: checkpoints saved before this field load as they were trained
    qk_norm: bool = False
    # the MLP's activation: 'relu', or 'relu2' (ReLU squared: sharper, still sparse)
    mlp_act: str = 'relu'
    # rotary position embedding in each attention layer instead of the learned pos_embed
    # (then None). False: checkpoints saved before this field load as they were trained
    rope: bool = False
    # 'layer' (LayerNorm) or 'rms' (RMSNorm: no mean subtracted, no bias), for ln1, ln2
    # and ln_final
    norm: str = 'layer'
    # logits = softcap * tanh(logits / softcap), so no logit grows past softcap (0: off)
    softcap: float = 0.0
    # U-net skips: block L-1-i's input also gets block i's output, times a learned
    # weight (skip_weights, starting at 1), for i < L/2
    unet: bool = False
    # n extra token embeddings added into v (value embeddings): table i into block i's
    # v and into block L-n+i's (0: none)
    value_embeds: int = 0
    # document masking: the token id that starts each document (TinyStories' eot, 4096);
    # a token then attends only to earlier tokens of its own document, not to the
    # unrelated stories before it in the window (-1: off, plain causal attention)
    doc_sep: int = -1

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_mlp(self) -> int:
        return 4 * self.d_model


class GPT(nn.Module):
    """embed + pos_embed (cfg.rope: no pos_embed, RoPE in attention), the blocks,
    ln_final, unembed (cfg.tie_embed: tied to embed).

    Hook points: hook_embed, hook_pos_embed, each [B, T, D] / [T, D]; the blocks' own.
    W_E, W_pos, W_U: the weights as TransformerLens shapes them.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg  # saved with checkpoints, to build the model again
        self.n_layers = cfg.n_layers
        self.n_ctx = cfg.n_ctx
        self.embed = nn.Embedding(cfg.d_vocab, cfg.d_model)
        self.pos_embed = None if cfg.rope else nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Block(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_mlp=cfg.d_mlp,
                    qk_norm=cfg.qk_norm,
                    mlp_act=cfg.mlp_act,
                    rope_ctx=cfg.n_ctx if cfg.rope else 0,
                    norm=cfg.norm,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_final = make_norm(cfg.norm, cfg.d_model)
        self.skip_weights = nn.Parameter(torch.ones(cfg.n_layers // 2)) if cfg.unet else None
        assert 2 * cfg.value_embeds <= cfg.n_layers, 'value embeds: first n and last n blocks'
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(cfg.d_vocab, cfg.d_model) for _ in range(cfg.value_embeds)]
        )
        self.unembed = nn.Linear(cfg.d_model, cfg.d_vocab, bias=False)
        self.hook_embed = nn.Identity()
        self.hook_pos_embed = nn.Identity()
        self.apply(self._init_weights)
        if cfg.tie_embed:
            self.unembed.weight = self.embed.weight

    def _init_weights(self, module: nn.Module) -> None:
        with torch.no_grad():
            if isinstance(module, nn.Linear):
                std = 0.02
                if isinstance(module, ResidualProj):
                    std *= (2 * self.n_layers) ** -0.5
                module.weight.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        # idx: long[B T]
        # out: [B T V]
        B, T = idx.shape
        resid = self.hook_embed(self.embed(idx))  # [B T D]
        if self.pos_embed is not None:
            pos = self.hook_pos_embed(
                self.pos_embed(torch.arange(T, device=idx.device))
            )  # [T D]
            resid = resid + pos  # [B T D]
        L, n_ve = self.n_layers, len(self.value_embeds)
        ves = [table(idx) for table in self.value_embeds]  # each [B T D]
        skips = []  # each [B T D]
        block_mask = self.doc_block_mask(idx) if self.cfg.doc_sep >= 0 else None
        for i, block in enumerate(self.blocks):
            if self.skip_weights is not None and i >= L - L // 2:
                resid = resid + self.skip_weights[L - 1 - i] * skips.pop()  # [B T D]
            if i < n_ve:
                ve = ves[i]
            elif i >= L - n_ve:
                ve = ves[i - (L - n_ve)]
            else:
                ve = None
            resid = block(resid, ve, block_mask)
            if self.skip_weights is not None and i < L // 2:
                skips.append(resid)
        logits = self.unembed(self.ln_final(resid))  # [B T V]
        if self.cfg.softcap:
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)  # [B T V]
        return logits  # [B T V]

    def doc_block_mask(self, idx: Tensor) -> BlockMask:
        """Which keys each query may attend to: earlier (or the same) positions of the
        same document. A document starts at each cfg.doc_sep token, which belongs to the
        document it starts.
        """
        # idx: long[B T]
        B, T = idx.shape
        doc = (idx == self.cfg.doc_sep).cumsum(-1)  # long[B T]: document number per token

        def same_doc_causal(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
            return (kv <= q) & (doc[b, q] == doc[b, kv])

        return create_block_mask(same_doc_causal, B, None, T, T, device=idx.device)

    @property
    def W_E(self) -> Tensor:
        # out: [V D]
        return self.embed.weight  # [V D]

    @property
    def W_pos(self) -> Tensor:
        # out: [T D]
        assert self.pos_embed is not None, 'a RoPE model has no W_pos'
        return self.pos_embed.weight  # [T D]

    @property
    def W_U(self) -> Tensor:
        # out: [D V]
        return self.unembed.weight.T  # [D V]


if __name__ == '__main__':
    import math
    from dataclasses import replace

    from data import CharTokenizer, get_batch, load_text, splits
    from nbtools import show

    torch.manual_seed(0)  # the same weights and batch every run
    text = load_text()
    tok = CharTokenizer(text)
    data = splits(tok, text)

    cfg = GPTConfig(d_vocab=tok.vocab_size, n_ctx=8, d_model=64, n_heads=4, n_layers=3)
    model = GPT(cfg).to('cuda')
    for c in (cfg, replace(cfg, n_layers=6)):
        n_params = sum(p.numel() for p in GPT(c).parameters())
        show(f'`n_layers={c.n_layers}`: {n_params:,} params')

    x, y = get_batch(data.train, batch_size=32, n_ctx=cfg.n_ctx)
    logits = model(x)
    show(x.shape, logits.shape)
    # untrained, so close to uniform over the vocab: loss ≈ ln(V)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    show(loss.item(), math.log(tok.vocab_size))

    # hook points: keep the residual stream after block 0's attention
    acts = {}  # {str: [B T D]}
    handle = model.blocks[0].hook_resid_mid.register_forward_hook(
        lambda module, args, out: acts.update(resid_mid=out)
    )
    model(x)
    handle.remove()
    attn = model.blocks[0].attn
    show(acts['resid_mid'].shape, attn.W_Q.shape, attn.W_O.shape, model.W_U.shape)
