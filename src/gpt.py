"""A GPT: token + position embeddings, then n_layers pre-norm blocks (attention + MLP).

Shape letters (B, T, D, V, H, Dh, M, L): [tool.basedpyright.dims] in pyproject.toml.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


class ResidualProj(nn.Linear):
    """A Linear that writes into the residual stream: init std scaled by 1/sqrt(2L)."""


class FlashAttention(nn.Module):
    """Causal self-attention, all heads at once in one fused kernel.

    Hook points (nn.Identity, for register_forward_hook): hook_z, each head's output
    [B T H Dh] before out mixes the heads. W_Q, W_K, W_V, W_O: the weights per head,
    as TransformerLens shapes them.

    qk_norm: RMSNorm each head's q and k (a learned gain per dim) before the dot
    product, so attention logits stay bounded however large W_Q and W_K grow. Then
    q = q_norm(x @ W_Q[h]), not x @ W_Q[h].
    """

    def __init__(self, *, d_model: int, n_heads: int, qk_norm: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must divide by n_heads'
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = ResidualProj(d_model, d_model)
        self.hook_z = nn.Identity()
        d_head = d_model // n_heads
        self.q_norm = nn.RMSNorm(d_head) if qk_norm else None
        self.k_norm = nn.RMSNorm(d_head) if qk_norm else None

    def forward(self, x: Tensor) -> Tensor:
        # x: [B T D]
        # out: [B T D]
        q, k, v = rearrange(
            self.qkv(x),
            'B T (three H Dh) -> three B H T Dh',
            three=3,
            H=self.n_heads,
        )  # each [B H T Dh]
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)  # each [B H T Dh]
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [B H T Dh]
        z = self.hook_z(rearrange(z, 'B H T Dh -> B T H Dh'))  # [B T H Dh]
        return self.out(rearrange(z, 'B T H Dh -> B T (H Dh)'))  # [B T D]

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
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = FlashAttention(d_model=d_model, n_heads=n_heads, qk_norm=qk_norm)
        self.mlp = MLP(d_model=d_model, d_mlp=d_mlp, act=mlp_act)
        self.hook_resid_pre = nn.Identity()
        self.hook_resid_mid = nn.Identity()
        self.hook_resid_post = nn.Identity()

    def forward(self, resid_pre: Tensor) -> Tensor:
        # resid_pre: [B T D]
        # out: [B T D]
        resid_pre = self.hook_resid_pre(resid_pre)
        resid_mid = self.hook_resid_mid(resid_pre + self.attn(self.ln1(resid_pre)))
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

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_mlp(self) -> int:
        return 4 * self.d_model


class GPT(nn.Module):
    """embed + pos_embed, the blocks, ln_final, unembed (cfg.tie_embed: tied to embed).

    Hook points: hook_embed, hook_pos_embed, each [B, T, D] / [T, D]; the blocks' own.
    W_E, W_pos, W_U: the weights as TransformerLens shapes them.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg  # saved with checkpoints, to build the model again
        self.n_layers = cfg.n_layers
        self.n_ctx = cfg.n_ctx
        self.embed = nn.Embedding(cfg.d_vocab, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Block(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_mlp=cfg.d_mlp,
                    qk_norm=cfg.qk_norm,
                    mlp_act=cfg.mlp_act,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(cfg.d_model)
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
        embed = self.hook_embed(self.embed(idx))  # [B T D]
        pos = self.hook_pos_embed(
            self.pos_embed(torch.arange(T, device=idx.device))
        )  # [T D]
        resid = embed + pos  # [B T D]
        for block in self.blocks:
            resid = block(resid)
        return self.unembed(self.ln_final(resid))  # [B T V]

    @property
    def W_E(self) -> Tensor:
        # out: [V D]
        return self.embed.weight  # [V D]

    @property
    def W_pos(self) -> Tensor:
        # out: [T D]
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
