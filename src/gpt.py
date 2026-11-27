"""A GPT: token + position embeddings, then n_layer pre-norm blocks (attention + MLP).

Shape letters (B, T, E, V, nh, hs, L): [tool.basedpyright.dims] in pyproject.toml.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


class ResidualProj(nn.Linear):
    """A Linear that writes into the residual stream: init std scaled by 1/sqrt(2L)."""


class FlashAttention(nn.Module):
    """Causal self-attention, all heads at once in one fused kernel."""

    def __init__(self, *, n_embed: int, n_head: int):
        super().__init__()
        assert n_embed % n_head == 0, 'n_embed must divide by n_head'
        self.n_head = n_head
        self.qkv = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = ResidualProj(n_embed, n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        q, k, v = rearrange(
            self.qkv(x), 'b t (three nh hs) -> three b nh t hs', three=3, nh=self.n_head
        )  # [?]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [?]
        out = rearrange(out, 'b nh t hs -> b t (nh hs)')  # [?]
        return self.proj(out)  # [?]


class FeedForward(nn.Module):
    def __init__(self, *, n_embed: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            ResidualProj(4 * n_embed, n_embed),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        return self.net(x)  # [?]


class Block(nn.Module):
    def __init__(self, *, n_embed: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
        self.attn = FlashAttention(n_embed=n_embed, n_head=n_head)
        self.ffwd = FeedForward(n_embed=n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x  # [?]


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_embed: int
    n_head: int
    n_layer: int


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_layer = cfg.n_layer
        self.block_size = cfg.block_size
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embed)
        self.blocks = nn.ModuleList(
            [Block(n_embed=cfg.n_embed, n_head=cfg.n_head) for _ in range(cfg.n_layer)]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embed)
        self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding_table.weight  # tied

    def _init_weights(self, module: nn.Module) -> None:
        with torch.no_grad():
            if isinstance(module, nn.Linear):
                std = 0.02
                if isinstance(module, ResidualProj):
                    std *= (2 * self.n_layer) ** -0.5
                module.weight.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        # idx: long[B, T]
        # out: [?]
        B, T = idx.shape
        x = self.token_embedding_table(idx)  # [?]
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # [?]
        x = x + pos
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))  # [?]


if __name__ == '__main__':
    import math
    from dataclasses import replace

    from data import CharTokenizer, get_batch, load_text, splits
    from nbtools import show

    torch.manual_seed(0)  # the same weights and batch every run
    text = load_text()
    tok = CharTokenizer(text)
    data = splits(tok, text)

    cfg = GPTConfig(
        vocab_size=tok.vocab_size, block_size=8, n_embed=64, n_head=4, n_layer=3
    )
    model = GPT(cfg).to('cuda')
    for c in (cfg, replace(cfg, n_layer=6)):
        n_params = sum(p.numel() for p in GPT(c).parameters())
        show(f'`n_layer={c.n_layer}`: {n_params:,} params')

    x, y = get_batch(data.train, batch_size=32, block_size=cfg.block_size)
    logits = model(x)
    show(x.shape, logits.shape)
    # untrained, so close to uniform over the vocab: loss ≈ ln(V)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    show(loss.item(), math.log(tok.vocab_size))
