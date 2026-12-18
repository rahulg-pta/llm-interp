import matplotlib.pyplot as plt
import torch
from einops import einsum
from torch import Tensor

from gpt import GPT
from logger import latest_run
from tokenizer import ENDOFTEXT, Tokenizer, tinystories_tokenizer
from train import load_checkpoint


def load() -> tuple[GPT, Tokenizer]:
    model = load_checkpoint(latest_run('tinystories'))
    tok = tinystories_tokenizer()
    return model, tok


def encode(tok: Tokenizer, text: str) -> Tensor:
    # out: long[1 T]
    ids = [tok.specials[ENDOFTEXT], *tok.encode(text)]
    return torch.tensor([ids], device='cuda')


def run_with_cache(model: GPT, idx: Tensor) -> dict[str, Tensor]:
    # idx: long[B T]

    acts: dict[str, Tensor] = {}

    def save(name: str):
        def hook(module, args, out):
            acts[name] = out

        return hook

    handles = [
        model.embed.register_forward_hook(save('embed')),
        model.pos_embed.register_forward_hook(save('pos')),
        model.blocks[-1].hook_resid_post.register_forward_hook(save('final')),
    ]
    for i, block in enumerate(model.blocks):
        handles.append(block.attn.register_forward_hook(save(f'attn{i}')))
        handles.append(block.mlp.register_forward_hook(save(f'mlp{i}')))
    model(idx)
    for h in handles:
        h.remove()

    return acts


def get_patterns(model: GPT, idx: Tensor) -> Tensor:
    """Every head's attention pattern, rebuilt from each ln1 output (lecture 4)."""
    # idx: long[B T]
    # out: [B L H T T]
    xs: dict[int, Tensor] = {}

    def save_x(layer: int):
        def hook(module, args, out):
            xs[layer] = out

        return hook

    handles = [
        block.ln1.register_forward_hook(save_x(i))
        for i, block in enumerate(model.blocks)
    ]
    model(idx)
    for handle in handles:
        handle.remove()

    T = idx.shape[1]
    future = torch.ones(T, T, dtype=torch.bool, device=idx.device).triu(1)  # bool[T T]
    patterns = []
    for i, block in enumerate(model.blocks):
        q = einsum(xs[i], block.attn.W_Q, 'B T D, H D Dh -> B H T Dh')  # [B H T Dh]
        k = einsum(xs[i], block.attn.W_K, 'B T D, H D Dh -> B H T Dh')  # [B H T Dh]
        scores = q @ k.mT / q.shape[-1] ** 0.5  # [B H T T]
        patterns.append(scores.masked_fill(future, float('-inf')).softmax(-1))
    return torch.stack(patterns, 1)


def plot_grids(grids: dict[str, Tensor]) -> None:
    """One layer x head heatmap per entry, each cell labelled with its value."""
    fig, axs = plt.subplots(1, len(grids), figsize=(5 * len(grids), 4.5), squeeze=False)
    for ax, (name, grid) in zip(axs[0], grids.items(), strict=True):
        grid = grid.cpu()
        L, H = grid.shape
        ax.imshow(grid, cmap='magma', vmin=0, vmax=1)
        for layer in range(L):
            for h in range(H):
                value = grid[layer, h].item()
                color = 'k' if value > 0.6 else 'w'
                ax.text(
                    h,
                    layer,
                    f'{value:.2f}',
                    ha='center',
                    va='center',
                    color=color,
                    fontsize=7,
                )
        ax.set_title(name)
        ax.set_xlabel('head')
        ax.set_ylabel('layer')
    fig.tight_layout()
