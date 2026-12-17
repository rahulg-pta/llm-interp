import torch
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
