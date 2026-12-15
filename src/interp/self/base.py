from types import SimpleNamespace as namespace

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


def encode(tok: Tokenizer, text: str):
    return torch.tensor([[tok.specials[ENDOFTEXT], *tok.encode(text)]], device='cuda')


torch.set_grad_enabled(False)


def add_hooks(model: GPT, idx: Tensor):
    res = {}

    def get_hook(name: str):
        def hook(module, args, out):
            res[name] = out

        return hook

    def get_pre_hook(name: str):
        def hook(module, args):
            res[name] = args[0]

        return hook

    L = model.n_layers
    handles = [
        model.embed.register_forward_hook(get_hook('embed')),
        model.pos_embed.register_forward_hook(get_hook('pos')),
        model.ln_final.register_forward_pre_hook(get_pre_hook('final')),
    ]

    handles += [
        model.blocks[i].attn.register_forward_hook(get_hook(f'attn{i}'))
        for i in range(L)
    ]
    handles += [
        model.blocks[i].mlp.register_forward_hook(get_hook(f'mlp{i}')) for i in range(L)
    ]
    model(idx)
    for h in handles:
        h.remove()
    return res


def decompose(res):
    names = ['embed', 'pos']
    components = [res['embed'], res['pos'].expand_as(res['embed'])]
    for i in range(L):
        attn_key = f'attn{i}'
        mlp_key = f'mlp{i}'
        names.append(attn_key)
        components.append(res[attn_key])
        names.append(mlp_key)
        components.append(res[mlp_key])

    return namespace(names=names, components=torch.stack(components))


if __name__ == '__main__':
    model, tok = load()
    L = model.n_layers
    print(model.n_layers)
    print(tok.vocab_size)
    text = 'Once upon a time'
    r = encode(tok, text)
    print(r.shape)
    print(model(encode(tok, text)).shape)
    idx = encode(tok, text)
    res = add_hooks(model, idx)
    print(len(res.keys()))
    print(res.keys())
    print(res['final'].shape)

    total = res['embed'] + res['pos']
    for i in range(L):
        total += res[f'attn{i}'] + res[f'mlp{i}']
    print(total.shape)
    print(torch.allclose(res['final'], total, atol=1e-5))
    print(decompose(res).names)
    print(decompose(res).components.shape)
