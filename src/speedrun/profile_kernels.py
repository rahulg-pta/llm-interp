"""GPU time of one TinyStories 8x512 training step (eager B32), grouped by kernel type:
matmul, attention, LayerNorm, elementwise. Results: src/notes.md, 2026-12-11.

    uv run python src/speedrun/profile_kernels.py
"""

import torch
from torch.profiler import profile, ProfilerActivity
from data import get_batch, tinystories_splits
from gpt import GPT, GPTConfig
from train import batch_loss
torch.set_float32_matmul_precision('high')
data = tinystories_splits()
m = GPT(GPTConfig(d_vocab=4097, n_ctx=512, d_model=512, n_heads=8, n_layers=8, tie_embed=False)).cuda()
params = list(m.parameters())
opt = torch.optim.AdamW(params, lr=1e-3, fused=True)
def step():
    x, y = get_batch(data.train, batch_size=32, n_ctx=512, starts=data.train_starts)
    loss = batch_loss(m, x, y); opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
for _ in range(5): step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(10): step()
    torch.cuda.synchronize()
ev = [e for e in p.key_averages() if e.device_time_total > 0]
tot = sum(e.self_device_time_total for e in ev)
groups = {}
for e in ev:
    n = e.key.lower()
    g = ('matmul' if any(k in n for k in ('gemm','sm80','sm89','cutlass','xmma','ampere','ada')) and 'flash' not in n and 'fmha' not in n
         else 'attention (flash)' if 'flash' in n or 'fmha' in n or 'attention' in n
         else 'cross-entropy / softmax' if 'softmax' in n or 'nll' in n or 'cross' in n
         else 'optimizer' if 'adam' in n or 'foreach' in n or 'multi_tensor' in n
         else 'layernorm' if 'layer_norm' in n or 'layernorm' in n
         else 'elementwise/copy/other')
    groups[g] = groups.get(g, 0) + e.self_device_time_total
for g, t in sorted(groups.items(), key=lambda kv: -kv[1]):
    print(f'{g:28s} {t/tot:5.1%}  {t/10/1e3:6.1f} ms/step')
print('--- top kernels')
for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:12]:
    print(f'{e.self_device_time_total/tot:5.1%}  {e.key[:90]}')
