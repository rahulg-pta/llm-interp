"""FP8 matmuls for nn.Linear layers: a speedrun trick, kept out of gpt.py.

An H100 (and an Ada card like the 4060) multiplies FP8 numbers twice as fast as bf16. FP8
has only 8 bits, so before each matmul a tensor is scaled to fill FP8's range (scale =
FP8 max / the tensor's largest |value|), cast, multiplied, and the result divided by the
scales. The weights stay bf16/fp32 for the optimizers; only the matmul inputs are FP8.

Forward: x and W in e4m3 (more precision). Backward: the incoming gradient in e5m2 (more
range: gradients span many orders of magnitude), times x or W in e4m3.

use_fp8(model, names): swap the chosen Linears' forward for the FP8 one.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


def _to_fp8(x: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """x cast to FP8 so its largest |value| lands on the FP8 max, and 1/scale to undo it."""
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = torch.finfo(dtype).max / amax
    return (x.float() * scale).to(dtype), scale.reciprocal()


def _mm(a: Tensor, a_inv: Tensor, b: Tensor, b_inv: Tensor) -> Tensor:
    """a @ b in FP8 with a bf16 result. _scaled_mm wants a row-major, b column-major."""
    return torch._scaled_mm(a, b, scale_a=a_inv, scale_b=b_inv, out_dtype=torch.bfloat16)


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor) -> Tensor:
        # x: [M K], w: [N K]
        # out: [M N]
        x8, x_inv = _to_fp8(x, E4M3)  # [M K]
        w8, w_inv = _to_fp8(w, E4M3)  # [N K]
        ctx.save_for_backward(x8, x_inv, w8, w_inv)
        return _mm(x8, x_inv, w8.t(), w_inv)  # [M N]

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, Tensor]:
        # g: [M N]
        x8, x_inv, w8, w_inv = ctx.saved_tensors
        g8, g_inv = _to_fp8(g, E5M2)  # [M N]
        # grad x = g @ W: W [N K] must be column-major
        gx = _mm(g8, g_inv, w8.t().contiguous().t(), w_inv)  # [M K]
        # grad W = g^T @ x: g^T [N M] row-major, x [M K] column-major
        gw = _mm(g8.t().contiguous(), g_inv, x8.t().contiguous().t(), x_inv)  # [N K]
        return gx, gw


def fp8_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """F.linear with the matmul in FP8. x: [..., K], weight: [N K]."""
    # x: [... K]
    # out: [... N]
    shape = x.shape
    y = _FP8Linear.apply(x.reshape(-1, shape[-1]), weight.to(torch.bfloat16))  # [M N]
    y = y.reshape(*shape[:-1], weight.shape[0])  # [... N]
    return y if bias is None else y + bias.to(y.dtype)


def use_fp8(model: nn.Module, names: str) -> list[str]:
    """Swap the forward of the Linears picked by names ('mlp': fc_in, fc_out; 'attn': qkv,
    out; 'unembed'; joined with ',') for the FP8 one. Sizes must divide by 16 (FP8
    kernels): a Linear that doesn't is left alone. Returns the swapped names.
    """
    picks = set(names.split(','))
    keys = {'mlp': ('fc_in', 'fc_out'), 'attn': ('qkv', 'attn.out'), 'unembed': ('unembed',)}
    want = tuple(k for p in picks for k in keys[p])
    done = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name.endswith(want):
            if m.in_features % 16 or m.out_features % 16:
                continue
            m.forward = lambda x, m=m: fp8_linear(x, m.weight, m.bias)
            done.append(name)
    return done


if __name__ == '__main__':
    # check: FP8 linear ≈ bf16 linear, forward and both gradients
    torch.manual_seed(0)
    x = torch.randn(4096, 512, device='cuda', requires_grad=True)
    w = (torch.randn(2048, 512, device='cuda') * 0.02).requires_grad_()
    g = torch.randn(4096, 2048, device='cuda')
    outs = []
    for f in (lambda: F.linear(x.bfloat16(), w.bfloat16()), lambda: fp8_linear(x, w, None)):
        x.grad = w.grad = None
        y = f()
        y.backward(g.bfloat16())
        outs.append((y.float(), x.grad.clone(), w.grad.clone()))
    for what, a, b in zip(('y', 'grad x', 'grad w'), *outs):
        print(what, 'rel err', ((a - b).norm() / a.norm()).item())
