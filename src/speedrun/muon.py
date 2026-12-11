"""Muon: momentum, then each weight matrix's update orthogonalized (all its singular values
set to about 1) by a few Newton-Schulz steps. Every direction of the matrix then moves by
the same amount, so no single direction dominates the step, and the matrices take much larger
steps than AdamW allows. For the 2-D weights inside the blocks only: embeddings, the unembed,
norm gains and biases stay on AdamW.

After Keller Jordan's Muon (modded-nanogpt). A group's 'split' cuts a stacked weight into
that many matrices along its rows before orthogonalizing (qkv: q, k and v separately).
"""

import torch
from torch import Tensor


def orthogonalize(G: Tensor, steps: int = 5) -> Tensor:
    """About U Vᵀ of G = U S Vᵀ, for a stack of wide matrices (rows <= cols), in bf16.

    The quintic Newton-Schulz iteration with Keller Jordan's coefficients: it pushes
    every singular value towards 1 (into about [0.7, 1.2], which is close enough) without
    an SVD.
    """
    # G: [N r c]
    # out: [N r c]
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    # spectral norm <= Frobenius norm, so this puts every singular value at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)  # [N r c]
    for _ in range(steps):
        A = X @ X.mT  # [N r r]
        B = b * A + c * A @ A  # [N r r]
        X = a * X + B @ X  # [N r c]
    return X  # [N r c]


def _make_update(ortho, *, momentum: float, nesterov: bool, weight_decay: float, ns_steps: int):
    """Muon's whole update for a flat list of params, as one function, so torch.compile
    can fuse it: momentum, Newton-Schulz per bucket of same-shaped matrices, and the
    weight update. lrs: one learning rate per param, a tensor, so a new value each step
    needs no recompile.
    """

    def update(params: list[Tensor], grads: list[Tensor], bufs: list[Tensor], lrs: Tensor, splits: list[int]):
        # lrs: [P]
        buckets: dict[tuple[int, int], list[Tensor]] = {}
        where: list[list[tuple[tuple[int, int], int, bool, float]]] = []
        for g, buf, split in zip(grads, bufs, splits):
            buf.lerp_(g, 1 - momentum)
            u = g.lerp(buf, momentum) if nesterov else buf
            pieces = []
            for m in u.view(split, -1, u.shape[-1]).unbind(0):
                tall = m.shape[0] > m.shape[1]
                w = m.mT if tall else m  # wide side last
                key = (w.shape[0], w.shape[1])
                bucket = buckets.setdefault(key, [])
                pieces.append((key, len(bucket), tall, max(1.0, m.shape[0] / m.shape[1]) ** 0.5))
                bucket.append(w)
            where.append(pieces)
        # one batched Newton-Schulz per shape
        done = {key: ortho(torch.stack(ws), steps=ns_steps) for key, ws in buckets.items()}
        for i, (p, pieces) in enumerate(zip(params, where)):
            outs = [
                (done[key][j].mT if tall else done[key][j]) * scale
                for key, j, tall, scale in pieces
            ]
            upd = torch.cat(outs, dim=0).view_as(p) if len(outs) > 1 else outs[0]
            if weight_decay:
                p.mul_(1 - lrs[i] * weight_decay)
            p.sub_(lrs[i] * upd.to(p.dtype))

    return update


class Muon(torch.optim.Optimizer):
    """SGD with Nesterov momentum whose update is orthogonalized per matrix.

    lr is in units of the orthogonalized update (RMS about 1/sqrt(max(r, c))), scaled by
    sqrt(max(1, r / c)) for tall matrices as in modded-nanogpt; 0.02-0.05 is typical.
    compile_ns: run orthogonalize through torch.compile (one graph per bucket shape), which
    fuses its small bf16 ops. compile_step: compile the whole update instead (momentum,
    Newton-Schulz and the weight update for every matrix): far fewer kernel launches. The
    groups must then share momentum, nesterov, weight_decay and ns_steps.
    """

    def __init__(
        self,
        params,
        *,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        compile_ns: bool = False,
        compile_step: bool = False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            split=1,
        )
        super().__init__(params, defaults)
        shared = {
            k: {g[k] for g in self.param_groups}
            for k in ('momentum', 'nesterov', 'weight_decay', 'ns_steps')
        }
        assert all(len(v) == 1 for v in shared.values()), (
            'Muon groups must share momentum, nesterov, weight_decay, ns_steps'
        )
        ortho = (
            torch.compile(orthogonalize, dynamic=False)
            if compile_ns and not compile_step
            else orthogonalize
        )
        update = _make_update(ortho, **{k: next(iter(v)) for k, v in shared.items()})
        self._update = torch.compile(update, dynamic=False) if compile_step else update

    @torch.no_grad()
    def step(self) -> None:
        params, grads, bufs, splits, lrs = [], [], [], [], []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'momentum' not in state:
                    state['momentum'] = torch.zeros_like(p)
                params.append(p)
                grads.append(p.grad)
                bufs.append(state['momentum'])
                splits.append(group['split'])
                lrs.append(group['lr'])
        if params:
            lr_t = torch.tensor(lrs, dtype=torch.float32).to(params[0].device, non_blocking=True)
            self._update(params, grads, bufs, lr_t, splits)


if __name__ == '__main__':
    # orthogonalize really flattens the spectrum: singular values of a random matrix's
    # result all land near 1
    torch.manual_seed(0)
    G = torch.randn(2, 512, 2048, device='cuda')
    s = torch.linalg.svdvals(orthogonalize(G).float())
    print(f'singular values after Newton-Schulz: min {s.min():.2f}, max {s.max():.2f}')
    # one step on a tiny regression moves the loss down
    W = torch.randn(64, 32, device='cuda', requires_grad=True)
    X, Y = torch.randn(256, 32, device='cuda'), torch.randn(256, 64, device='cuda')
    opt = Muon([W], lr=0.05)
    for i in range(50):
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (0, 49):
            print(f'step {i}: loss {loss.item():.3f}')
