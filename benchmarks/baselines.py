"""
Baseline optimizers used for comparison: Muon and a NorMuon-style variant (our re-implementations).

Routing is identical to SympSpecPro (2D tensors with min dim >= 8 and 4D conv kernels go to the
orthogonalized branch; everything else uses AdamW), so differences isolate the update rule.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

NS5_COEFFS = (3.4445, -4.7750, 2.0315)  # Muon's standard quintic Newton-Schulz coefficients


@torch.no_grad()
def newton_schulz5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    if G.is_cuda:
        X = X.to(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    a, b, c = NS5_COEFFS
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon (Jordan et al., 2024) with optional NorMuon-style row normalization (normuon=True)."""

    def __init__(self, params, lr=0.02, adam_lr=3e-3, momentum=0.95, beta2=0.99,
                 weight_decay=0.01, normuon=False, eps=1e-7):
        super().__init__(params, dict(lr=lr, adam_lr=adam_lr, momentum=momentum, beta2=beta2,
                                      weight_decay=weight_decay, normuon=normuon, eps=eps))
        self.polar_matmuls = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, alr = group["lr"], group["adam_lr"]
            beta, b2, wd = group["momentum"], group["beta2"], group["weight_decay"]
            normuon, eps = group["normuon"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                is_matrix = (p.ndim == 4 and p.size(0) >= 8) or (p.ndim == 2 and min(p.shape) >= 8)
                if is_matrix:
                    g2 = g.view(p.size(0), -1) if p.ndim > 2 else g
                    if len(st) == 0:
                        st["buf"] = torch.zeros_like(g2)
                        if normuon:
                            st["row_E"] = torch.zeros(g2.size(0), 1, device=p.device, dtype=torch.float32)
                    st["buf"].mul_(beta).add_(g2)
                    orth = newton_schulz5(g2.add(st["buf"], alpha=beta), eps=eps)
                    self.polar_matmuls += 15
                    if normuon:
                        st["row_E"].mul_(b2).add_(orth.float().pow(2).mean(dim=1, keepdim=True), alpha=1 - b2)
                        inv = torch.rsqrt(st["row_E"] + eps)
                        inv = inv / inv.mean().clamp(min=eps)
                        orth = orth * inv.to(orth.dtype)
                    scale = max(1.0, g2.size(0) / g2.size(1)) ** 0.5
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(orth.view(p.shape), alpha=-lr * scale)
                else:
                    if len(st) == 0:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    st["m"].mul_(0.9).add_(g, alpha=0.1)
                    st["v"].mul_(0.999).addcmul_(g, g, value=0.001)
                    if wd:
                        p.mul_(1 - alr * wd)
                    denom = (st["v"] / (1 - 0.999 ** t)).sqrt().add_(1e-8)
                    p.addcdiv_(st["m"] / (1 - 0.9 ** t), denom, value=-alr)
        return loss
