"""
physopt optimizers: RCSO and SympSpecPro.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch.optim import Optimizer

from physopt.kernels import (
    POLAR_EXPRESS_3,
    POLAR_EXPRESS_4,
    fast_polar_express,
    fused_post_polar_update,
)


class RCSO(Optimizer):
    """
    Relativistic Conformal Symplectic Optimizer (RCSO).

    Element-wise update with O(N) cost and no matrix multiplications:
      * diagonal "mass" m_t = sqrt(bias-corrected EMA of g^2) + eps (as in Adam),
      * momentum retention beta_t = clamp(beta_base + beta_delta * cos(p_{t-1}, -g_t), 0.5, 0.98),
        computed on-device (no host-device synchronization),
      * relativistic velocity v = u / sqrt(1 + (u / c)^2) with u = p_hat / m_t, which is bounded
        by c element-wise,
      * optional soft cautious masking: coordinates where v opposes -g are scaled by 0.35
        relative to aligned ones, then the mask is renormalized to mean 1.

    The relativistic velocity map follows Franca et al. (2020); closely related adaptive
    relativistic methods include RAD (arXiv:2412.02291). Cosine-driven momentum coefficients
    also appear in prior work (e.g. AMoC). Bias correction uses beta_base, which is an
    approximation when beta_t varies.

    state_dtype (e.g. torch.bfloat16) stores both state buffers in reduced precision; the update
    arithmetic itself is performed in FP32.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        beta_base: float = 0.90,
        beta_delta: float = 0.06,
        beta2: float = 0.995,
        c_speed: float = 2.5,
        weight_decay: float = 0.01,
        cautious: bool = True,
        state_dtype: Optional[torch.dtype] = None,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            beta_base=beta_base,
            beta_delta=beta_delta,
            beta2=beta2,
            c_speed=c_speed,
            weight_decay=weight_decay,
            cautious=cautious,
            state_dtype=state_dtype,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b0 = group["beta_base"]
            bd = group["beta_delta"]
            b2 = group["beta2"]
            c = group["c_speed"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            state_dtype = group["state_dtype"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st_dtype = state_dtype if state_dtype is not None else p.dtype
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["p"] = torch.zeros_like(p, dtype=st_dtype)
                    state["E"] = torch.zeros_like(p, dtype=st_dtype)

                state["step"] += 1
                t = state["step"]
                mom = state["p"].float()
                E = state["E"].float()

                if t > 1:
                    align = (torch.sum(mom * (-g)) / (mom.norm() * g.norm() + eps)).clamp(-1.0, 1.0)
                    beta_t = (b0 + bd * align).clamp(0.5, 0.98)
                else:
                    beta_t = b0

                E.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                mass = (E / (1.0 - b2**t)).sqrt().add_(eps)

                # p_t = beta_t * p_{t-1} - (1 - beta_t) * g_t
                mom.mul_(beta_t).add_(g, alpha=-1.0).add_(g * beta_t)
                p_hat = mom / (1.0 - b0**t)

                u = p_hat / mass
                v = u / torch.sqrt(1.0 + (u / c).pow(2))

                if cautious:
                    mask = (v * (-g) > 0).to(v.dtype)
                    soft_mask = 0.35 + 0.65 * mask
                    soft_mask.div_(soft_mask.mean().clamp_(min=0.35))
                    v = v * soft_mask

                state["p"].copy_(mom.to(st_dtype))
                state["E"].copy_(E.to(st_dtype))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(v.to(p.dtype), alpha=lr)

        return loss


class SympSpecPro(Optimizer):
    """
    SympSpecPro: composite spectral optimizer.

    Parameter routing (per tensor, by shape):
      * "matrix branch": 2D tensors with min(shape) >= 8, and 4D convolution kernels with
        out_channels >= 8 (reshaped to out_channels x rest). This includes embedding and
        output-head matrices unless they are placed in a parameter group with spectral=False.
      * "scalar branch": every other tensor (biases, norm gains, small matrices) and every
        tensor in a group with spectral=False.

    Matrix branch, per step:
      1. Nesterov momentum: buf = beta * buf + g, update = g + beta * buf.
      2. Approximate polar factor with a 4-step (or 3-step) quintic schedule (12 or 9 matmuls,
         versus 15 for 5-step Newton-Schulz), normalized by the FP32 Frobenius norm.
      3. Row-energy normalization along the output axis (NorMuon-style, O(m) extra state).
      4. Soft cautious masking (anti-aligned entries scaled by 0.35 before renormalization).
      5. Cautious weight decay (decay only where sign(p) == sign(update), Chen et al. 2025).
      6. Step: p -= lr * 0.82 * min(sqrt(max(1, m/n)), max_aspect_scale) * update.

    Scalar branch: a simplified relativistic momentum step with fixed beta=0.90, beta2=0.995,
    speed c_speed, learning rate scalar_lr and plain decoupled weight decay.

    momentum_dtype (e.g. torch.bfloat16) stores the momentum buffers (and scalar-branch state)
    in reduced precision; arithmetic is done in FP32, so one transient FP32 copy of the
    current layer exists during step().
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        scalar_lr: float = 3e-3,
        momentum: float = 0.95,
        beta2: float = 0.99,
        c_speed: float = 2.5,
        weight_decay: float = 0.01,
        polar_steps: int = 4,
        equipartition: bool = True,
        cautious: bool = True,
        cautious_wd: bool = True,
        max_aspect_scale: Optional[float] = None,
        momentum_dtype: Optional[torch.dtype] = None,
        use_compile: bool = False,
        spectral: bool = True,
        eps: float = 1e-7,
    ) -> None:
        if polar_steps not in (3, 4):
            raise ValueError("polar_steps must be 3 or 4")
        if max_aspect_scale is not None and max_aspect_scale < 1.0:
            raise ValueError("max_aspect_scale must be >= 1.0 or None")
        defaults = dict(
            lr=lr,
            scalar_lr=scalar_lr,
            momentum=momentum,
            beta2=beta2,
            c_speed=c_speed,
            weight_decay=weight_decay,
            polar_steps=polar_steps,
            equipartition=equipartition,
            cautious=cautious,
            cautious_wd=cautious_wd,
            max_aspect_scale=max_aspect_scale,
            momentum_dtype=momentum_dtype,
            use_compile=use_compile,
            spectral=spectral,
            eps=eps,
        )
        super().__init__(params, defaults)
        self.polar_matmuls = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            scalar_lr = group["scalar_lr"]
            beta = group["momentum"]
            b2 = group["beta2"]
            c = group["c_speed"]
            wd = group["weight_decay"]
            schedule = POLAR_EXPRESS_4 if group["polar_steps"] == 4 else POLAR_EXPRESS_3
            equipartition = group["equipartition"]
            cautious = group["cautious"]
            cautious_wd = group["cautious_wd"]
            max_aspect = group["max_aspect_scale"]
            mom_dtype = group["momentum_dtype"]
            use_compile = group["use_compile"]
            spectral = group["spectral"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                is_matrix = spectral and (
                    (p.ndim == 4 and p.size(0) >= 8) or (p.ndim == 2 and min(p.shape) >= 8)
                )
                if is_matrix:
                    orig_shape = p.shape
                    g_2d = g.view(p.size(0), -1) if p.ndim > 2 else g
                    buf_dtype = mom_dtype if mom_dtype is not None else g_2d.dtype

                    if len(state) == 0:
                        state["buf"] = torch.zeros_like(g_2d, dtype=buf_dtype)
                        if equipartition:
                            state["row_E"] = torch.zeros(
                                g_2d.size(0), 1, device=p.device, dtype=torch.float32
                            )

                    g_f = g_2d.float()
                    buf_f = state["buf"].float()
                    buf_f.mul_(beta).add_(g_f)
                    state["buf"].copy_(buf_f.to(buf_dtype))
                    update = g_f.add(buf_f, alpha=beta)  # Nesterov lookahead

                    orth = fast_polar_express(update, schedule=schedule, eps=eps)
                    self.polar_matmuls += 3 * len(schedule)

                    orth = fused_post_polar_update(
                        orth=orth,
                        g_2d=g_f,
                        row_E=state.get("row_E", g_f.new_zeros(1, 1)),
                        b2=b2,
                        equipartition=equipartition,
                        cautious=cautious,
                        eps=eps,
                        use_compile=use_compile,
                    )

                    raw_aspect = max(1.0, g_2d.size(0) / g_2d.size(1)) ** 0.5
                    aspect = raw_aspect if max_aspect is None else min(raw_aspect, max_aspect)
                    scale = 0.82 * aspect
                    orth_view = orth.view(orig_shape).to(p.dtype)

                    if wd != 0.0:
                        if cautious_wd:
                            wd_mask = (p * orth_view > 0).to(p.dtype)
                            p.add_(p * wd_mask, alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(orth_view, alpha=-lr * scale)

                else:
                    st_dtype = mom_dtype if mom_dtype is not None else p.dtype
                    if len(state) == 0:
                        state["step"] = 0
                        state["p"] = torch.zeros_like(p, dtype=st_dtype)
                        state["E"] = torch.zeros_like(p, dtype=st_dtype)
                    state["step"] += 1
                    t = state["step"]
                    g_f = g.float()
                    mom_f = state["p"].float()
                    E_f = state["E"].float()

                    E_f.mul_(0.995).addcmul_(g_f, g_f, value=0.005)
                    mass = (E_f / (1.0 - 0.995**t)).sqrt().add_(1e-8)
                    mom_f.mul_(0.90).add_(g_f, alpha=-0.10)
                    u = (mom_f / (1.0 - 0.90**t)) / mass
                    v = u / torch.sqrt(1.0 + (u / c).pow(2))

                    state["p"].copy_(mom_f.to(st_dtype))
                    state["E"].copy_(E_f.to(st_dtype))

                    if wd != 0.0:
                        p.mul_(1.0 - scalar_lr * wd)
                    p.add_(v.to(p.dtype), alpha=scalar_lr)

        return loss
