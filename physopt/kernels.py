"""
Polar Express-style orthogonalization and the fusable post-polar update used by physopt.
"""

from __future__ import annotations

import platform
from typing import Sequence, Tuple

import torch

# Per-iteration quintic coefficients (a, b, c) for X <- a X + b (X X^T) X + c (X X^T)^2 X.
# These are the first four steps of a publicly circulating, empirically tuned 5-step schedule
# used with Muon-style optimizers (in the spirit of Polar Express, Amsel et al., 2025). They are
# NOT the minimax-optimal Polar Express coefficients. Their scalar response on [0, 1] is verified
# numerically in tests/test_physopt.py.
POLAR_EXPRESS_4: Tuple[Tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
)

# Three-step variant (steps 1, 3 and 4 of the schedule above).
POLAR_EXPRESS_3: Tuple[Tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
)


def has_triton_support() -> bool:
    """Return True if torch.compile with the Triton backend is likely available."""
    if not torch.cuda.is_available() or platform.system() == "Windows":
        return False
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


def _polar_express_impl(
    G: torch.Tensor,
    schedule: Sequence[Tuple[float, float, float]],
    eps: float = 1e-7,
) -> torch.Tensor:
    orig_dtype = G.dtype
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True

    # The Frobenius norm and the division are computed in FP32 *before* the cast, so the
    # reduction itself cannot overflow FP16. After division every singular value is <= 1.
    # A zero matrix stays zero (no data-dependent Python branch, hence no host-device sync).
    X = X / (X.norm() + eps)

    if G.is_cuda:
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        compute_dtype = torch.float32
    X = X.to(compute_dtype)

    for a, b, c in schedule:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.to(orig_dtype)


def _post_polar_update_impl(
    orth: torch.Tensor,
    g_2d: torch.Tensor,
    row_E: torch.Tensor,
    b2: float,
    equipartition: bool,
    cautious: bool,
    eps: float,
) -> torch.Tensor:
    """Row-energy normalization (along the output axis) followed by soft cautious masking."""
    out = orth
    if equipartition:
        row_energy = out.float().pow(2).mean(dim=1, keepdim=True)
        row_E.mul_(b2).add_(row_energy, alpha=1.0 - b2)
        inv_rms = torch.rsqrt(row_E + eps)
        inv_rms = inv_rms / inv_rms.mean().clamp(min=eps)
        out = out * inv_rms.to(out.dtype)

    if cautious:
        mask = (out * g_2d > 0).to(out.dtype)
        soft_mask = 0.35 + 0.65 * mask
        soft_mask = soft_mask / soft_mask.mean().clamp(min=0.35)
        out = out * soft_mask

    return out


_compiled_post_polar = None


@torch.no_grad()
def fast_polar_express(
    G: torch.Tensor,
    schedule: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_4,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Approximate polar factor U V^T of a 2D matrix with a fixed quintic schedule.

    The input is normalized by its Frobenius norm in FP32, which guarantees that every
    singular value of the normalized matrix lies in [0, 1] before the low-precision iterations.
    """
    if G.ndim != 2:
        raise ValueError(f"fast_polar_express expects a 2D tensor, got shape {tuple(G.shape)}")
    return _polar_express_impl(G, schedule=schedule, eps=eps)


@torch.no_grad()
def fused_post_polar_update(
    orth: torch.Tensor,
    g_2d: torch.Tensor,
    row_E: torch.Tensor,
    b2: float,
    equipartition: bool,
    cautious: bool,
    eps: float,
    use_compile: bool = False,
) -> torch.Tensor:
    """Post-polar step; optionally compiled with torch.compile when Triton is available."""
    global _compiled_post_polar
    if use_compile and has_triton_support():
        if _compiled_post_polar is None:
            _compiled_post_polar = torch.compile(_post_polar_update_impl, dynamic=True)
        return _compiled_post_polar(orth, g_2d, row_E, b2, equipartition, cautious, eps)
    return _post_polar_update_impl(orth, g_2d, row_E, b2, equipartition, cautious, eps)
