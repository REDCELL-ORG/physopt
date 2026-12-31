"""
Unit tests for physopt. Run with:  pytest -q   (or  python tests/test_physopt.py)
"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from physopt import POLAR_EXPRESS_3, POLAR_EXPRESS_4, RCSO, SympSpecPro, fast_polar_express  # noqa: E402


def _scalar(schedule, xs):
    y = xs.clone()
    inter = 0.0
    for a, b, c in schedule:
        y = a * y + b * y ** 3 + c * y ** 5
        inter = max(inter, y.abs().max().item())
    return y, inter


def test_schedule_bounded_on_unit_interval():
    xs = torch.linspace(0.0, 1.0, 100_001, dtype=torch.float64)
    for sched in (POLAR_EXPRESS_4, POLAR_EXPRESS_3):
        y, inter = _scalar(sched, xs)
        assert torch.isfinite(y).all()
        assert y.abs().max().item() < 1.2
        assert inter < 1.5
        assert y[xs >= 0.05].min().item() > 0.9


def test_polar_zero_and_shapes():
    for shape in [(16, 64), (64, 16), (32, 32)]:
        G = torch.randn(*shape)
        O = fast_polar_express(G)
        assert O.shape == G.shape and torch.isfinite(O).all()
        sv = torch.linalg.svdvals(O.double())
        assert sv.max().item() < 1.2
    Z = fast_polar_express(torch.zeros(8, 8))
    assert torch.count_nonzero(Z) == 0


def test_rcso_velocity_bounded_by_c():
    torch.manual_seed(0)
    p = nn.Parameter(torch.zeros(1000))
    opt = RCSO([p], lr=1.0, c_speed=2.5, weight_decay=0.0, cautious=False)
    p.grad = torch.randn(1000) * 1e6
    opt.step()
    assert p.detach().abs().max().item() < 2.5


def test_matrix_factorization_converges():
    torch.manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(64, 64))
    V, _ = torch.linalg.qr(torch.randn(64, 64))
    target = U @ torch.diag(torch.logspace(0, -3, 64)) @ V.T
    for make in (lambda ps: RCSO(ps, lr=1e-2, weight_decay=0.0),
                 lambda ps: SympSpecPro(ps, lr=0.02, scalar_lr=1e-2, weight_decay=0.0)):
        torch.manual_seed(42)
        A = nn.Parameter(torch.randn(64, 64) * 0.05)
        B = nn.Parameter(torch.randn(64, 64) * 0.05)
        opt = make([A, B])
        init = F.mse_loss(A @ B, target).item()
        for _ in range(100):
            opt.zero_grad()
            loss = F.mse_loss(A @ B, target)
            loss.backward()
            opt.step()
        assert math.isfinite(loss.item()) and loss.item() < 0.05 * init


def test_routing_and_spectral_flag():
    lin = nn.Linear(32, 16)
    opt = SympSpecPro([{"params": [lin.weight]}, {"params": [lin.bias], "spectral": False}], lr=0.01)
    lin(torch.randn(4, 32)).sum().backward()
    opt.step()
    assert "buf" in opt.state[lin.weight]
    assert "p" in opt.state[lin.bias]
    emb = nn.Embedding(100, 32)
    opt2 = SympSpecPro([{"params": emb.parameters(), "spectral": False}], lr=0.01)
    emb(torch.tensor([1, 2, 3])).sum().backward()
    opt2.step()
    assert "p" in opt2.state[emb.weight]


def test_bf16_momentum_state_dtype_and_size():
    lin = nn.Linear(64, 64, bias=False)
    opt32 = SympSpecPro(lin.parameters(), lr=0.01)
    lin(torch.randn(4, 64)).sum().backward()
    opt32.step()
    lin2 = nn.Linear(64, 64, bias=False)
    opt16 = SympSpecPro(lin2.parameters(), lr=0.01, momentum_dtype=torch.bfloat16)
    lin2(torch.randn(4, 64)).sum().backward()
    opt16.step()
    assert opt16.state[lin2.weight]["buf"].dtype == torch.bfloat16
    b32 = opt32.state[lin.weight]["buf"].numel() * 4
    b16 = opt16.state[lin2.weight]["buf"].numel() * 2
    assert b16 * 2 == b32


def test_mixed_conv_linear_norm_cuda():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.GELU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 16), nn.LayerNorm(16), nn.GELU(),
        nn.Linear(16, 4),
    ).to(dev)
    x = torch.randn(16, 3, 16, 16, device=dev)
    y = torch.randint(0, 4, (16,), device=dev)
    opt = SympSpecPro(net.parameters(), lr=0.02, scalar_lr=1e-2)
    init = F.cross_entropy(net(x), y).item()
    for _ in range(80):
        opt.zero_grad()
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
    assert math.isfinite(loss.item()) and loss.item() < 0.5 * init


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("All tests passed.")
