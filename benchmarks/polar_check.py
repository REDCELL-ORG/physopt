"""
Numerical verification for the scalar response of the quintic schedules and the calibration
constant used by SympSpecPro. Prints the numbers quoted in the paper (Table 1 / Theorem 3).

Usage: python polar_check.py
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "..")
sys.path.insert(0, ".")
from physopt.kernels import POLAR_EXPRESS_3, POLAR_EXPRESS_4  # noqa: E402

MUON5 = ((3.4445, -4.7750, 2.0315),) * 5


def scalar_response(schedule, xs):
    y = xs.clone()
    inter_max = 0.0
    for a, b, c in schedule:
        y = a * y + b * y ** 3 + c * y ** 5
        inter_max = max(inter_max, y.abs().max().item())
    return y, inter_max


def matrix_polar(G, schedule):
    X = G.double()
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    X = X / X.norm()
    for a, b, c in schedule:
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


def main():
    xs = torch.linspace(0.0, 1.0, 200_001, dtype=torch.float64)
    for name, sch in [("Muon NS-5 (15 matmuls)", MUON5), ("4-step schedule (12 matmuls)", POLAR_EXPRESS_4),
                      ("3-step schedule (9 matmuls)", POLAR_EXPRESS_3)]:
        y, imax = scalar_response(sch, xs)
        sel = xs >= 0.05
        print(f"{name:30s} range on [0.05,1]: [{y[sel].min():.4f}, {y[sel].max():.4f}]  "
              f"max|y| on [0,1]: {y.abs().max():.4f}  max intermediate |y| on [0,1]: {imax:.4f}  "
              f"p(0.01)={y[2000]:.4f}")

    torch.manual_seed(0)
    for shape in [(256, 256), (256, 1024), (1024, 256)]:
        G = torch.randn(*shape, dtype=torch.float64)
        for name, sch in [("Muon NS-5", MUON5), ("4-step", POLAR_EXPRESS_4)]:
            sv = torch.linalg.svdvals(matrix_polar(G, sch))
            print(f"Gaussian {shape} {name:10s} singular values: mean={sv.mean():.4f} "
                  f"min={sv.min():.4f} max={sv.max():.4f}")


if __name__ == "__main__":
    main()
