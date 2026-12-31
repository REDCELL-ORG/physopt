"""
physopt: composite physics- and geometry-motivated optimizers for PyTorch.

  * RCSO        - element-wise relativistic momentum optimizer (no matrix multiplications).
  * SympSpecPro - orthogonalized-momentum optimizer for matrix parameters with row-energy
                  normalization, soft cautious masking, cautious weight decay and optional
                  BF16 momentum storage; non-matrix parameters use a relativistic momentum step.
"""

from physopt.kernels import (
    POLAR_EXPRESS_3,
    POLAR_EXPRESS_4,
    fast_polar_express,
    has_triton_support,
)
from physopt.optimizers import RCSO, SympSpecPro

__version__ = "0.3.0"
__all__ = [
    "RCSO",
    "SympSpecPro",
    "POLAR_EXPRESS_3",
    "POLAR_EXPRESS_4",
    "fast_polar_express",
    "has_triton_support",
    "__version__",
]
