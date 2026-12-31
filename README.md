# `physopt`

Composite physics- and geometry-motivated PyTorch optimizers (`RCSO` and `SympSpecPro`) with **lossless BF16 momentum storage (-74.9% optimizer state memory vs. FP32 AdamW)**, designed for both consumer-grade 4 GB GPUs and datacenter training.

## Optimizers
- **`RCSO`**: $O(N)$ element-wise relativistic momentum optimizer (zero matrix multiplications), combining a $C^\infty$ velocity cap, zero-sync cosine-adaptive momentum retention, and soft cautious masking.
- **`SympSpecPro`**: Unified drop-in optimizer combining a 4-step FP32-norm Frobenius-bounded quintic polar approximation (12 matmuls, 20% fewer than 5-step Muon), $O(m)$ output-axis row-energy normalization, soft cautious masking ($\alpha=0.35$), cautious decoupled weight decay, optional `max_aspect_scale` for tall LoRA matrices, optional `momentum_dtype=torch.bfloat16` (**-74.9% optimizer state memory**), and a built-in relativistic scalar branch (`spectral=False` supported for embedding/head groups).

## Installation
```bash
pip install -e .
```

## Quickstart
```python
import torch
from physopt import RCSO, SympSpecPro

# Drop-in element-wise replacement for AdamW (zero matrix multiplications)
opt = RCSO(model.parameters(), lr=3e-3, weight_decay=0.01)

# Unified spectral optimizer with 75% lower persistent optimizer memory vs. FP32 AdamW
opt = SympSpecPro(
    model.parameters(),
    lr=0.02,
    scalar_lr=3e-3,
    polar_steps=4,
    momentum_dtype=torch.bfloat16,  # -74.9% persistent optimizer state vs. FP32 AdamW
    max_aspect_scale=2.0,           # optional cap for tall pretrained LoRA matrices
    weight_decay=0.01,
)
```

## Verified Highlights
- **Hard 4 GiB Memory Cap (`benchmarks/memory_4gb.py`, fresh subprocesses)**: `SympSpecPro (BF16)` reduces persistent optimizer state by **74.9%** across 26.5M, 61.0M, and 162.3M Transformers, and lowers total peak allocated VRAM by **44.2%** on 61.0M with gradient checkpointing (`673.5` vs. `1,206.4 MiB`, also `-11.6%` below Muon).
- **3-Seed Synthetic Induction LM (`benchmarks/lm_seeds.py`)**: `SympSpecPro (BF16)` reaches `0.9209 ± 0.0114` (`14.4 MiB` state), outperforming equal-step `AdamW` (`1.4277`), wall-clock-matched `AdamW` (762 steps, `0.9576`), `Muon` (`0.9257`), and `NorMuon-style` (`0.9259`).
- **CIFAR-10 ResNet-9 (`2.44M`)**: `SympSpecPro` achieves **91.61%** (+0.97% over AdamW, +1.40% over Muon 5-step) and reaches $\ge 80\%$ accuracy **1.45× faster**.
- **7.6B `Qwen/Qwen2.5-7B` QLoRA on GSM8K (`benchmarks/qwen_gsm8k.py`)**: Aspect-capped `SympSpecPro (BF16)` achieves **64% greedy `pass@1`** (vs. 62% AdamW, 4% zero-shot) with **-73.3% optimizer state memory** (`82.3` vs. `308.0 MiB`) and **-225 MiB peak VRAM**.

See [PHYSOPT_FULL_RESEARCH_PAPER.md](PHYSOPT_FULL_RESEARCH_PAPER.md) for formal mathematical analysis, multi-seed ablations, honest limitations, and full prior-art attribution.

## Testing
```bash
python tests/test_physopt.py
python benchmarks/polar_check.py
```
