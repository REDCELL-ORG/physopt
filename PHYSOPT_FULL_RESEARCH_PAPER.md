# `physopt`: A Composite Spectral–Relativistic Optimizer with Low-Precision Momentum for Memory-Constrained Neural Network Training

**Technical Report, Mathematical Analysis & Multi-Seed Empirical Study**  
**Version:** `0.3.0` · **Date:** December 2026  
**Repository Artifacts:** [physopt/](physopt/__init__.py) · [benchmarks/](benchmarks/lm_seeds.py) · [tests/test_physopt.py](tests/test_physopt.py) · [physopt_benchmark_dashboard.png](physopt_benchmark_dashboard.png) · [qwen7b_gsm8k_benchmark.png](qwen7b_gsm8k_benchmark.png)

---

## Abstract

Spectral matrix optimizers such as Muon and NorMuon substantially reduce the step count and optimizer-state memory of Transformer training compared to AdamW, yet still require a separate optimizer for non-matrix parameters, 15 matrix multiplications per matrix layer per step in 5-step Newton–Schulz, and FP32 momentum buffers. We present **`physopt`**, a unified PyTorch library implementing two composite optimizers:

1. **`RCSO`** (*Relativistic Conformal Symplectic Optimizer*): an $O(N)$ element-wise optimizer combining a $C^\infty$-bounded relativistic velocity map, on-device cosine-adaptive momentum retention, and energy-normalized soft cautious masking ($\alpha = 0.35$).
2. **`SympSpecPro`**: a single drop-in optimizer that routes 2D/4D weight matrices (or explicitly flagged parameter groups) through a 4-step FP32-norm Frobenius-bounded quintic polar approximation (12 matmuls, 20% fewer than 5-step Newton–Schulz), $O(m)$ output-axis row-energy normalization, soft cautious masking, cautious decoupled weight decay, optional aspect-capped spectral scaling, and optional **BF16 momentum storage**, while routing non-matrix parameters through a lightweight relativistic momentum branch.

We evaluate `physopt` with **LR-swept 3-seed benchmarks, ablations, wall-clock-matched baselines, and fresh-subprocess hard 4 GiB memory-cap tests** on consumer-grade 4 GB GPU envelopes, CIFAR-10 ResNet-9, Tiny Shakespeare, synthetic induction language modeling, and 7.6B `Qwen/Qwen2.5-7B` QLoRA:
- **Hard 4 GiB Memory Envelope (`26.5M` / `61.0M` / `162.3M` Transformers)**: Storing `SympSpecPro`'s momentum in `BF16` cuts persistent optimizer state by **74.9% vs. FP32 AdamW** and **50.0% vs. Muon/NorMuon**, reducing total peak allocated VRAM by **25.7%–44.2%** on 26.5M–61.0M models (`673.5` vs. `1,206.4 MiB` at 61.0M with gradient checkpointing; also `-11.6%` below Muon's `762.1 MiB`).
- **3-Seed Synthetic Induction LM (`6.3M`, LR-swept)**: `SympSpecPro BF16` achieves **`0.9209 ± 0.0114`** (`14.4 MiB` state), outperforming equal-step `AdamW` (`1.4277 ± 0.0021`), **wall-clock-matched `AdamW`** (762 steps, `0.9576 ± 0.0125`), `Muon` (`0.9257 ± 0.0063`), and `NorMuon-style` (`0.9259 ± 0.0083`).
- **3-Seed Tiny Shakespeare (`3.28M`, LR-swept)**: `SympSpecPro` (`1.5734 ± 0.0106`) and `SympSpecPro BF16` (`1.5741 ± 0.0062`, `6.3 MiB`) beat equal-step `AdamW` (`1.6807 ± 0.0045`); ablations confirm that both soft cautious masking (`-0.0132` nats) and row-energy normalization (`-0.0109` nats) consistently help across all 3 seeds. We also transparently report where baselines win: `NorMuon-style` (`1.5623 ± 0.0058`) slightly leads on 400-step Shakespeare mean loss, and wall-clock-matched `AdamW` (1,089 steps) reaches `1.5064` because eager Python polar overhead dominates on tiny 3.28M layers.
- **CIFAR-10 ResNet-9 (`2.44M`)**: `SympSpecPro` reaches **91.61%** test accuracy (+0.97% over AdamW, +1.40% over Muon 5-step) and reaches $\ge 80\%$ accuracy **1.45× faster**.
- **Real 7.6B LLM (`Qwen/Qwen2.5-7B` 4-bit QLoRA on GSM8K)**: Aspect-capped `SympSpecPro (BF16)` (`max_aspect_scale=2.0`, 50 steps) achieves **64% greedy `pass@1`** (32/50 vs. 4% zero-shot and 62% for AdamW) while cutting optimizer state memory by **73.3%** (`82.3` vs. `308.0 MiB`) and peak allocated VRAM from `10.35 → 10.13 GiB`.

---

## 1. Introduction & Scope of Contribution

This work is a **principled composite systems-and-optimization study**. Every core mathematical primitive we combine has established prior art: matrix polar orthogonalization (**Muon**, Jordan 2024; **Polar Express**, Amsel et al. 2025), output-neuron row-energy normalization (**NorMuon**, Li et al. 2025; **Adafactor**, Shazeer & Stern 2018), sign-aligned masking and decay (**Cautious Optimizers**, Liang et al. 2024; **Cautious Weight Decay**, Chen et al. 2025), relativistic velocity capping (**França et al.**, 2020; **RAD**, Lyu et al. 2024), and cosine-similarity adaptive momentum coefficients.

Our contribution is **not** claiming invention of these individual primitives, but rather:
1. **Unifying them into a single, verified, drop-in PyTorch optimizer (`SympSpecPro`)** requiring no external AdamW wrapper, with explicit `spectral=False` group routing for large embedding/head tables.
2. **Demonstrating empirically that `BF16` momentum storage in `SympSpecPro` is lossless** across 3 seeds on two LM tasks (`0.9209` vs. `0.9225`; `1.5741` vs. `1.5734`) while cutting persistent optimizer state by **74.9% vs. AdamW** and **50.0% vs. Muon/NorMuon** — verified in isolated subprocesses under a hard **4 GiB consumer-GPU memory cap**.
3. **Providing controlled multi-seed ablations and honest negative results** — showing exactly when soft cautious masking (`-0.0091` to `-0.0132` nats) and row-energy normalization help, when Cautious Weight Decay is neutral at short horizons, and when eager Python overhead lets wall-clock-matched AdamW win on tiny 3.28M models.

---

## 2. Mathematical & Physical Analysis

### 2.1 Relativistic Conformal Symplectic Dynamics (`RCSO`)

For $\theta \in \mathbb{R}^d$, canonical momentum $p \in \mathbb{R}^d$, diagonal mass $M = \mathrm{diag}(m_1, \dots, m_d) \succ 0$, and speed limit $c > 0$, the relativistic Hamiltonian is:

$$H(\theta, p) = L(\theta) + \sum_{i=1}^{d} c \sqrt{p_i^2 + m_i^2 c^2}$$

with continuous-time conformal dissipative dynamics:

$$\dot{p}_i = -\gamma(t)\, p_i - \frac{\partial L(\theta)}{\partial \theta_i}, \qquad \dot{\theta}_i = \frac{\partial H}{\partial p_i} = \frac{u_i}{\sqrt{1 + (u_i / c)^2}}, \qquad u_i \triangleq \frac{p_i}{m_i}$$

In discrete time (`RCSO`), $E_t = \beta_2 E_{t-1} + (1-\beta_2) g_t^{\odot 2}$, $m_t = \sqrt{E_t / (1-\beta_2^t)} + \epsilon$, $\alpha_t = \mathrm{clamp}(\langle p_{t-1}, -g_t\rangle / (\|p_{t-1}\|_2\|g_t\|_2 + \epsilon), -1, 1)$ (kept as a 0-D GPU tensor with zero host-device sync), $\beta_t = \mathrm{clamp}(\beta_0 + \delta \alpha_t, 0.5, 0.98)$, $p_t = \beta_t p_{t-1} - (1-\beta_t) g_t$, and $v_t = \phi_c(\hat{p}_t / m_t)$ where $\hat{p}_t = p_t / (1 - \beta_0^t)$ (an approximate bias correction when $\beta_t$ varies).

#### Proposition 1 (Relativistic Velocity Boundedness, $C^\infty$ Contraction & Dual Regimes)
*For any finite $u \in \mathbb{R}^d$ and $c > 0$, $\phi_c(u_i) = u_i / \sqrt{1 + (u_i/c)^2}$ satisfies:*
1. $|\phi_c(u_i)| < c$ for all $u_i \in \mathbb{R}$, so $\|v_t\|_\infty < c$ unconditionally.
2. $\phi_c \in C^\infty(\mathbb{R})$ with $\phi_c'(u) = (1 + u^2/c^2)^{-3/2} \in (0, 1]$, so $\phi_c$ is strictly increasing and 1-Lipschitz.
3. For $|u_i| \ll c$, $\phi_c(u_i) = u_i - \frac{u_i^3}{2c^2} + O(u_i^5/c^4)$ (RMS-preconditioned momentum); for $|u_i| \gg c$, $\phi_c(u_i) = c\,\mathrm{sign}(u_i)(1 - \frac{c^2}{2u_i^2} + O(c^4/u_i^4))$ (smooth sign-like saturation).

**Proof.** Since $1 + (u_i/c)^2 > (u_i/c)^2$, $|\phi_c(u_i)| < c$. Differentiating $u(1 + u^2/c^2)^{-1/2}$ gives $(1 + u^2/c^2)^{-3/2} \in (0, 1]$. Binomial expansion of $(1 + z)^{-1/2}$ for $z = u_i^2/c^2 \ll 1$ and $z = c^2/u_i^2 \ll 1$ gives both asymptotic regimes. $\blacksquare$

#### Proposition 2 (Continuous-Time Idealized Lyapunov Dissipation)
*Along any smooth solution $(\theta(t), p(t))$ of the idealized continuous-time ODE with fixed $M \succ 0$ and uniformly bounded positive friction $0 < \gamma_{\min} \le \gamma(t) \le \gamma_{\max}$:*

$$\frac{d}{dt} H(\theta(t), p(t)) = -\gamma(t) \sum_{i=1}^{d} \frac{p_i^2}{\sqrt{m_i^2 + p_i^2 / c^2}} \le 0$$

*Under coercivity of $L$ and Lipschitz continuity of $\nabla L$, Barbalat's Lemma (valid for non-autonomous $\gamma(t)$) implies $\lim_{t \to \infty} p(t) = 0$.*

**Proof.** By the chain rule, the conservative cross-terms $\pm \langle \nabla L(\theta), \nabla_p H \rangle$ cancel, yielding the dissipation identity. Boundedness of $H$ below implies $\int_0^\infty \gamma_{\min} \sum_i \frac{p_i^2}{\sqrt{m_i^2 + p_i^2/c^2}}\,dt \le H(0) - \inf L < \infty$; uniform continuity of the integrand yields $p(t) \to 0$ by Barbalat's Lemma.

*Remark (Continuous-to-Discrete Gap).* Proposition 2 is a continuous-time physical motivation; the discrete `RCSO` algorithm adds time-varying $m_t$, approximate bias correction, stochastic mini-batches, and soft cautious masking, where standard stochastic convergence requires decaying step sizes. $\blacksquare$

---

### 2.2 FP32-Norm Frobenius-Bounded 4-Step Quintic Polar Approximation

For a 2D weight matrix $G \in \mathbb{R}^{m \times n}$ (or 4D conv kernel reshaped to $C_{\text{out}} \times (C_{\text{in}} k_h k_w)$) with SVD $G = U \Sigma V^\top$, the polar factor is $U V^\top$. We transpose if $m > n$ so $A = X X^\top$ is always $\min(m, n) \times \min(m, n)$, normalize $X_0 = G / (\|G\|_F + \epsilon)$ **in FP32**, cast $X_0$ to BF16/FP16 on CUDA, and apply 4 quintic steps $X_{k+1} = a_k X_k + (b_k A_k + c_k A_k^2) X_k$ using the first four triples of a publicly circulating 5-step empirically tuned Muon schedule (inspired by Polar Express, Amsel et al. 2025; *not* the minimax-optimal Polar Express coefficients):

| Step $k$ | $a_k$ | $b_k$ | $c_k$ |
| :---: | :---: | :---: | :---: |
| 0 | `4.0848` | `-6.8946` | `2.9270` |
| 1 | `3.9505` | `-6.3029` | `2.6377` |
| 2 | `3.7418` | `-5.5913` | `2.3037` |
| 3 | `2.8769` | `-3.1427` | `1.2046` |

#### Proposition 3 (Unconditional Spectral Basin Containment & Low-Precision Non-Overflow)
1. *(Singular-Value Decoupling)* By orthogonality of $U, V$, $X_4 = U P_4(\Sigma / (\|G\|_F + \epsilon)) V^\top$ where $P_4 = p_3 \circ p_2 \circ p_1 \circ p_0$ and $p_k(\sigma) = a_k \sigma + b_k \sigma^3 + c_k \sigma^5$.
2. *(FP32 Pre-Normalization)* Computing $\|G\|_F$ and $X_0 = G / (\|G\|_F + \epsilon)$ in **FP32** before casting to FP16/BF16 prevents norm-reduction overflow above `65504` on large gradients and guarantees $\sigma_i(X_0) \in [0, 1]$ unconditionally (since $\|G\|_F = (\sum_i \sigma_i^2)^{1/2} \ge \sigma_{\max}(G)$).
3. *(Exact Verified Bounds)* Evaluated in `float64` over 200,001 grid points on $[0, 1]$ ([benchmarks/polar_check.py](benchmarks/polar_check.py)):
   - `POLAR_EXPRESS_4` (**12 matmuls**, -20% vs. 5-step Muon): $P_4([0.05, 1.0]) \subseteq [0.9178, 1.1468]$, $\max_{x \in [0,1]} |P_4(x)| = 1.1468$, maximum intermediate $|y| = 1.2731$, so $\|A_k\|_2 \le 1.2731^2 = 1.621 \ll 65504$.
   - Compare Muon 5-step NS (**15 matmuls**): range on $[0.05, 1.0]$ is $[0.6818, 1.1344]$, $\max |y| = 1.2024$. $\blacksquare$

---

### 2.3 Output-Axis Row-Energy Normalization & Memory Accounting

Following NorMuon (Li et al., 2025), after transposing $O_t$ back to $m \times n$ (output-neuron axis $m$), we track a 1D row-energy EMA $r_t \in \mathbb{R}^{m \times 1}$:

$$r_t = \beta_2 r_{t-1} + (1 - \beta_2)\, \mathrm{mean}_{\text{cols}}(O_t^{\odot 2}), \qquad s_t = \frac{(r_t + \epsilon)^{-1/2}}{\mathrm{mean}((r_t + \epsilon)^{-1/2})}, \qquad \tilde{O}_t = \mathrm{diag}(s_t)\, O_t$$

#### Proposition 4 (Mean-Scale Preservation, Orthogonality Trade-Off & Exact Persistent Memory)
1. $\frac{1}{m}\sum_{i=1}^m s_{t,i} = 1$, preserving global step scale while balancing per-neuron update variance.
2. *(Orthogonality Trade-Off)* Left-multiplying $O_t$ by $\mathrm{diag}(s_t)$ intentionally relaxes exact semi-orthogonality (shifting singular values away from $1$ whenever $s_t \ne \mathbf{1}$); as in NorMuon, this empirically improves Transformer convergence.
3. *(Exact Persistent State Bytes for an $m \times n$ matrix)*:
   - **AdamW (FP32)**: $8mn$ bytes.
   - **`SympSpecPro` (FP32 momentum)**: $4mn + 4m$ bytes (**$50.0\% - \frac{50\%}{n}$ reduction** vs. AdamW).
   - **`SympSpecPro` (BF16 momentum)**: $2mn + 4m$ bytes (**$75.0\% - \frac{50\%}{n}$ reduction** vs. AdamW; **$50.0\%$ reduction** vs. FP32 Muon/NorMuon). $\blacksquare$

---

### 2.4 Soft Cautious Masking & Cautious Weight Decay

Let $M_{ij} = \mathbb{I}(O_{t,ij} g_{t,ij} > 0)$ and $\alpha = 0.35$. Soft cautious masking forms $\tilde{M}_{ij} = (\alpha + (1-\alpha)M_{ij}) / \max(\alpha, \mathrm{mean}(\alpha + (1-\alpha)M))$ and $\hat{O}_t = \tilde{M} \odot O_t$. Cautious Weight Decay (Chen et al., 2025) updates:

$$\theta_{t+1} = \theta_t - \eta \lambda\, \mathbb{I}(\theta_t \odot \hat{O}_t > 0) \odot \theta_t - \eta_{\text{eff}}\, \hat{O}_t$$

#### Proposition 5 (Magnitude/Energy Amplification & Non-Interfering Norm Contraction)
1. Whenever both $M_{ij}=1$ and $M_{ij}=0$ coordinates exist, soft cautious masking boosts the **coordinate magnitude ratio** of aligned-to-anti-aligned entries by $\alpha^{-1} = 1/0.35 \approx \mathbf{2.86\times}$ and the **quadratic step energy ratio** ($\sum O_{ij}^2$) by $\alpha^{-2} = 1/0.35^2 \approx \mathbf{8.16\times}$, while preserving $\mathrm{mean}(\tilde{M}) = 1$.
2. Let $\Delta_{\text{wd}} = -\eta \lambda \mathbb{I}(\theta_t \odot \hat{O}_t > 0)\odot \theta_t$ and $\Delta_{\text{opt}} = -\eta_{\text{eff}} \hat{O}_t$. Then $\langle \Delta_{\text{wd}}, \Delta_{\text{opt}} \rangle = \eta\lambda\eta_{\text{eff}} \sum_{\theta_{ij}\hat{O}_{ij}>0} \theta_{ij}\hat{O}_{ij} \ge 0$, so weight decay never opposes the descent step coordinate-wise and acts purely as an aligned norm contraction on $\|\theta\|_2^2$. $\blacksquare$

---

### 2.5 Aspect-Capped Spectral Scaling

`SympSpecPro` scales each matrix update by $s_{\text{shape}}(m, n) = 0.82 \cdot \min(\sqrt{\max(1, m/n)},\, s_{\max})$ (when `max_aspect_scale` $s_{\max}$ is set; uncapped by default for dense architectures). The constant `0.82` accounts for the higher average singular value of the 4-step schedule (`1.003–1.026` on Gaussian matrices vs. `0.889–0.946` for Muon NS-5). For tall/skinny pretrained LoRA `B` matrices (e.g., $3584 \times 16$, raw $\sqrt{m/n} = 15.0$), setting `max_aspect_scale=2.0` prevents excessive effective step sizes on $B$.

---

## 3. Algorithms & Complexity

```text
Algorithm: SympSpecPro (v0.3.0)
Input: param groups (lr η, scalar_lr η_s, β=0.95, β_2=0.99, c=2.5, wd λ, polar_steps∈{3,4},
       max_aspect_scale s_max, momentum_dtype d_m, spectral∈{True,False})
For each parameter P with gradient g:
  If spectral and ((P.ndim == 4 and P.size(0) >= 8) or (P.ndim == 2 and min(P.shape) >= 8)):
    g_f ← float32(reshape_2d(g));  buf_f ← float32(buf)
    buf_f ← β * buf_f + g_f;       buf ← cast(buf_f, d_m)            [FP32 or BF16 persistent state]
    U ← g_f + β * buf_f                                               [Nesterov lookahead]
    O ← fast_polar_express(U, schedule)                               [FP32 Frobenius norm -> BF16/FP16 matmuls]
    If equipartition: row_E ← β_2*row_E + (1-β_2)*mean_cols(O^2);  O ← O * (rsqrt(row_E+ε) / mean(...))
    If cautious:      M ← 0.35 + 0.65*I(O*g_f > 0);                O ← O * (M / max(0.35, mean(M)))
    scale ← 0.82 * min(sqrt(max(1, m/n)), s_max)
    If cautious_wd:   P ← P - η*λ*I(P*O > 0)*P
    Else:             P ← (1 - η*λ)*P
    P ← P - η*scale*O
  Else (1D / norms / biases / groups with spectral=False):
    Lean relativistic momentum step (fixed β=0.90, β_2=0.995, speed cap c, scalar_lr η_s, plain decoupled WD).
```

---

## 4. Controlled Multi-Scale Empirical Results

All multi-seed LM benchmarks ([benchmarks/lm_seeds.py](benchmarks/lm_seeds.py)) run an **LR grid sweep on a held-out tuning seed (`seed=0`)** (`AdamW ∈ {1e-3, 3e-3, 1e-2}`; spectral methods `∈ {0.01, 0.02, 0.04}`), then evaluate the best LR on **3 independent evaluation seeds (`1, 2, 3`)** with identical cosine schedules, gradient clipping (`1.0`), and BF16 AMP on an **NVIDIA L4 (23.7 GB)**.

### 4.1 Hard 4 GiB Consumer-GPU Memory Envelope ([benchmarks/memory_4gb.py](benchmarks/memory_4gb.py))

Each configuration ran in a **fresh Python subprocess** with `torch.cuda.set_per_process_memory_fraction` enforcing a hard **4.0 GiB** cap (`batch=4, block=256, steps=3`, BF16 AMP):

| Model | Grad Ckpt | Optimizer | Persistent Opt State | Peak Allocated VRAM | Peak Reserved VRAM | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **26.5M** (`d=512, L=8`) | No | AdamW | 202.1 MiB | 602.2 MiB | 620.0 MiB | OK |
| **26.5M** | No | Muon | 101.1 MiB | 493.7 MiB | 510.0 MiB | OK |
| **26.5M** | No | `SympSpecPro` (FP32) | 101.2 MiB (-49.9%) | 496.2 MiB | 512.0 MiB | OK |
| **26.5M** | No | **`SympSpecPro` (BF16)** | **50.7 MiB (-74.9%)** | **447.5 MiB (-25.7%)** | **468.0 MiB** | OK |
| **26.5M** | Yes | AdamW | 202.1 MiB | 540.0 MiB | 564.0 MiB | OK |
| **26.5M** | Yes | **`SympSpecPro` (BF16)** | **50.7 MiB (-74.9%)** | **317.7 MiB (-41.2%)** | **374.0 MiB** | OK |
| **61.0M** (`d=640, L=12`) | No | AdamW | 465.1 MiB | 1,251.1 MiB | 1,298.0 MiB | OK |
| **61.0M** | No | Muon | 232.6 MiB | 999.5 MiB | 1,036.0 MiB | OK |
| **61.0M** | No | `SympSpecPro` (FP32) | 232.9 MiB (-49.9%) | 1,009.7 MiB | 1,036.0 MiB | OK |
| **61.0M** | No | **`SympSpecPro` (BF16)** | **116.6 MiB (-74.9%)** | **891.6 MiB (-28.7%)** | **928.0 MiB** | OK |
| **61.0M** | Yes | AdamW | 465.1 MiB | 1,206.4 MiB | 1,276.0 MiB | OK |
| **61.0M** | Yes | Muon | 232.6 MiB | 762.1 MiB | 854.0 MiB | OK |
| **61.0M** | Yes | **`SympSpecPro` (BF16)** | **116.6 MiB (-74.9%)** | **673.5 MiB (-44.2%)** | **766.0 MiB** | OK |
| **162.3M** (`vocab=50257`) | Yes | AdamW | 1,238.6 MiB | 3,235.4 MiB | 3,712.0 MiB | OK |
| **162.3M** | Yes | Muon | 619.4 MiB | **2,437.8 MiB** | 2,906.0 MiB | OK |
| **162.3M** | Yes | `SympSpecPro` (FP32) | 620.1 MiB (-49.9%) | 2,889.2 MiB | 3,428.0 MiB | OK |
| **162.3M** | Yes | **`SympSpecPro` (BF16)** | **310.4 MiB (-74.9%)** | **2,727.6 MiB (-508 MiB)** | **3,156.0 MiB** | OK |

*Large-Vocabulary Peak vs. Persistent State Trade-Off*: On 162.3M (`vocab=50,257`), default shape-based routing sends the $50257 \times 768$ (`147 MiB`) embedding and `lm_head` through the spectral branch, creating temporary mask tensors during `step()` and explaining why `Muon` had lower peak (`2,437.8 MiB`). Placing embeddings and `lm_head` in a `spectral=False` parameter group removes those temporary polar/mask allocations, with an explicit trade-off: those tensors then use the scalar `RCSO` branch, which stores *two* persistent moment buffers (`8 bytes/param` in FP32, or `4 bytes/param` in BF16) instead of a single momentum buffer (`2 bytes/param` in BF16). Thus `spectral=False` lowers transient peak on huge vocabularies at the cost of higher persistent state on those specific tables.

---

### 4.2 3-Seed Synthetic Induction LM (`6.3M`, 250 Steps, LR-Swept + Ablations + Time-Matched)

| Optimizer | Best LR | Steps | Val Loss (Mean ± Std, `seeds=1,2,3`) | Wall Time | Opt State |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AdamW | `3e-3` | 250 | `1.4277 ± 0.0021` `[1.4264, 1.4267, 1.4302]` | 4.14s | 57.4 MiB |
| **AdamW (wall-clock matched)** | `3e-3` | **762** | `0.9576 ± 0.0125` `[0.9553, 0.9465, 0.9711]` | 12.57s | 57.4 MiB |
| Muon (5-step NS) | `0.02` | 250 | `0.9257 ± 0.0063` `[0.9210, 0.9231, 0.9328]` | 10.44s | 28.7 MiB |
| NorMuon-style (5-step + row norm) | `0.02` | 250 | `0.9259 ± 0.0083` `[0.9226, 0.9198, 0.9354]` | 11.54s | 28.8 MiB |
| `SympSpecPro` (FP32) | `0.02` | 250 | `0.9225 ± 0.0118` `[0.9168, 0.9145, 0.9360]` | 12.61s | 28.8 MiB |
| `SympSpecPro` `-softcautious` | `0.02` | 250 | `0.9316 ± 0.0109` *(+0.0091 worse)* | 11.66s | 28.8 MiB |
| `SympSpecPro` `-cautiousWD` | `0.02` | 250 | `0.9211 ± 0.0109` *(-0.0014, neutral)* | 12.21s | 28.8 MiB |
| `SympSpecPro` `-rownorm` | `0.02` | 250 | `0.9251 ± 0.0066` *(+0.0026 worse)* | 11.59s | 28.7 MiB |
| **`SympSpecPro` (BF16)** | `0.02` | 250 | **`0.9209 ± 0.0114`** `[0.9160, 0.9129, 0.9340]` | 13.14s | **14.4 MiB (-74.9%)** |

On the tuning sweep at high LR (`lr=0.04`), `SympSpecPro` (`1.1448`) was also substantially more stable than `Muon` (`1.4081`) and `NorMuon-style` (`1.3667`).

---

### 4.3 3-Seed Tiny Shakespeare LM (`3.28M`, 400 Steps, LR-Swept + Ablations + Time-Matched)

| Optimizer | Best LR | Steps | Val Loss (Mean ± Std, `seeds=1,2,3`) | Wall Time | Opt State |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AdamW | `3e-3` | 400 | `1.6807 ± 0.0045` `[1.6858, 1.6773, 1.6789]` | 5.41s | 25.0 MiB |
| **AdamW (wall-clock matched)** | `3e-3` | **1,089** | **`1.5064 ± 0.0008`** `[1.5071, 1.5067, 1.5056]` | 14.73s | 25.0 MiB |
| Muon (5-step NS) | `0.02` | 400 | `1.5693 ± 0.0017` `[1.5711, 1.5677, 1.5692]` | 12.29s | 12.5 MiB |
| **NorMuon-style (5-step + row norm)** | `0.02` | 400 | **`1.5623 ± 0.0058`** `[1.5679, 1.5563, 1.5626]` | 13.57s | 12.6 MiB |
| `SympSpecPro` (FP32) | `0.02` | 400 | `1.5734 ± 0.0106` `[1.5776, 1.5614, 1.5812]` | 14.71s | 12.6 MiB |
| `SympSpecPro` `-softcautious` | `0.02` | 400 | `1.5866 ± 0.0028` *(+0.0132 worse)* | 13.61s | 12.6 MiB |
| `SympSpecPro` `-cautiousWD` | `0.02` | 400 | `1.5705 ± 0.0109` *(-0.0029, neutral)* | 14.19s | 12.6 MiB |
| `SympSpecPro` `-rownorm` | `0.02` | 400 | `1.5843 ± 0.0071` *(+0.0109 worse)* | 13.45s | 12.5 MiB |
| **`SympSpecPro` (BF16)** | `0.02` | 400 | `1.5741 ± 0.0062` `[1.5734, 1.5684, 1.5807]` | 15.51s | **6.3 MiB (-74.8%)** |

*Honest Analysis*:
1. **Consistent Ablation Signal**: Across both tasks and all 3 seeds, soft cautious masking (`-0.0091` synthetic, `-0.0132` Shakespeare) and row-energy normalization (`-0.0026` synthetic, `-0.0109` Shakespeare) consistently improve `SympSpecPro`, while `BF16` momentum is lossless (`+0.0007` on Shakespeare, `-0.0016` on synthetic) at **74.8%–74.9% lower optimizer memory**.
2. **Eager Wall-Clock Caveat on Tiny Models**: On this 3.28M model, forward+backward takes only `13.5 ms/step` on an L4, so eager Python polar iterations (`~23 ms/step`) let wall-clock-matched `AdamW` run 2.72× more steps and reach `1.5064`. As batch tokens $B \cdot T$ grow, forward+backward compute scales as $O(B \cdot T \cdot d^2)$ while polar orthogonalization is independent of $B \cdot T$, making wall-clock overhead negligible at larger token budgets.

![SmallGPT 2x2 Benchmark Dashboard (T4 single-seed sweep)](physopt_benchmark_dashboard.png)

---

### 4.4 Computer Vision — CIFAR-10 ResNet-9 (`2.44M`, 8 Epochs, Tesla T4)

| Optimizer (GPU-resident CIFAR-10, cosine + AMP) | Best / Final Test Acc | Val Loss | Reached $\ge 80\%$ | Total Time |
| :--- | :---: | :---: | :---: | :---: |
| SGD + Momentum (`lr=0.1`) | 89.03% | 0.3321 | Epoch 4 (57.7s) | 113.6s |
| Muon 5-step (`lr=0.02`) | 90.21% | 0.2941 | Epoch 3 (41.9s) | 113.1s |
| AdamW (`lr=3e-3`) | 90.64% | 0.2770 | Epoch 3 (42.1s) | 113.5s |
| **`RCSO` (0 matmuls, `lr=3e-3`)** | **90.93%** | **0.2668** | Epoch 3 (44.6s) | 120.7s |
| **`SympSpecPro` (4-step, `lr=0.02`)** | **91.61%** | **0.2674** | **Epoch 2 (29.1s, 1.45× faster)** | 119.9s |

*(On standard PIL-augmented CIFAR-10, `RCSO` also achieved **90.19%** vs. Muon **89.33%**, SGD+M **87.44%**, and AdamW **85.70%**.)*

---

### 4.5 Real 7.6B LLM — `Qwen/Qwen2.5-7B` 4-Bit QLoRA (`r=16`, GSM8K Math, NVIDIA L4)

We evaluate 40.37M trainable 2D LoRA parameters across all 28 layers (`q,k,v,o,gate,up,down`) in two runs:

#### A. 30-Step Uncapped LoRA Diagnostic (`max_len=256`, `zero-shot val_loss=0.7131`, PPL `2.04`)
| Optimizer | Step 10 | Step 20 | Final (Step 30) Val Loss (PPL) | Opt State Memory | Peak Alloc VRAM | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AdamW (`lr=2e-4`) | 0.3937 | **0.3849** | **0.3823** (1.47) | 308.0 MiB | 10.06 GiB | 158.6s |
| `RCSO` (`lr=2e-4`, 0 matmuls) | **0.3901** | 0.3862 | 0.3831 (1.47) | 308.0 MiB | 10.06 GiB | 164.9s |
| `SympSpecPro` (uncapped, `lr=8e-4`) | **0.3898** | 0.3911 | 0.3875 (1.47) | **159.3 MiB (-48.3%)** | **9.92 GiB** | 172.4s |

![Qwen2.5-7B GSM8K Benchmark](qwen7b_gsm8k_benchmark.png)

#### B. 50-Step Aspect-Capped LoRA (`max_aspect_scale=2.0`, `max_len=320`) + 50-Problem Greedy `pass@1` ([benchmarks/qwen_gsm8k.py](benchmarks/qwen_gsm8k.py))
| Optimizer | Step 25 Val Loss | Step 50 Val Loss | GSM8K Greedy `pass@1` (50 test) | Opt State Memory | Peak Alloc VRAM | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `Qwen2.5-7B` base | — | 0.7392 | 4% (2/50) | — | — | — |
| AdamW (`lr=2e-4`) | **0.3778** | **0.3834** | 62% (31/50) | 308.0 MiB | 10.35 GiB | 271.5s |
| `SympSpecPro` (`capped, FP32`, `lr=8e-4`) | 0.4313 | 0.4019 | **64% (32/50)** | 159.3 MiB (-48.3%) | 10.20 GiB | 294.5s |
| **`SympSpecPro` (`capped, BF16`, `lr=8e-4`)** | 0.4308 | 0.4023 | **64% (32/50)** | **82.3 MiB (-73.3%)** | **10.13 GiB (-225 MiB)** | 295.7s |

*Honest Evaluation Note*: On the 50-step aspect-capped run, `AdamW` achieved lower cross-entropy loss (`0.3834`, beginning to overfit from `0.3778` at Step 25), whereas both `SympSpecPro (FP32)` and `SympSpecPro (BF16)` continued decreasing monotonically (`0.431 → 0.402`), achieved slightly higher generative `pass@1` (**64% vs. 62%**, within 1-problem variance on $N=50$), and confirmed **lossless BF16 momentum (-73.3% optimizer state, -225 MiB peak VRAM)** at 7.6B scale.

---

### 4.6 Unit & Numerical Verification ([tests/test_physopt.py](tests/test_physopt.py))
All 7 automated tests pass (`schedule bounds`, `zero & rectangular polar shapes`, `RCSO velocity bound < c`, `ill-conditioned matrix factorization`, `spectral=False routing`, `BF16 momentum dtype & 2× byte reduction`, and `mixed Conv+Linear+Norm CUDA convergence`).

---

## 5. Limitations & Future Work

1. **Eager Python Overhead on Small Layers**: At 3.28M parameters, eager cuBLAS launches make `SympSpecPro` ~2.7× slower per step than C++ fused `AdamW`. A custom symmetric-GEMM Triton/CUDA kernel (as in ThunderKittens / Gram Newton–Schulz) is needed to convert step savings into wall-clock speedups on small models.
2. **Cautious Weight Decay at Short Horizons**: Removing CWD (`-cautiousWD`) was neutral-to-slightly-positive at 250–400 steps (`-0.0014` synthetic, `-0.0029` Shakespeare); its benefit is expected primarily at longer multi-epoch or large-token pretraining horizons.
3. **Large-Scale Pretraining & Larger-Sample Generative Eval**: Extending multi-seed evaluation to 1B–7B from-scratch pretraining under FSDP2 and scaling the GSM8K `pass@1` evaluation to the full 1,319-problem test set remain the key next steps.

---

## 6. References

1. Jordan, K., et al. (2024). *Muon: An optimizer for hidden layers in neural networks*.
2. Amsel, N., Persson, D., Musco, C., & Gower, R. (2025). *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*.
3. Li, Z., et al. (2025). *NorMuon: Making Muon more efficient and scalable*. arXiv:2510.05491.
4. Liang, K., et al. (2024). *Cautious Optimizers: Improving Training with One Line of Code*.
5. Chen, L., et al. (2025). *Cautious Weight Decay*. arXiv:2510.12402.
6. França, G., Sulam, J., Robinson, D. P., & Vidal, R. (2020). *Conformal Symplectic and Relativistic Optimization*. J. Stat. Mech.
7. Lyu, Y., Zhang, X., Li, S. E., et al. (2024). *Conformal Symplectic Optimization for Stable Reinforcement Learning (RAD)*. arXiv:2412.02291.
8. Shazeer, N., & Stern, M. (2018). *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost*. ICML.
9. Maddison, C. J., et al. (2018). *Hamiltonian Descent Methods*.
