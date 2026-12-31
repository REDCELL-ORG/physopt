"""Shared models and datasets for the physopt benchmark scripts."""

from __future__ import annotations

import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    """Pre-norm Transformer block: causal SDPA attention + SwiGLU MLP."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        d_ff = ((int(d_model * 8 / 3) + 31) // 32) * 32
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, T, C))
        u, gate = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(u) * gate)


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, block_size, grad_ckpt=False):
        super().__init__()
        self.grad_ckpt = grad_ckpt
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False) if (self.grad_ckpt and self.training) else blk(x)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def synthetic_induction_corpus(n_tokens=160_000, vocab=64, seed=123):
    """Deterministic structured token stream: 24 recurring motifs plus copy (induction) episodes."""
    g = torch.Generator().manual_seed(seed)
    motifs = torch.randint(4, vocab, (24, 8), generator=g)
    seq, cur = [], 0
    while len(seq) < n_tokens:
        if torch.rand(1, generator=g).item() < 0.35:
            k = torch.randint(0, 4, (1,), generator=g).item()
            payload = torch.randint(4, vocab, (4,), generator=g).tolist()
            seq.extend([k] + payload + motifs[cur % 24][:4].tolist() + [k] + payload)
        else:
            seq.extend(motifs[cur % 24].tolist())
        cur = (cur * 7 + 3 + torch.randint(0, 3, (1,), generator=g).item()) % 24
    data = torch.tensor(seq[:n_tokens], dtype=torch.long)
    split = int(0.875 * n_tokens)
    return data[:split], data[split:], vocab


def tiny_shakespeare(cache_dir="."):
    path = os.path.join(cache_dir, "tinyshakespeare.txt")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    return data[:split], data[split:], len(chars)


def get_batch(data, batch_size, block_size, gen, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    offs = torch.arange(block_size).unsqueeze(0)
    x = data[ix.unsqueeze(1) + offs]
    y = data[ix.unsqueeze(1) + offs + 1]
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def optimizer_state_mib(opt) -> float:
    return sum(
        v.numel() * v.element_size()
        for st in opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    ) / (1024 ** 2)
