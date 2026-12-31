"""
Multi-seed language-modeling benchmark with a learning-rate sweep, ablations and a
wall-clock-matched AdamW baseline.

Protocol:
  1. LR sweep on a held-out tuning seed (0) for AdamW, Muon, NorMuon-style and SympSpecPro.
  2. Best LR per optimizer is re-run on evaluation seeds 1, 2, 3.
  3. SympSpecPro ablations (no soft-cautious mask, no cautious WD, no row-energy norm, BF16
     momentum) reuse SympSpecPro's best LR.
  4. AdamW is re-run with a step budget scaled by the measured wall-clock ratio
     (SympSpecPro time / AdamW time), so both get the same training time.

Usage: python lm_seeds.py --task synthetic|shakespeare --out results.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time

import torch

sys.path.insert(0, ".")
from baselines import Muon  # noqa: E402
from common import GPT, get_batch, optimizer_state_mib, synthetic_induction_corpus, tiny_shakespeare  # noqa: E402
from physopt import SympSpecPro  # noqa: E402

TASKS = {
    "synthetic": dict(d_model=320, n_layers=6, n_heads=5, block=128, bs=32, steps=250),
    "shakespeare": dict(d_model=256, n_layers=4, n_heads=4, block=128, bs=64, steps=400),
}

SCALAR_LR = 3e-3


def make_opt(name, params, lr):
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    if name == "Muon":
        return Muon(params, lr=lr, adam_lr=SCALAR_LR, weight_decay=0.01)
    if name == "NorMuon-style":
        return Muon(params, lr=lr, adam_lr=SCALAR_LR, weight_decay=0.01, normuon=True)
    if name == "SympSpecPro":
        return SympSpecPro(params, lr=lr, scalar_lr=SCALAR_LR, weight_decay=0.01)
    if name == "SympSpecPro -softcautious":
        return SympSpecPro(params, lr=lr, scalar_lr=SCALAR_LR, weight_decay=0.01, cautious=False)
    if name == "SympSpecPro -cautiousWD":
        return SympSpecPro(params, lr=lr, scalar_lr=SCALAR_LR, weight_decay=0.01, cautious_wd=False)
    if name == "SympSpecPro -rownorm":
        return SympSpecPro(params, lr=lr, scalar_lr=SCALAR_LR, weight_decay=0.01, equipartition=False)
    if name == "SympSpecPro BF16":
        return SympSpecPro(params, lr=lr, scalar_lr=SCALAR_LR, weight_decay=0.01,
                           momentum_dtype=torch.bfloat16)
    raise ValueError(name)


def run(task, data, opt_name, lr, seed, steps, device):
    cfg = TASKS[task]
    train, val, vocab = data
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = GPT(vocab, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["block"]).to(device)
    opt = make_opt(opt_name, model.parameters(), lr)
    base = [(g["lr"], g.get("scalar_lr", g.get("adam_lr"))) for g in opt.param_groups]
    gen = torch.Generator().manual_seed(seed + 1000)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    warm = max(1, int(0.1 * steps))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= warm:
            mult = step / warm
        else:
            mult = 0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g, (blr, bslr) in zip(opt.param_groups, base):
            g["lr"] = blr * mult
            if "scalar_lr" in g:
                g["scalar_lr"] = bslr * mult
            if "adam_lr" in g:
                g["adam_lr"] = bslr * mult
        x, y = get_batch(train, cfg["bs"], cfg["block"], gen, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    model.eval()
    egen = torch.Generator().manual_seed(777)
    tot = 0.0
    with torch.no_grad():
        for _ in range(20):
            x, y = get_batch(val, cfg["bs"], cfg["block"], egen, device)
            with torch.autocast("cuda", dtype=amp_dtype):
                _, l = model(x, y)
            tot += l.item()
    val_loss = tot / 20
    if not math.isfinite(val_loss):
        val_loss = float("inf")
    return dict(val_loss=val_loss, time_s=elapsed, opt_mib=optimizer_state_mib(opt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    data = synthetic_induction_corpus() if args.task == "synthetic" else tiny_shakespeare()
    steps = TASKS[args.task]["steps"]
    res = dict(task=args.task, gpu=torch.cuda.get_device_name(0), sweep={}, seeds={}, best_lr={})

    grids = {
        "AdamW": [1e-3, 3e-3, 1e-2],
        "Muon": [0.01, 0.02, 0.04],
        "NorMuon-style": [0.01, 0.02, 0.04],
        "SympSpecPro": [0.01, 0.02, 0.04],
    }
    for name, grid in grids.items():
        res["sweep"][name] = {}
        for lr in grid:
            r = run(args.task, data, name, lr, 0, steps, device)
            res["sweep"][name][str(lr)] = r["val_loss"]
            print(f"[sweep] {args.task} {name:14s} lr={lr:<7g} val={r['val_loss']:.4f}", flush=True)
        res["best_lr"][name] = min(grid, key=lambda lr: res["sweep"][name][str(lr)])

    configs = [
        ("AdamW", res["best_lr"]["AdamW"]),
        ("Muon", res["best_lr"]["Muon"]),
        ("NorMuon-style", res["best_lr"]["NorMuon-style"]),
        ("SympSpecPro", res["best_lr"]["SympSpecPro"]),
        ("SympSpecPro -softcautious", res["best_lr"]["SympSpecPro"]),
        ("SympSpecPro -cautiousWD", res["best_lr"]["SympSpecPro"]),
        ("SympSpecPro -rownorm", res["best_lr"]["SympSpecPro"]),
        ("SympSpecPro BF16", res["best_lr"]["SympSpecPro"]),
    ]
    for name, lr in configs:
        runs = [run(args.task, data, name, lr, s, steps, device) for s in (1, 2, 3)]
        res["seeds"][name] = dict(lr=lr, steps=steps, runs=runs)
        vals = [r["val_loss"] for r in runs]
        print(f"[seeds] {args.task} {name:26s} lr={lr:<7g} val={statistics.mean(vals):.4f}"
              f" +- {statistics.stdev(vals):.4f} {[round(v, 4) for v in vals]}"
              f" time={statistics.mean(r['time_s'] for r in runs):.2f}s opt={runs[0]['opt_mib']:.1f}MiB",
              flush=True)

    t_s = statistics.mean(r["time_s"] for r in res["seeds"]["SympSpecPro"]["runs"])
    t_a = statistics.mean(r["time_s"] for r in res["seeds"]["AdamW"]["runs"])
    tm_steps = int(round(steps * t_s / t_a))
    runs = [run(args.task, data, "AdamW", res["best_lr"]["AdamW"], s, tm_steps, device) for s in (1, 2, 3)]
    res["seeds"]["AdamW (time-matched)"] = dict(lr=res["best_lr"]["AdamW"], steps=tm_steps, runs=runs)
    vals = [r["val_loss"] for r in runs]
    print(f"[seeds] {args.task} AdamW time-matched steps={tm_steps} val={statistics.mean(vals):.4f}"
          f" +- {statistics.stdev(vals):.4f} {[round(v, 4) for v in vals]}"
          f" time={statistics.mean(r['time_s'] for r in runs):.2f}s", flush=True)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
