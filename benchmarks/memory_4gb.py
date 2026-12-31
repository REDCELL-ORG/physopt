"""
Optimizer-state and peak-memory measurement under a hard 4 GiB allocation cap
(emulating a consumer-grade 4 GB GPU on a larger card).

Each (model, optimizer) pair runs in a fresh process so allocator state cannot leak between runs.
Usage: python memory_4gb.py            (driver; spawns one subprocess per configuration)
"""

from __future__ import annotations

import json
import subprocess
import sys

CAP_GIB = 4.0
MODELS = {
    "26M": dict(vocab=1024, d_model=512, n_layers=8, n_heads=8),
    "61M": dict(vocab=1024, d_model=640, n_layers=12, n_heads=10),
    "124M": dict(vocab=50257, d_model=768, n_layers=12, n_heads=12),
}
OPTS = ["AdamW", "Muon", "SympSpecPro", "SympSpecPro BF16"]
BATCH, BLOCK, STEPS = 4, 256, 3


def child(model_key, opt_name, grad_ckpt):
    import torch

    sys.path.insert(0, ".")
    from baselines import Muon
    from common import GPT, optimizer_state_mib
    from physopt import SympSpecPro

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_GIB * 1024 ** 3 / total))
    cfg = MODELS[model_key]
    out = dict(model=model_key, opt=opt_name, grad_ckpt=grad_ckpt)
    try:
        model = GPT(cfg["vocab"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"], BLOCK,
                    grad_ckpt=grad_ckpt).cuda()
        out["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
        if opt_name == "AdamW":
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        elif opt_name == "Muon":
            opt = Muon(model.parameters(), lr=0.02)
        elif opt_name == "SympSpecPro":
            opt = SympSpecPro(model.parameters(), lr=0.02)
        else:
            opt = SympSpecPro(model.parameters(), lr=0.02, momentum_dtype=torch.bfloat16)
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator(device="cuda").manual_seed(0)
        for _ in range(STEPS):
            x = torch.randint(0, cfg["vocab"], (BATCH, BLOCK), device="cuda", generator=g)
            y = torch.randint(0, cfg["vocab"], (BATCH, BLOCK), device="cuda", generator=g)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        out["opt_state_mib"] = optimizer_state_mib(opt)
        out["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024 ** 2
        out["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        out["status"] = "OOM"
    print("RESULT " + json.dumps(out), flush=True)


def driver():
    results = []
    for grad_ckpt in (False, True):
        for mk in MODELS:
            for on in OPTS:
                proc = subprocess.run([sys.executable, __file__, "child", mk, on, str(int(grad_ckpt))],
                                      capture_output=True, text=True)
                line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
                if line is None:
                    r = dict(model=mk, opt=on, grad_ckpt=grad_ckpt, status="error",
                             stderr=proc.stderr[-400:])
                else:
                    r = json.loads(line[len("RESULT "):])
                results.append(r)
                print(json.dumps(r), flush=True)
    with open("memory_4gb_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3], bool(int(sys.argv[4])))
    else:
        driver()
