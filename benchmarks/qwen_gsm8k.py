"""
Qwen2.5-7B 4-bit QLoRA (r=16) on GSM8K: 100 optimizer steps (800 unique training examples),
validation loss on 40 held-out test problems, and greedy pass@1 on the first 100 test problems.

Requires: transformers, peft, bitsandbytes, datasets, accelerate and a >=16 GB GPU.
Usage: python qwen_gsm8k.py --out qwen_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time

import torch

sys.path.insert(0, ".")
from physopt import SympSpecPro  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-7B"
STEPS, MICRO_BS, ACCUM, MAX_LEN = 100, 2, 4, 320
N_VAL_LOSS, N_PASS1, GEN_BS, MAX_NEW = 40, 50, 10, 256


def extract_answer(text: str):
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        s = m.group(1)
    else:
        nums = re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return None
        s = nums[-1]
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v


def main():
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")

    ds = load_dataset("openai/gsm8k", "main")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lcfg)
    init = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    def reset():
        with torch.no_grad():
            for k, v in model.named_parameters():
                if v.requires_grad:
                    v.copy_(init[k].to(v.device, dtype=v.dtype))

    def encode(ex):
        prompt = f"Question: {ex['question']}\nAnswer: "
        full = prompt + ex["answer"] + tok.eos_token
        enc = tok(full, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
        p_len = len(tok(prompt, truncation=True, max_length=MAX_LEN)["input_ids"])
        ids, attn = enc["input_ids"][0], enc["attention_mask"][0]
        labels = ids.clone()
        labels[:p_len] = -100
        labels[attn == 0] = -100
        return ids, attn, labels

    train = [encode(ds["train"][i]) for i in range(STEPS * MICRO_BS * ACCUM)]
    val = [encode(ds["test"][i]) for i in range(N_VAL_LOSS)]

    @torch.no_grad()
    def val_loss():
        model.eval()
        torch.cuda.empty_cache()
        tot = 0.0
        for i in range(0, len(val), 2):
            b = val[i:i + 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=torch.stack([x[0] for x in b]).to(dev),
                            attention_mask=torch.stack([x[1] for x in b]).to(dev),
                            labels=torch.stack([x[2] for x in b]).to(dev))
            tot += out.loss.item() * len(b)
        model.train()
        return tot / len(val)

    @torch.no_grad()
    def pass_at_1():
        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        correct = 0
        for i in range(0, N_PASS1, GEN_BS):
            exs = [ds["test"][j] for j in range(i, min(i + GEN_BS, N_PASS1))]
            prompts = [f"Question: {e['question']}\nAnswer: " for e in exs]
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for e, t in zip(exs, texts):
                t = t.split("\nQuestion:")[0]
                gold = extract_answer(e["answer"])
                pred = extract_answer(t)
                if pred is not None and gold is not None and abs(pred - gold) < 1e-6:
                    correct += 1
        tok.padding_side = "right"
        model.config.use_cache = False
        model.train()
        return correct / N_PASS1

    results = dict(model=MODEL_ID, steps=STEPS, eff_batch=MICRO_BS * ACCUM, gpu=torch.cuda.get_device_name(0))
    reset()
    results["base"] = dict(val_loss=val_loss(), pass1=pass_at_1())
    print("base", results["base"], flush=True)

    configs = {
        "AdamW lr=2e-4": lambda p: torch.optim.AdamW(p, lr=2e-4, weight_decay=0.01),
        "SympSpecPro (capped, lr=8e-4)": lambda p: SympSpecPro(
            p, lr=8e-4, scalar_lr=2e-4, weight_decay=0.01, max_aspect_scale=2.0
        ),
        "SympSpecPro (capped, BF16)": lambda p: SympSpecPro(
            p, lr=8e-4, scalar_lr=2e-4, weight_decay=0.01, max_aspect_scale=2.0,
            momentum_dtype=torch.bfloat16
        ),
    }
    for name, mk in configs.items():
        reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = mk(params)
        base_lr = [(g["lr"], g.get("scalar_lr")) for g in opt.param_groups]
        curve = []
        t0 = time.perf_counter()
        ptr = 0
        model.train()
        for step in range(1, STEPS + 1):
            warm = 10
            mult = step / warm if step <= warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / (STEPS - warm)))
            for g, (blr, bslr) in zip(opt.param_groups, base_lr):
                g["lr"] = blr * mult
                if bslr is not None:
                    g["scalar_lr"] = bslr * mult
            opt.zero_grad(set_to_none=True)
            for _ in range(ACCUM):
                b = train[ptr:ptr + MICRO_BS]
                ptr += MICRO_BS
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=torch.stack([x[0] for x in b]).to(dev),
                                attention_mask=torch.stack([x[1] for x in b]).to(dev),
                                labels=torch.stack([x[2] for x in b]).to(dev))
                (out.loss / ACCUM).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 25 == 0:
                curve.append((step, val_loss()))
                print(name, curve[-1], flush=True)
        train_time = time.perf_counter() - t0
        opt_mib = sum(v.numel() * v.element_size() for st in opt.state.values()
                      for v in st.values() if isinstance(v, torch.Tensor)) / 1024 ** 2
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        p1 = pass_at_1()
        results[name] = dict(curve=curve, train_time_s=train_time, opt_state_mib=opt_mib,
                             peak_alloc_gib=peak, pass1=p1)
        print(name, results[name], flush=True)
        del opt

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
