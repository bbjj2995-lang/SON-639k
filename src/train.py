#!/usr/bin/env python3
"""Train Son-639K-CN v3 (exact 638,976 params) on high-purity regulated Tang/Song poetry."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F

from model import DEFAULT_CONFIG, EXACT_PARAM_BUDGET, SonGPT
from prosody import build_clean_corpus_and_lexicon


def evaluate_val_loss(model: SonGPT, val_x: torch.Tensor, val_y: torch.Tensor, batch_size: int = 256) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(val_x), batch_size):
            bx = val_x[i : i + batch_size]
            by = val_y[i : i + batch_size]
            logits, _ = model(bx)
            mask = by != 0
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                continue
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                by.reshape(-1),
                ignore_index=0,
                reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_tokens += n_tok
    model.train()
    return total_loss / max(total_tokens, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="data")
    ap.add_argument("--cache", type=str, default="data/clean_v3_corpus.pt")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--out", type=str, default="checkpoints/son_639k_v2_5ages_fp16.pt")
    args = ap.parse_args()

    cfg = {
        **DEFAULT_CONFIG,
        "batch_size": args.batch_size,
        "max_steps": args.steps,
        "lr": args.lr,
        "min_lr": args.lr * 0.05,
        "weight_decay": 0.04,
        "seed": 2026,
    }
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cache_path = Path(args.cache)
    if cache_path.exists():
        print(f"Loading cached regulated corpus from {cache_path}...")
        with open(cache_path, "rb") as f:
            bundle = torch.load(f, map_location="cpu")
    else:
        print("Building regulated corpus & dual-rhyme lexicon...")
        bundle = build_clean_corpus_and_lexicon(Path(args.data_root), vocab_size=cfg["vocab_size"], seed=cfg["seed"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            torch.save(bundle, f)

    poems = bundle["poems"]
    itos, stoi = bundle["itos"], bundle["stoi"]
    free_theme_id = stoi["<自如>"]
    seq_len = cfg["block_size"] + 1  # 81

    xs, ys, weights = [], [], []
    for item in poems:
        form_id = stoi[item["form"]]
        theme_id = stoi[item["theme"]]
        body_ids = [stoi[c] for c in item["text"]] + [2]  # <EOS>=2
        full = ([1, form_id, theme_id] + body_ids)[:seq_len]
        pad_len = seq_len - len(full)
        full = full + [0] * pad_len

        x = full[:-1]
        y = full[1:]
        # 不在条件前缀 (form_id, theme_id) 上浪费损失梯度，100% 容量聚焦古诗正文
        y[0] = 0
        y[1] = 0
        xs.append(x)
        ys.append(y)
        weights.append(float(item.get("weight", 1)))

    all_x = torch.tensor(xs, dtype=torch.long)
    all_y = torch.tensor(ys, dtype=torch.long)
    all_w = torch.tensor(weights, dtype=torch.float32)

    n_train = int(0.95 * len(all_x))
    train_x, val_x = all_x[:n_train].to(device), all_x[n_train:].to(device)
    train_y, val_y = all_y[:n_train].to(device), all_y[n_train:].to(device)
    train_probs = (all_w[:n_train] / all_w[:n_train].sum()).to(device)

    model = SonGPT(cfg).to(device)
    n_params = model.count_parameters()
    assert n_params == EXACT_PARAM_BUDGET, f"Expected {EXACT_PARAM_BUDGET}, got {n_params}"
    print(f"Training Son-639K-CN v3 ({n_params:,} params) on {len(poems):,} regulated poems ({device})")

    # 区分 2D 矩阵权重与 1D RMSNorm 参数，仅对矩阵施加 weight_decay
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg["weight_decay"]},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
        betas=(0.9, 0.95),
    )

    age_steps = {
        max(1, int(args.steps * 0.025)): "Age 1 · 满月",
        max(2, int(args.steps * 0.085)): "Age 2 · 垂髫",
        max(3, int(args.steps * 0.230)): "Age 3 · 束发",
        max(4, int(args.steps * 0.550)): "Age 4 · 弱冠",
        args.steps: "Age 5 · 而立",
    }
    ages = {}
    history = []
    best_val = float("inf")
    best_state = None
    warmup = min(200, max(20, args.steps // 20))
    t0 = time.time()

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = cfg["lr"] * step / warmup
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr = cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        ix = torch.multinomial(train_probs, args.batch_size, replacement=True)
        bx = train_x[ix].clone()
        by = train_y[ix]

        # 20% Prefix Dropout: 随机将意象标签替换为 <自如>，支持无拘束自由起兴创作
        drop_mask = torch.rand(args.batch_size, device=device) < 0.20
        bx[drop_mask, 2] = free_theme_id

        _, loss = model(bx, by)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            val_loss = evaluate_val_loss(model, val_x, val_y)
            val_ppl = math.exp(min(val_loss, 15.0))
            tr_loss = float(loss.item())
            history.append({"step": step, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().half().clone() for k, v in model.state_dict().items()}
            print(
                f"Step {step:4d}/{args.steps} | train={tr_loss:.4f} | val={val_loss:.4f} (PPL {val_ppl:.1f}) | lr={lr:.5f} | {time.time()-t0:.1f}s"
            )

        if step in age_steps:
            state_to_save = (
                best_state
                if (step == args.steps and best_state is not None)
                else {k: v.detach().cpu().half().clone() for k, v in model.state_dict().items()}
            )
            ages[f"{age_steps[step]} (Step {step})"] = state_to_save

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "config": cfg,
        "n_params": EXACT_PARAM_BUDGET,
        "n_poems": len(poems),
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(best_val), 2),
        "history": history,
        "itos": itos,
        "stoi": stoi,
        "ps_mask": bundle["ps_mask"],
        "xy_mask": bundle["xy_mask"],
        "emb8_int8": bundle["emb8_int8"].tolist(),
        "ages": ages,
    }
    with open(out_path, "wb") as f:
        torch.save(ckpt_payload, f)
    print(f"Saved v3 checkpoint -> {out_path} (best val_loss={best_val:.4f}, PPL={math.exp(best_val):.2f})")


if __name__ == "__main__":
    main()
