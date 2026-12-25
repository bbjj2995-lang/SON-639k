#!/usr/bin/env python3
"""Train Son-639K-CN (638,976 params) from scratch on Tang poetry."""

import argparse
import json
import math
import os
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

import torch
import zhconv
from model import SonGPT

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


def download_shards(data_dir: Path, n_shards: int = 20):
    data_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97"
    for i in range(0, n_shards * 1000, 1000):
        target = data_dir / f"poet.tang.{i}.json"
        if not target.exists():
            url = f"{base_url}/poet.tang.{i}.json"
            print(f"Downloading {target.name}...")
            urllib.request.urlretrieve(url, target)


def load_poems(data_dir: Path, seed: int = 2026) -> list[str]:
    poems, seen = [], set()
    for p in sorted(data_dir.glob("poet.tang.*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for item in data:
            paras = item.get("paragraphs", [])
            if not (2 <= len(paras) <= 4):
                continue
            lens = {len(line.strip()) for line in paras}
            if len(lens) != 1 or next(iter(lens)) not in (12, 16):
                continue
            text = "\n".join(line.strip() for line in paras)
            if any(b in text for b in ["□", "（", "）", "(", ")", "《", "》", " ", "、", "？", "！"]):
                continue
            simp = zhconv.convert(text, "zh-cn")
            if simp not in seen:
                seen.add(simp)
                poems.append(simp)
    random.Random(seed).shuffle(poems)
    return poems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/tang_shards")
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--out", type=str, default="checkpoints/son_639k_v2_5ages_fp16.pt")
    args = ap.parse_args()

    cfg = {
        "vocab_size": 1966,
        "block_size": 64,
        "d_model": 96,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 384,
        "dropout": 0.05,
        "batch_size": args.batch_size,
        "max_steps": args.steps,
        "lr": args.lr,
        "min_lr": args.lr * 0.1,
        "weight_decay": 0.03,
        "seed": 2026,
    }
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(args.data_dir)
    download_shards(data_dir, args.shards)
    poems = load_poems(data_dir, cfg["seed"])

    counter = Counter()
    for p in poems:
        counter.update(p)
    itos = SPECIAL_TOKENS + [c for c, _ in counter.most_common(cfg["vocab_size"] - 4)]
    while len(itos) < cfg["vocab_size"]:
        itos.append(f"<EXTRA_{len(itos)}>")
    stoi = {c: i for i, c in enumerate(itos)}

    def encode(poem: str):
        ids = ([1] + [stoi.get(c, 3) for c in poem] + [2])[: cfg["block_size"] + 1]
        return ids + [0] * (cfg["block_size"] + 1 - len(ids))

    encoded = torch.tensor([encode(p) for p in poems], dtype=torch.long)
    n_train = int(0.95 * len(encoded))
    train_data, val_data = encoded[:n_train], encoded[n_train:]

    model = SonGPT(cfg).to(device)
    assert model.count_parameters() == 638976
    print(f"Training Son-639K-CN ({model.count_parameters():,} params) on {len(poems):,} poems ({device})")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    age_steps = {
        int(args.steps * 0.0625): "Age 1 · 满月",
        int(args.steps * 0.22): "Age 2 · 垂髫",
        int(args.steps * 0.44): "Age 3 · 束发",
        int(args.steps * 0.72): "Age 4 · 弱冠",
        args.steps: "Age 5 · 而立",
    }
    ages = {}
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr = cfg["lr"] * step / 80 if step <= 80 else cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (
            1 + math.cos(math.pi * (step - 80) / max(args.steps - 80, 1))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        ix = torch.randint(0, len(train_data), (args.batch_size,))
        batch = train_data[ix].to(device)
        _, loss = model(batch[:, :-1], batch[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            print(f"Step {step:4d}/{args.steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s")
        if step in age_steps:
            ages[f"{age_steps[step]} (Step {step})"] = {k: v.cpu().half().clone() for k, v in model.state_dict().items()}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "n_params": 638976, "n_poems": len(poems), "itos": itos, "stoi": stoi, "ages": ages}, out_path)
    print(f"Saved checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
