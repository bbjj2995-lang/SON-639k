#!/usr/bin/env python3
"""CLI poetry sampler for Son-639K-CN across all 5 developmental ages."""

import argparse
from pathlib import Path
import torch
from model import SonGPT


def decode_ids(ids: list[int], itos: list[str]) -> str:
    out = []
    for i in ids:
        if i == 2:
            break
        if i in (0, 1):
            continue
        tok = itos[i]
        if not tok.startswith("<"):
            out.append(tok)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description="Sample Chinese poetry from Son-639K-CN.")
    ap.add_argument("--prompt", type=str, default="春风", help="Opening characters (e.g. 春风, 明月, 长安)")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/son_639k_v2_5ages_fp16.pt")
    ap.add_argument("--age", type=str, default="all", help="Age index (1-5) or 'all'")
    ap.add_argument("--temp", type=float, default=0.78)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    cfg, itos, stoi = ckpt["config"], ckpt["itos"], ckpt["stoi"]
    punct_ids = {stoi[c] for c in ["，", "。", "\n"] if c in stoi}

    model = SonGPT(cfg)
    age_items = list(ckpt["ages"].items())
    if args.age != "all":
        idx = max(0, min(len(age_items) - 1, int(args.age) - 1))
        age_items = [age_items[idx]]

    print(f"Son-639K-CN ({ckpt['n_params']:,} params) | Prompt: 「{args.prompt}」\n")
    for age_name, state in age_items:
        torch.manual_seed(args.seed)
        model.load_state_dict({k: v.float() for k, v in state.items()})
        ids = torch.tensor([[1] + [stoi.get(c, 3) for c in args.prompt]], dtype=torch.long)
        out = model.generate(ids, max_new_tokens=50, temperature=args.temp, top_k=30, top_p=0.90, rep_penalty=1.18, punct_ids=punct_ids)
        poem = decode_ids(out[0].tolist(), itos)
        print(f"── {age_name} ──")
        print(poem)
        print()


if __name__ == "__main__":
    main()
