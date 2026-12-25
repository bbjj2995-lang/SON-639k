#!/usr/bin/env python3
"""Export Son-639K-CN FP16 checkpoint to per-age Int8 binaries (age_1.bin..age_5.bin) + docs/meta.json."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from prosody import CLICHE_BIGRAMS, PINGSHUI_EVEN_NAMES, XINYUN_NAMES, build_oov_proxy_table


def quantize_int8_symmetric(tensor: torch.Tensor):
    arr = tensor.detach().cpu().float().numpy()
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1e-8
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser(description="Export Son-639K-CN checkpoint to Web Int8 shards.")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/son_639k_v2_5ages_fp16.pt")
    ap.add_argument("--out-dir", type=str, default="docs")
    ap.add_argument("--remove-legacy", action="store_true", default=True)
    args = ap.parse_args()

    with open(Path(args.checkpoint), "rb") as f:
        ckpt = torch.load(f, map_location="cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ages_meta = []
    age_items = list(ckpt["ages"].items())

    for idx, (age_name, state_dict) in enumerate(age_items, start=1):
        shard_name = f"age_{idx}.bin"
        shard_chunks = []
        tensors_meta = {}
        offset = 0

        for k, v in state_dict.items():
            if k.endswith(".mask") or k == "lm_head.weight" or k.startswith("rope_"):
                continue
            q, scale = quantize_int8_symmetric(v)
            raw_bytes = q.tobytes()
            length = int(q.size)
            tensors_meta[k] = {
                "shape": list(v.shape),
                "offset": offset,
                "length": length,
                "scale": round(scale, 10),
            }
            shard_chunks.append(raw_bytes)
            offset += length

        shard_bytes = b"".join(shard_chunks)
        assert offset == ckpt["n_params"], f"Shard {shard_name} byte size {offset} != {ckpt['n_params']}"
        (out_dir / shard_name).write_bytes(shard_bytes)
        print(f"Exported {shard_name}: {len(shard_bytes):,} bytes ({len(shard_bytes)/1024:.1f} KB) | {age_name}")

        ages_meta.append(
            {
                "name": age_name,
                "file": shard_name,
                "byte_length": len(shard_bytes),
                "tensors": tensors_meta,
            }
        )

    emb8_arr = np.asarray(ckpt.get("emb8_int8", []), dtype=np.int8)
    emb8_b64 = base64.b64encode(emb8_arr.tobytes()).decode("ascii") if emb8_arr.size > 0 else ""

    pingshui_path = Path("data/anthologies/Pingshui_Rhyme.json")
    oov_chars, oov_proxies = ("", [])
    if pingshui_path.exists():
        oov_chars, oov_proxies = build_oov_proxy_table(ckpt["itos"], ckpt.get("ps_mask", []), pingshui_path)
    oov_proxy_b64 = base64.b64encode(np.asarray(oov_proxies, dtype="<u2").tobytes()).decode("ascii") if oov_proxies else ""

    meta = {
        "config": ckpt["config"],
        "n_params": ckpt["n_params"],
        "n_poems": ckpt.get("n_poems", 0),
        "best_val_loss": ckpt.get("best_val_loss", None),
        "best_val_ppl": ckpt.get("best_val_ppl", None),
        "itos": ckpt["itos"],
        "prosody": {
            "ps_mask": ckpt.get("ps_mask", []),
            "xy_mask": ckpt.get("xy_mask", []),
            "pingshui_names": PINGSHUI_EVEN_NAMES,
            "xinyun_names": XINYUN_NAMES,
            "cliche_bigrams": CLICHE_BIGRAMS,
            "emb8_b64": emb8_b64,
            "oov_chars": oov_chars,
            "oov_proxy_b64": oov_proxy_b64,
        },
        "ages": ages_meta,
    }

    meta_path = out_dir / "meta.json"
    meta_text = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    meta_path.write_text(meta_text, encoding="utf-8")
    print(f"Exported {meta_path}: {len(meta_text.encode('utf-8'))/1024:.1f} KB")

    legacy_bin = out_dir / "weights_int8.bin"
    if args.remove_legacy and legacy_bin.exists():
        legacy_bin.unlink()
        print("Removed legacy monolithic docs/weights_int8.bin (replaced by 5 lazy-loaded age_*.bin shards).")


if __name__ == "__main__":
    main()
