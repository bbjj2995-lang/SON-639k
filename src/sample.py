#!/usr/bin/env python3
"""CLI poetry sampler for Son-639K-CN v3 with Pingshui/Xinyun meter FSM & Best-of-N reranking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from model import SonGPT
from prosody import TOKEN_TO_FORM, ProsodyEngine, build_oov_proxy_table, classify_theme


def decode_body(ids: list[int], itos: list[str], prefix_len: int = 3, raw_overrides: list[str] | None = None) -> str:
    out = []
    char_idx = 0
    for tid in ids[prefix_len:]:
        if tid == 2:
            break
        if tid < 17:
            continue
        tok = itos[tid]
        if not tok.startswith("<"):
            if tok not in ("，", "。", "\n"):
                if raw_overrides and char_idx < len(raw_overrides):
                    out.append(raw_overrides[char_idx])
                else:
                    out.append(tok)
                char_idx += 1
            else:
                out.append(tok)
    return "".join(out)


def format_zhupi(poem: str, engine: ProsodyEngine, scheme: str = "pingshui") -> str:
    """生成古籍风格的平仄朱批行（○平 ●仄 ◐通 ◎入韵）。"""
    tb = getattr(engine, f"_{scheme}")
    lines = [ln.strip() for ln in poem.strip().split("\n") if ln.strip()]
    annotated = []
    for li, ln in enumerate(lines):
        marks = []
        # 每行形如 "XXXXX，YYYYY。"
        parts = ln[:-1].split("，") if ln.endswith("。") and "，" in ln else [ln]
        for pi, part in enumerate(parts):
            clause_idx = li * 2 + pi
            c_marks = []
            for ci, ch in enumerate(part):
                tid = engine.stoi.get(ch, 0)
                is_even = bool(tb["even_ok"][tid])
                is_obl = bool(tb["oblique_ok"][tid])
                if ci == len(part) - 1 and (clause_idx % 2 == 1 or (clause_idx == 0 and is_even and not is_obl)):
                    c_marks.append("◎")
                elif is_even and not is_obl:
                    c_marks.append("○")
                elif is_obl and not is_even:
                    c_marks.append("●")
                else:
                    c_marks.append("◐")
            marks.append("".join(c_marks))
        annotated.append(f"{ln}\n  [朱批] {'，'.join(marks)}。")
    return "\n".join(annotated)


def main():
    ap = argparse.ArgumentParser(description="Sample regulated Chinese poetry from Son-639K-CN v3.")
    ap.add_argument("--prompt", type=str, default="春风", help="起兴词或完整首句（如：春风、寒江雪、孤舟宿寒江）")
    ap.add_argument("--form", type=str, default="七绝", choices=["五绝", "七绝", "五律", "七律"])
    ap.add_argument("--theme", type=str, default="auto", help="auto 或 山水/边塞/思乡/送别/春景/秋思/怀古/闲适/自如")
    ap.add_argument("--scheme", type=str, default="pingshui", choices=["pingshui", "xinyun"])
    ap.add_argument("--candidates", type=int, default=12, help="Best-of-N 意象重排候选数")
    ap.add_argument("--age", type=str, default="5", help="Age index (1-5) or 'all'")
    ap.add_argument("--temp", type=float, default=0.68)
    ap.add_argument("--annotate", action="store_true", default=True, help="打印平仄与韵部朱批")
    ap.add_argument("--no-meter", action="store_true", help="关闭格律状态机（仅测试裸模型）")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/son_639k_v2_5ages_fp16.pt")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    with open(Path(args.checkpoint), "rb") as f:
        ckpt = torch.load(f, map_location="cpu")

    cfg, itos, stoi = ckpt["config"], ckpt["itos"], ckpt["stoi"]
    punct_ids = {stoi[c] for c in ["，", "。", "\n"] if c in stoi}
    engine = ProsodyEngine(
        itos=itos,
        ps_mask=ckpt["ps_mask"],
        xy_mask=ckpt["xy_mask"],
        emb8_int8=np.asarray(ckpt["emb8_int8"], dtype=np.int8),
    )

    clean_prompt = "".join(c for c in args.prompt.strip() if c not in "，。\n ")
    form_name = args.form
    # 若用户输入了完整 5 字或 7 字首句，自动匹配五言或七言
    if len(clean_prompt) == 5 and form_name in ("七绝", "七律"):
        form_name = "五绝" if "绝" in form_name else "五律"
    elif len(clean_prompt) == 7 and form_name in ("五绝", "五律"):
        form_name = "七绝" if "绝" in form_name else "七律"

    form_tok = f"<{form_name}>"
    n_lines, line_len = TOKEN_TO_FORM[form_tok]
    if args.theme == "auto":
        theme_tok = classify_theme(clean_prompt, clean_prompt) if clean_prompt else "<山水>"
    else:
        theme_tok = f"<{args.theme.strip('<>')}>"
        if theme_tok not in stoi:
            theme_tok = "<自如>"

    pingshui_path = Path("data/anthologies/Pingshui_Rhyme.json")
    oov_map = {}
    if pingshui_path.exists():
        ochars, oprox = build_oov_proxy_table(itos, ckpt["ps_mask"], pingshui_path)
        oov_map = {ch: pr for ch, pr in zip(ochars, oprox)}

    prefix_ids = [1, stoi[form_tok], stoi[theme_tok]]
    raw_overrides = list(clean_prompt[:line_len])
    prompt_ids = [
        stoi[c] if (c in stoi and stoi[c] >= 20) else oov_map.get(c, stoi.get("君", 33))
        for c in raw_overrides
    ]
    if len(prompt_ids) == line_len:
        prompt_ids.append(stoi["，"])

    model = SonGPT(cfg)
    age_items = list(ckpt["ages"].items())
    if args.age != "all":
        sel_idx = max(0, min(len(age_items) - 1, int(args.age) - 1))
        selected = [(sel_idx, age_items[sel_idx][0], age_items[sel_idx][1])]
    else:
        selected = [(i, name, st) for i, (name, st) in enumerate(age_items)]

    scheme_cn = "平水韵" if args.scheme == "pingshui" else "中华新韵"
    print(
        f"Son-639K-CN v3 ({ckpt['n_params']:,} params) | 体裁:{form_name} | 意象:{theme_tok} | 韵书:{scheme_cn} | 起兴:「{clean_prompt}」\n"
    )

    for age_idx, age_name, state in selected:
        torch.manual_seed(args.seed + age_idx * 17)
        model.load_state_dict({k: v.float() for k, v in state.items()})

        # 当展示五境成长全貌 (--age all) 时，满月/垂髫保留童蒙原生输出以展现真实习得轨迹，弱冠/而立开启严整格律
        use_meter = (not args.no_meter) and (args.age != "all" or age_idx >= 2)
        n_cand = args.candidates if (use_meter and age_idx >= 3) else 1

        init_seq = prefix_ids + prompt_ids
        batch_in = torch.tensor([init_seq] * n_cand, dtype=torch.long)

        if use_meter:
            proc, total_slots = engine.make_batch_processor(
                n_lines=n_lines,
                line_len=line_len,
                prefix_len=len(prefix_ids),
                scheme=args.scheme,
            )
            rem_steps = max(1, total_slots - len(prompt_ids))
            out = model.generate(
                batch_in,
                max_new_tokens=rem_steps,
                temperature=args.temp,
                top_k=20,
                top_p=0.86,
                rep_penalty=1.22,
                punct_ids=punct_ids,
                logit_processor=proc,
            )
            # 计算每首候选诗在模型下的真实整篇句法平均对数似然 (avg_log_prob)
            with torch.no_grad():
                full_logits, _ = model(out[:, :-1])
                log_p = torch.log_softmax(full_logits, dim=-1)
                tgt = out[:, 1:]
                tok_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                # 仅统计正文区间 (跳过前缀与 PAD/EOS)
                prefix_offset = len(prefix_ids) - 1
                avg_lps = []
                for b in range(out.size(0)):
                    valid_lps = [
                        float(tok_lp[b, t].item())
                        for t in range(prefix_offset, tgt.size(1))
                        if int(tgt[b, t].item()) >= 20
                    ]
                    avg_lps.append(sum(valid_lps) / max(len(valid_lps), 1))

            poems = [decode_body(row.tolist(), itos, prefix_len=len(prefix_ids), raw_overrides=raw_overrides) for row in out]
            ranked = engine.score_and_rerank(poems, log_probs=avg_lps, scheme=args.scheme)
            best = ranked[0] if ranked else {"poem": poems[0], "rhyme": "-", "coherence": 0, "antithesis": 0}
            print(f"── {age_name} · [{best['rhyme']}] (意象连贯 {best['coherence']} | 对仗 {best['antithesis']}) ──")
            print(format_zhupi(best["poem"], engine, args.scheme) if args.annotate else best["poem"])
        else:
            out = model.generate(
                batch_in,
                max_new_tokens=68,
                temperature=args.temp,
                top_k=32,
                top_p=0.90,
                rep_penalty=1.18,
                punct_ids=punct_ids,
            )
            poem = decode_body(out[0].tolist(), itos, prefix_len=len(prefix_ids), raw_overrides=raw_overrides)
            print(f"── {age_name} · [童蒙原生习作] ──")
            print(poem)
        print()


if __name__ == "__main__":
    main()
