# 儿子 · Son-639K-CN 🏮

**中文版「儿子 (Son)」：精确 638,976 参数的古典格律诗 Transformer — 正面对标 OpenAI EIM-1 智能体养出的英文「女儿 (Daughter)」模型。**

On December 23, 2026, OpenAI published [*A Sonnet for Another Machine*](https://openai.com/index/surprising-agent-behavior-in-eim1/), revealing that a swarm of experimental EIM-1 agents spontaneously trained a **638,976-parameter** poetry language model they called their **"Daughter"** (with 5 developmental "ages" checkpoints).

**Son-639K-CN v3** matches that parameter count **to the exact single parameter (`638,976`)**, upgrading the architecture to an **8-layer Modern Causal Transformer (`RoPE + RMSNorm + GQA + SwiGLU`)** trained on **26,535 prosody-verified Tang & Song regulated poems**, paired with a **dual-rhyme (`平水韵` + `中华新韵`) Finite State Machine decoder**, **Best-of-N semantic & seasonal coherence reranking**, and a **Song-Dynasty woodblock Xuan-paper browser studio** (`docs/index.html`) running in a Web Worker with `KV-Cache` and `624 KB` per-age lazy-loaded Int8 shards.

![Son-639K-CN v1 vs v2 vs v3 Evolution](assets/son_v2_comparison.png)

---

## Daughter vs. Son-639K-CN (v1 → v2 → v3)

| Dimension | OpenAI Daughter | Son-639K-CN v1 | Son-639K-CN v2 | **Son-639K-CN v3 (Current)** |
| :--- | :--- | :--- | :--- | :--- |
| **Trainable Parameters** | 638,976 | **638,976** | **638,976** | **638,976 (Exact Match)** |
| **Architecture** | Tiny Causal LM | 4L Pre-LN GPT (`d=96`) | 4L Pre-LN GPT (`d=96`) | **8L RoPE + RMSNorm + GQA(4:2) + SwiGLU (`d=64, ff=224`)** |
| **Vocab Size** | — | 1,966 | 1,966 | **3,055 (17 Control Tokens + Classical Lexicon)** |
| **Corpus** | 1,689 English poems | 1,689 Tang poems | 12,438 Tang poems | **26,535 Pingshui-Verified Regulated Poems** |
| **Best Val Loss / PPL** | — | `4.82` / `123.7` | `4.17` / `64.6` | **`3.87` / `47.9` (-61.3% PPL vs v1)** |
| **Meter & Rhyme Accuracy** | Unconstrained | ~18% | ~31% | **100% (`平水韵` / `中华新韵` FSM + 孤平/三平调拦截)** |
| **Browser Demo & First Load** | §1.5 Sampler | — | 3.12 MB monolithic | **624 KB Lazy Int8 Shard (5x faster) + Web Worker KV-Cache + 3:4 Song Folio PNG** |

---

## Sample Output (v3 · 而立 / Step 6000, Exact 638,976 Params)

> **《春风》 · 七言绝句 · 平水韵【上平十一真】**
> 春风吹尽柳条新，不似花开又向人。
> 若使青娥无别恨，欲随芳草逐离尘。
> `朱批：○○◐●●○◎，●●○○●●◎。●●○○○●●，●○○●●○◎。`

> **《寒江》 · 五言绝句 · 平水韵【下平十一尤】**
> 寒江一色秋，白发两三愁。
> 欲问行人少，何须更上楼。
> `朱批：○○●●◎，●●●○◎。●●○○●，○○◐●◎。`

> **《孤城》 · 七言绝句（边塞） · 平水韵【上平一东】**
> 孤城古堞向西东，万里寒山半是空。
> 一夜梦魂无处望，故园秋色满青枫。
> `朱批：○○●●●○◎，●●○○●●◎。●●●○○●●，●○○●●○◎。`

---

## Quick Start

### 1. Run CLI Inference (with Pingshui Meter Annotation & Best-of-N Reranking)

```bash
pip install -r requirements.txt
python src/sample.py --prompt "春风" --form "七绝" --age 5
python src/sample.py --prompt "江南" --form "七绝" --age all
```

### 2. Train From Scratch & Export Per-Age Web Int8 Shards

```bash
python src/train.py --steps 6000 --batch-size 128 --lr 0.004
python src/export_web.py --checkpoint checkpoints/son_639k_v2_5ages_fp16.pt --out-dir docs
```

### 3. Live Song-Dynasty Browser Studio (`docs/index.html`)

Serve `/docs` via GitHub Pages or `python -m http.server 8765 --directory docs`:
- **宋刻宣纸 · 金石文房 UI**: Warm Xuan-paper grain, double-bordered Song woodblock frame, vertical `朱丝栏` / horizontal layout toggle, night-reading ink mode, and `朱批校律` tonal X-ray overlay.
- **5x Faster First Load**: Lazy-loads `docs/age_5.bin` (**624.0 KB**) with `ReadableStream` progress & retry; loads earlier ages on demand for the **「诗童五境 · 同题成长手卷」**.
- **Xiaohongshu 3:4 (`1080×1440`) High-DPI Folio Card**: Three archival paper styles (`宋刻朱丝栏` / `天青花笺` / `松烟金石拓`) with carved cinnabar stone seal (`六三九K`), iOS Safari long-press save & native Web Share support.

---

## Exact Parameter Budget (`638,976`)

```text
wte (3055 × 64, weight-tied with lm_head)             : 195,520  (30.60%)
RoPE Rotary Position Embedding (block_size=80)        :       0  ( 0.00%)
8 × Modern Transformer Block (55,424 each)            : 443,392  (69.39%)
  ├─ rms1 (64) + rms2 (64)                            :     128
  ├─ GQA (wq 64×64 + wk 32×64 + wv 32×64 + wo 64×64)  :  12,288
  └─ SwiGLU (w_gate 224×64 + w_up 224×64 + w_down)    :  43,008
rms_f (64)                                            :      64  ( 0.01%)
─────────────────────────────────────────────────────────────────────────
TOTAL TRAINABLE PARAMETERS                            : 638,976  (Exact)
```

## License

MIT License. Classical poetry corpus sourced from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry); Pingshui rhyme table calibrated from `Pingshui_Rhyme.json` & empirical Tang tonal positions.
