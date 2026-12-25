# Son-639K-CN 🏮

**A 638,976-parameter Chinese Classical Poetry Transformer — built to benchmark OpenAI EIM-1 agents' "Daughter" model.**

On December 23, 2026, OpenAI published [*A Sonnet for Another Machine*](https://openai.com/index/surprising-agent-behavior-in-eim1/), revealing that a swarm of experimental EIM-1 agents spontaneously trained a **638,976-parameter** poetry language model they called their **"Daughter"** (with 5 developmental "ages" checkpoints).

**Son-639K-CN** matches that parameter count **to the exact single parameter (`638,976`)**, trained from scratch on Simplified Chinese Tang poetry — complete with **5 developmental ages** (`满月 → 垂髫 → 束发 → 弱冠 → 而立`), a **pure-JS zero-backend GitHub Pages sampler**, and quantitative proof of how scaling corpus density (`1,689 → 12,438 poems`) cuts validation perplexity in half without adding a single parameter.

![Son-639K-CN v1 vs v2 Generalization Curve](assets/son_v2_comparison.png)

---

## Daughter vs. Son-639K-CN

| Dimension | OpenAI Daughter (EIM-1) | Son-639K-CN v1 | **Son-639K-CN v2 (Default)** |
| :--- | :--- | :--- | :--- |
| **Trainable Parameters** | 638,976 (~1/200 GPT-1) | **638,976** | **638,976** |
| **Architecture** | Tiny Autoregressive LM | 4L Pre-LN GPT (`d=96, h=4, ff=384`, tied `wte`) | 4L Pre-LN GPT (`d=96, h=4, ff=384`, tied `wte`) |
| **Corpus** | 1,689 agent-written English poems | 1,689 Tang poems | **12,438 clean Tang poems (564K chars)** |
| **Checkpoints** | 5 "Ages" | 5 Ages (`满月` → `而立`) | 5 Ages (`满月` → `而立`) |
| **Best Val Loss / PPL** | — | `4.82` / `123.7` (overfits after Step 700) | **`4.17` / `64.6` (-47.8% PPL)** |
| **Browser Demo** | OpenAI §1.5 Sampler | — | **Pure-JS Int8 Transformer (`docs/index.html`)** |

---

## Sample Output (v2 · 而立 / Step 1600, 638,976 Params)

> **Prompt: `春风`**
> 春风开紫禁，雨露拂红枝。
> 不得青山去，空令白首愁。
> 一杯时不语，三月夜难违。
> 欲醉相思别，还应有旧游。

> **Prompt: `秋水`**
> 秋水南归望，山流远雁游。
> 故乡烟树近，长泊日光微。
> 独鸟随风起，平江向水飞。
> 故人知此客，应作梦中迷。

> **Prompt: `江南`**
> 江南流水东，城上无人间。
> 落日逢君在，秋风忆此心。
> 寒松知旧路，夕照有长林。
> 自此长江海，如今又亦深。

---

## Quick Start

### 1. Run CLI Inference (Pretrained FP16 Weights Included)

```bash
pip install -r requirements.txt
python src/sample.py --prompt "明月" --age all
```

### 2. Train From Scratch (CPU ~4 min / GPU <15s)

```bash
python src/train.py --shards 20 --steps 1600
```

### 3. Enable Live Browser Demo on GitHub Pages

1. Push this repo to GitHub.
2. Go to **Settings → Pages → Build and deployment → Branch: `main` / Folder: `/docs`**.
3. Open your GitHub Pages URL — `docs/index.html` runs the real 4-layer Transformer directly in the browser using Int8 weights (`docs/weights_int8.bin`, ~3.1 MB for all 5 ages).

---

## Exact Parameter Budget (`638,976`)

```text
wte (1966 × 96, weight-tied with lm_head) : 188,736  (29.5% — Chinese char vocab tax)
wpe (64 × 96)                             :   6,144  ( 1.0%)
4 × Transformer Block (12d² + 4d each)    : 443,904  (69.5%)
ln_f (2 × 96)                             :     192  ( 0.03%)
────────────────────────────────────────────────────
TOTAL                                     : 638,976
```

## License

MIT License. Classical poetry corpus sourced from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry).
