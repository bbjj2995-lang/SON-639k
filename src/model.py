"""Son-639K-CN v3: 638,976-parameter Modern Causal Transformer (8L RoPE + RMSNorm + GQA + SwiGLU).

Exact parameter budget verification:
- wte (3055 x 64, weight-tied with lm_head) : 195,520
- 8 x Modern Block (55,424 each)            : 443,392
    - rms1 (64) + rms2 (64)                 :     128
    - GQA wq(4096)+wk(2048)+wv(2048)+wo(4096):  12,288
    - SwiGLU w_gate+w_up+w_down (3 x 14336) :  43,008
- rms_f (64)                                :      64
-----------------------------------------------------
TOTAL TRAINABLE PARAMETERS                  : 638,976 (Exact match to OpenAI Daughter)
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

EXACT_PARAM_BUDGET = 638_976

DEFAULT_CONFIG = {
    "arch": "son_v3_rope_gqa_swiglu",
    "vocab_size": 3055,
    "block_size": 80,
    "d_model": 64,
    "n_layers": 8,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 224,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "dropout": 0.04,
}


class RMSNorm(nn.Module):
    """均方根层归一化（省去偏置参数，提升深层小模型训练稳定性）。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0, device=None):
    """预计算旋转位置编码（RoPE）余弦与正弦表（零可训练参数）。"""
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)  # (T, half)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 (B, H, T, D) 张量施加旋转位置编码（偶奇交错配对，便于前端 JS 极简对齐）。"""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalGQA(nn.Module):
    """分组查询因果自注意力（4 Query Heads / 2 KV Heads，KV-Cache 减半）。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, block_size: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.wo(y))


class SwiGLU(nn.Module):
    """SwiGLU 门控前馈网络（silu(gate(x)) * up(x)）。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        block_size: int,
        dropout: float,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.rms1 = RMSNorm(d_model, eps=norm_eps)
        self.attn = CausalGQA(d_model, n_heads, n_kv_heads, block_size, dropout)
        self.rms2 = RMSNorm(d_model, eps=norm_eps)
        self.mlp = SwiGLU(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.rms1(x), cos, sin)
        x = x + self.mlp(self.rms2(x))
        return x


class SonGPT(nn.Module):
    def __init__(self, cfg: Optional[dict] = None):
        super().__init__()
        self.cfg = {**DEFAULT_CONFIG, **(cfg or {})}
        d_model = self.cfg["d_model"]
        n_layers = self.cfg["n_layers"]
        n_heads = self.cfg["n_heads"]
        n_kv_heads = self.cfg.get("n_kv_heads", 2)
        d_ff = self.cfg["d_ff"]
        block_size = self.cfg["block_size"]
        dropout = self.cfg.get("dropout", 0.0)
        norm_eps = self.cfg.get("norm_eps", 1e-5)

        self.wte = nn.Embedding(self.cfg["vocab_size"], d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(d_model, n_heads, n_kv_heads, d_ff, block_size, dropout, norm_eps)
                for _ in range(n_layers)
            ]
        )
        self.rms_f = RMSNorm(d_model, eps=norm_eps)
        self.lm_head = nn.Linear(d_model, self.cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.wte.weight

        cos, sin = precompute_rope_cache(
            block_size * 2,
            d_model // n_heads,
            theta=self.cfg.get("rope_theta", 10000.0),
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # 深层残差分支按 1/sqrt(2*n_layers) 缩放输出投影初始化，加速收敛
        proj_std = 0.02 / math.sqrt(2 * n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=proj_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=proj_std)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        x = self.drop(self.wte(idx))
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.rms_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=0,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 72,
        temperature: float = 0.78,
        top_k: int = 32,
        top_p: float = 0.90,
        rep_penalty: float = 1.22,
        punct_ids: Optional[set] = None,
        eos_id: int = 2,
        logit_processor: Optional[Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """支持批量 (B >= 1) 自回归生成与外部格律状态机 logit_processor 回调。"""
        self.eval()
        block_size = self.cfg["block_size"]
        punct_ids = punct_ids or set()
        B = idx.size(0)
        finished = torch.zeros(B, dtype=torch.bool, device=idx.device)

        for step in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if rep_penalty > 1.0:
                for b in range(B):
                    if finished[b]:
                        continue
                    for tok_id in set(idx[b].tolist()):
                        if tok_id < 17 or tok_id in punct_ids:
                            continue
                        logits[b, tok_id] = (
                            logits[b, tok_id] / rep_penalty
                            if logits[b, tok_id] > 0
                            else logits[b, tok_id] * rep_penalty
                        )

            # 屏蔽特殊控制符号 <PAD>, <BOS>, <UNK> 及标签位 (4..16)
            logits[:, 0] = float("-inf")
            logits[:, 1] = float("-inf")
            logits[:, 3:17] = float("-inf")

            if logit_processor is not None:
                logits = logit_processor(step, idx, logits)

            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs_sorted = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(probs_sorted, dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                for b in range(B):
                    logits[b, sorted_idx[b, remove[b]]] = float("-inf")

            # 兜底防止极端掩码导致全 -inf
            all_inf = torch.isinf(logits).all(dim=-1)
            if all_inf.any():
                for b in torch.nonzero(all_inf, as_tuple=False).flatten().tolist():
                    logits[b, eos_id] = 0.0

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, eos_id), next_id)
            idx = torch.cat((idx, next_id), dim=1)
            finished |= next_id.squeeze(1) == eos_id
            if finished.all():
                break
        return idx
