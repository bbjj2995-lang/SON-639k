"""Son-639K-CN: 638,976-parameter Causal Transformer (exact match to OpenAI Daughter)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CONFIG = {
    "vocab_size": 1966,
    "block_size": 64,
    "d_model": 96,
    "n_layers": 4,
    "n_heads": 4,
    "d_ff": 384,
    "dropout": 0.05,
}


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SonGPT(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        self.cfg = cfg or DEFAULT_CONFIG
        self.wte = nn.Embedding(self.cfg["vocab_size"], self.cfg["d_model"])
        self.wpe = nn.Embedding(self.cfg["block_size"], self.cfg["d_model"])
        self.drop = nn.Dropout(self.cfg.get("dropout", 0.0))
        self.blocks = nn.ModuleList(
            [
                Block(
                    self.cfg["d_model"],
                    self.cfg["n_heads"],
                    self.cfg["d_ff"],
                    self.cfg["block_size"],
                    self.cfg.get("dropout", 0.0),
                )
                for _ in range(self.cfg["n_layers"])
            ]
        )
        self.ln_f = nn.LayerNorm(self.cfg["d_model"])
        self.lm_head = nn.Linear(self.cfg["d_model"], self.cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=0)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.78,
        top_k: int = 30,
        top_p: float = 0.90,
        rep_penalty: float = 1.18,
        punct_ids: set[int] | None = None,
        eos_id: int = 2,
    ) -> torch.Tensor:
        self.eval()
        block_size = self.cfg["block_size"]
        punct_ids = punct_ids or set()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if rep_penalty > 1.0:
                for tok_id in set(idx[0].tolist()):
                    if tok_id in (0, 1, 2, 3) or tok_id in punct_ids:
                        continue
                    logits[0, tok_id] = (
                        logits[0, tok_id] / rep_penalty
                        if logits[0, tok_id] > 0
                        else logits[0, tok_id] * rep_penalty
                    )
            logits[:, 0] = float("-inf")
            logits[:, 3] = float("-inf")
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                logits[0, sorted_idx[0, remove[0]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if next_id.item() == eos_id:
                break
        return idx
