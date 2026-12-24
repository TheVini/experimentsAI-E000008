import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DyT(nn.Module):
    """Dynamic Tanh (Zhu et al. 2025): gamma * tanh(alpha * x) + beta, alpha a learnable scalar (init 0.5)."""

    def __init__(self, d, alpha0=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return self.gamma * torch.tanh(self.alpha * x) + self.beta


def make_norm(kind, d, extra=None):
    extra = extra or {}
    if kind == "ln":
        return nn.LayerNorm(d)
    if kind == "dyt":
        return DyT(d, extra.get("alpha0", 0.5))
    return nn.Identity()          # rezero, scaled_res: no normalization at all


class Block(nn.Module):
    def __init__(self, d, heads, drop, kind, layers, extra=None):
        super().__init__()
        extra = extra or {}
        self.h = heads
        self.ln1, self.ln2 = make_norm(kind, d, extra), make_norm(kind, d, extra)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(drop)
        if kind == "rezero":                                   # learnable residual gates initialised to 0 (Bachlechner et al. 2020)
            g0 = extra.get("gate0", 0.0)          # r2: tuned initial value of the gates (v1: 0)
            self.g1, self.g2 = nn.Parameter(torch.tensor(float(g0))), nn.Parameter(torch.tensor(float(g0)))
        elif kind == "scaled_res":                             # fixed residual scale 1/sqrt(2 * layers)
            self.g1 = self.g2 = extra.get("scale", 1.0 / math.sqrt(2 * layers))   # r2: tuned constant (v1: 1/sqrt(2 * layers))
        else:
            self.g1 = self.g2 = 1.0

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.g1 * self.drop(self.proj(a))
        return x + self.g2 * self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    """Same GPT as E000005 (4 layers, d = 128, 4 heads, context 128, ~0.84M parameters); only the normalization differs."""

    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=128, drop=0.1, norm="ln", extra=None):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop, norm, layers, extra) for _ in range(layers))
        self.lnf = make_norm(norm, d, extra)
        self.head = nn.Linear(d, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))
