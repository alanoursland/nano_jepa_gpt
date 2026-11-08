"""Small GPT (report 007): pre-LayerNorm decoder, learned positions, GELU MLP, tied embeddings.

Also the exact held-out scorer `stream_ce`, which every LM number in this repo goes through.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
                   for t in self.qkv(x).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, bias=False)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, bias=False)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model, bias=False)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):  # residual projections, GPT-2 scaling
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n - (self.pos.weight.numel() + self.tok.weight.numel() if non_embedding else 0)

    def forward(self, idx, return_hidden=False, embeds=None):
        """Logits; with return_hidden, also the final hidden states h (after ln_f, so logits = head(h)).
        embeds, if given, replaces the token embeddings of idx (same shape as self.tok(idx))."""
        T = idx.shape[1]
        x = (self.tok(idx) if embeds is None else embeds) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        h = self.ln_f(x)
        return (self.head(h), h) if return_hidden else self.head(h)

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, eot_id=None, generator=None):
        """Plain temperature sampling. Stops early once every row has emitted eot_id."""
        done = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        for _ in range(n_new):
            logits = self(idx[:, -self.cfg.block_size:])[:, -1].float()
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
            if eot_id is not None:
                done |= nxt[:, 0] == eot_id
                if done.all():
                    break
        return idx


def score_windows(n_targets, T, stride):
    """Windows (start, lo, hi) covering targets 1..n_targets exactly once.

    A window starting at s feeds tokens s..s+T-1 and predicts targets s+1..s+T; it scores
    targets lo..hi (inclusive). Every target outside the first window is scored with at
    least T - stride tokens of preceding context.
    """
    out, done, s = [], 0, 0
    while s + T <= n_targets:
        out.append((s, done + 1, s + T))
        done, s = s + T, s + stride
    if done < n_targets:
        s = max(0, n_targets - T)
        out.append((s, done + 1, n_targets))
    return out


@torch.no_grad()
def stream_ce(model, stream, device, T=None, stride=None, batch=32, n_targets=None, amp=True):
    """Exact mean CE (nats) over targets 1..n of a token stream (every token after the first)."""
    T = T or model.cfg.block_size
    stride = stride or T // 2
    n = min(len(stream) - 1, n_targets or len(stream) - 1)
    wins = score_windows(n, min(T, n), stride)
    total = 0.0
    model.eval()
    for a in range(0, len(wins), batch):
        chunk = wins[a:a + batch]
        Tw = min(T, n)
        idx = np.stack([np.arange(s, s + Tw + 1) for s, _, _ in chunk])
        tok = torch.from_numpy(stream[idx].astype(np.int64)).to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            logits = model(tok[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), tok[:, 1:], reduction="none")
        # position i of a window starting at s predicts target s + 1 + i
        pos = torch.arange(Tw, device=device)[None] + torch.tensor([s for s, _, _ in chunk], device=device)[:, None] + 1
        lo = torch.tensor([l for _, l, _ in chunk], device=device)[:, None]
        hi = torch.tensor([h for _, _, h in chunk], device=device)[:, None]
        total += nll[(pos >= lo) & (pos <= hi)].double().sum().item()
    model.train()
    return total / n
