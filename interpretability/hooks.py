"""Instrumented forward pass for gpt.GPT (plan, Phase 0 "Instrumentation"; report 009).

`run(model, idx, cache=..., patch=...)` recomputes the model's forward pass with attention
written out explicitly, so every intermediate can be read or replaced. It must agree with
`model(idx)` (tested), and it never changes weights.

Sites, for block l = 0..n_layer-1 (probes.py's "layer L" is the residual after block L-1,
i.e. f"L{L-1}.resid_post"; layer 0 there is "embed"):
  embed                      token + position embedding (= L0.resid_pre)       (B, T, C)
  L{l}.resid_pre             block input                                       (B, T, C)
  L{l}.attn.q / .k / .v      per head, after the qkv projection                (B, H, T, dh)
  L{l}.attn.pattern          softmax attention weights, causal                 (B, H, T, T)
  L{l}.attn.head_out         per-head output before the output projection      (B, T, H, dh)
  L{l}.attn_out              attention output after the projection             (B, T, C)
  L{l}.resid_mid             resid_pre + attn_out                              (B, T, C)
  L{l}.mlp.act               GELU activations                                  (B, T, 4C)
  L{l}.mlp_out               MLP output                                        (B, T, C)
  L{l}.resid_post            resid_mid + mlp_out                               (B, T, C)
  ln_final                   final LayerNorm output                            (B, T, C)
A patch is a function tensor -> tensor applied where the site is computed; everything
downstream sees the patched value. Cached values are the (possibly patched) values.
"""
import math

import torch
import torch.nn.functional as F


def sites(model):
    names = ["embed"]
    for l in range(model.cfg.n_layer):
        names += [f"L{l}.{s}" for s in ["resid_pre", "attn.q", "attn.k", "attn.v", "attn.pattern", "attn.head_out",
                                         "attn_out", "resid_mid", "mlp.act", "mlp_out", "resid_post"]]
    return names + ["ln_final"]


@torch.no_grad()
def run(model, idx, cache=(), patch=None):
    """Logits (B, T, V) and {site: tensor} for the sites in `cache` ("all" for every site)."""
    patch = patch or {}
    want = set(sites(model)) if cache == "all" else set(cache)
    unknown = (want | set(patch)) - set(sites(model))
    assert not unknown, f"unknown sites {unknown}"
    store = {}

    def at(name, x):
        if name in patch:
            x = patch[name](x)
        if name in want:
            store[name] = x
        return x

    B, T = idx.shape
    x = at("embed", model.tok(idx) + model.pos(torch.arange(T, device=idx.device)))
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    for l, blk in enumerate(model.blocks):
        x = at(f"L{l}.resid_pre", x)
        C, H = x.shape[-1], blk.attn.n_head
        dh = C // H
        q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in blk.attn.qkv(blk.ln1(x)).split(C, dim=2))
        q, k, v = at(f"L{l}.attn.q", q), at(f"L{l}.attn.k", k), at(f"L{l}.attn.v", v)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        att = at(f"L{l}.attn.pattern", torch.softmax(att.masked_fill(~causal, float("-inf")), dim=-1))
        y = at(f"L{l}.attn.head_out", (att @ v).transpose(1, 2))  # (B, T, H, dh)
        a = at(f"L{l}.attn_out", blk.attn.proj(y.reshape(B, T, C)))
        x = at(f"L{l}.resid_mid", x + a)
        h = at(f"L{l}.mlp.act", F.gelu(blk.mlp.fc(blk.ln2(x))))
        x = at(f"L{l}.resid_post", x + at(f"L{l}.mlp_out", blk.mlp.proj(h)))
    xf = at("ln_final", model.ln_f(x))
    return model.head(xf), store


def head_contribution(model, layer, head_out, h):
    """What head h of block `layer` writes into the residual stream: its slice of the
    output projection applied to its head_out (B, T, H, dh) -> (B, T, C)."""
    W = model.blocks[layer].attn.proj.weight  # (C, C); input columns h*dh:(h+1)*dh belong to head h
    dh = head_out.shape[-1]
    return head_out[:, :, h] @ W[:, h * dh:(h + 1) * dh].T
