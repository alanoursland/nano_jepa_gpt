"""Softmax readouts on fixed features (convex in the readout weights).

bigram_*  : features depend only on the current token, so the loss over a split is
            exactly sum_{u,v} C[u,v] * -log softmax(F_u W + b)_v with C the bigram
            count matrix. Full-batch L-BFGS in float64; exact CE, no sampling.
window_*  : features of the last c tokens (optionally + mixture responsibilities);
            minibatch AdamW over sampled fit positions, exact CE over every target.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from data import EOT_ID


def bigram_counts(stream, V):
    s = stream.astype(np.int64)
    return np.bincount(s[:-1] * V + s[1:], minlength=V * V).reshape(V, V).astype(np.float64)


def _bigram_loss(F, W, b, C, total):
    logp = torch.log_softmax(F @ W + b, dim=1)
    return -(C * logp).sum() / total


def fit_bigram_softmax(F, C, wd=0.0, max_iter=500, device="cuda"):
    F = torch.as_tensor(F, dtype=torch.float64, device=device)
    C = torch.as_tensor(C, dtype=torch.float64, device=device)
    total = C.sum()
    W = torch.zeros(F.shape[1], C.shape[1], dtype=torch.float64, device=device, requires_grad=True)
    # bias starts at log unigram of the targets: the exact optimum when W = 0
    b0 = torch.log(C.sum(0).clamp_min(1e-3) / total)
    b = b0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _bigram_loss(F, W, b, C, total) + wd * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    n_iter = opt.state[opt._params[0]]["n_iter"]
    with torch.no_grad():
        fit_ce = _bigram_loss(F, W, b, C, total).item()
    return W.detach(), b.detach(), {"fit_ce": fit_ce, "lbfgs_iters": int(n_iter)}


@torch.no_grad()
def ce_bigram(F, W, b, C, device="cuda"):
    F = torch.as_tensor(F, dtype=torch.float64, device=device)
    C = torch.as_tensor(C, dtype=torch.float64, device=device)
    return _bigram_loss(F, W, b, C, C.sum()).item()


# ---------------------------------------------------------------- window readouts

def context_ids(padded, pos, c):
    """(B, c) token ids s[t-1], ..., s[t-c] for targets at padded positions pos."""
    return np.stack([padded[pos - j] for j in range(1, c + 1)], axis=1).astype(np.int64)


def pad_stream(stream, c):
    return np.concatenate([np.full(c, EOT_ID, dtype=stream.dtype), stream])


class WindowFeatures(nn.Module):
    """x_t = [E(s_{t-1}), ..., E(s_{t-c})]; optionally append mixture responsibilities r(x_t)."""

    def __init__(self, E, c, gmm=None):
        super().__init__()
        self.register_buffer("E", torch.as_tensor(E, dtype=torch.float32))
        self.c, self.gmm = c, gmm
        self.dim = c * self.E.shape[1] + (gmm.K if gmm is not None else 0)

    def forward(self, ids):
        x = self.E[ids].flatten(1)
        if self.gmm is None:
            return x
        return torch.cat([x, self.gmm(x)], dim=1)


class SlotIds(nn.Module):
    """Pass-through 'features' for the one-hot additive model: the head indexes token ids."""

    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, ids):
        return ids


class AdditiveHead(nn.Module):
    """logits = b + sum_j W_j[s_{t-j}]. This is Linear(c*V, V) on concatenated one-hot slots
    (the k = V limit of a window readout), computed by row lookup."""

    def __init__(self, c, V):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(c, V, V))
        self.bias = nn.Parameter(torch.zeros(V))

    def forward(self, ids):
        return self.bias + sum(self.W[j][ids[:, j]] for j in range(self.W.shape[0]))


def fit_window_readout(feats, fit_stream, V, steps, batch, lr, wd, seed, device="cuda",
                       eval_fn=None, eval_every=0, head=None):
    c = feats.c
    padded = pad_stream(fit_stream, c)
    n_targets = len(fit_stream) - 1
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if head is None:
        head = nn.Linear(feats.dim, V).to(device)
        nn.init.zeros_(head.weight)
    with torch.no_grad():
        uni = np.bincount(fit_stream[1:].astype(np.int64), minlength=V) + 1.0
        head.bias.copy_(torch.as_tensor(np.log(uni / uni.sum()), dtype=torch.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.99))
    warm = max(1, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    log = []
    run = 0.0
    t0 = time.perf_counter()
    for i in range(steps):
        pos = rng.integers(0, n_targets, size=batch) + 1 + c  # padded index of target
        ids = torch.from_numpy(context_ids(padded, pos, c)).to(device)
        y = torch.from_numpy(padded[pos].astype(np.int64)).to(device)
        with torch.no_grad():
            x = feats(ids)
        loss = nn.functional.cross_entropy(head(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if i else loss.item()
        if eval_fn is not None and eval_every and ((i + 1) % eval_every == 0 or i + 1 == steps):
            log.append({"step": i + 1, "train_ema": run, "tune_ce": eval_fn(head),
                        "s": time.perf_counter() - t0})
            print(log[-1], flush=True)
    return head, {"steps": steps, "batch": batch, "tokens_seen": steps * batch,
                  "train_ema_ce": run, "log": log}


@torch.no_grad()
def ce_window(feats, head, stream, batch=32768, device="cuda"):
    """Exact mean CE (nats) over every target of the stream."""
    c = feats.c
    padded = pad_stream(stream, c)
    total, n = 0.0, len(stream) - 1
    for a in range(0, n, batch):
        pos = np.arange(a, min(a + batch, n)) + 1 + c
        ids = torch.from_numpy(context_ids(padded, pos, c)).to(device)
        y = torch.from_numpy(padded[pos].astype(np.int64)).to(device)
        logp = torch.log_softmax(head(feats(ids)), dim=1)
        total += -logp.gather(1, y[:, None]).double().sum().item()
    return total / n
