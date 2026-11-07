"""Activation patching on top of hooks.run (plan, Phase 0 and "Cross-cutting causal validation").

Everything is batch-aligned: row i of the base run is patched with row i of the donor cache.
Base and donor prompts must have the same length and token roles at the patched positions.
Effects are raw changes in a logit-difference metric (the plan's primary quantity); no
normalization.
"""
import torch

from interpretability.hooks import run


def replace_positions(donor, positions):
    """Patch: take the donor's values at `positions` (token axis), keep the rest.
    Works for (B, T, ...) sites and, for the head axis, (B, T, H, dh) with head=None."""
    def f(x):
        x = x.clone()
        x[:, positions] = donor[:, positions]
        return x
    return f


def replace_head(donor, head, positions=slice(None)):
    """Patch for an `attn.head_out` site: one head's output from the donor at `positions`."""
    def f(x):
        x = x.clone()
        x[:, positions, head] = donor[:, positions, head]
        return x
    return f


def logit_diff(logits, pos, a, b):
    """logit[a] - logit[b] at position `pos` for every row (the margin for single-token answers;
    the log-softmax normalizer cancels)."""
    return logits[:, pos, a] - logits[:, pos, b]


@torch.no_grad()
def residual_sweep(model, base, donor, metric):
    """Patch the donor's residual stream into the base run, one (block input, position) at a
    time, plus the final residual. Returns (effects[site][pos] = mean metric change, base, donor)
    with sites "L0.resid_pre" .. f"L{n-1}.resid_pre", f"L{n-1}.resid_post"."""
    n = model.cfg.n_layer
    names = [f"L{l}.resid_pre" for l in range(n)] + [f"L{n - 1}.resid_post"]
    _, dcache = run(model, donor, cache=names)
    base_m = metric(run(model, base)[0])
    donor_m = metric(run(model, donor)[0])
    effects = {}
    for s in names:
        effects[s] = [(metric(run(model, base, patch={s: replace_positions(dcache[s], [p])})[0]) - base_m).mean().item()
                      for p in range(base.shape[1])]
    return effects, base_m, donor_m


@torch.no_grad()
def head_sweep(model, base, donor, metric, positions=slice(None)):
    """Patch each head's output (all of `positions`) from the donor into the base run.
    Returns effects[layer][head] = mean metric change."""
    n, H = model.cfg.n_layer, model.cfg.n_head
    names = [f"L{l}.attn.head_out" for l in range(n)]
    _, dcache = run(model, donor, cache=names)
    base_m = metric(run(model, base)[0])
    return [[(metric(run(model, base, patch={names[l]: replace_head(dcache[names[l]], h, positions)})[0]) - base_m).mean().item()
             for h in range(H)] for l in range(n)]
