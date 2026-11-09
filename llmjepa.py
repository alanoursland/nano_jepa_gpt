"""LLM-JEPA adapted to summary-story pairs (report 010; Huang, LeCun & Balestriero, arXiv 2509.14252).

  L = CE + lam * (1 - cos(Pred(Enc(story)), Enc(summary)))

As in the paper:
- Enc(view) is the last-layer hidden state at the view's last token. Here that's h after ln_f.
- The predictor is the LM itself: k learned [PRED] embeddings are appended after the story.
- Read-out (`end=True`, the default since report 010's pilot): as in the authors' code
  (rbalestr-lab/llm-jepa, `finetune.py`), where a view's last token is the chat template's
  end-of-turn token, each view is closed with an EOT and read there. The story view is
  EOT + story + [PRED] x k + EOT, and the summary view EOT + "\\nSummary: ..." + EOT.
  With `end=False` (the first pilot) the read-out is the last [PRED] and the summary's last token;
  with k = 0 as well, the predictor is the identity.
- The two views are encoded separately (the paper packs them into one sequence with a block mask
  that stops them attending to each other; separate sequences are the same computation).
- The loss is cosine; the paper's equation has no stop-gradient on the target, so by default both
  views get gradient (`sg=True` detaches the target).

Direction: story -> summary (the reverse of the paper's default Text -> Code). CE is on the paired
stream, where "\\nSummary: <summary>" follows each story, so the CE baseline sees the same text.
[PRED] embeddings are input-only (no output row) and are saved under "aux", so the checkpoint's
"model" is a plain GPT with E0's shape.

Volume control (`volume_terms`; report 010) is an adaptation, not part of the paper: the variance
and decorrelation penalties of Oursland, arXiv 2601.06478, applied to each view's read-out.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PredTokens(nn.Module):
    def __init__(self, d_model, k):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(max(k, 1), d_model) * 0.02)


def eligible_pairs(pairs, n_stream, k, block_size, end=True):
    """Rows usable for the JEPA term: both views fit in one window (the story with its k [PRED]
    slots and closing EOT, about 96% of pairs) and lie inside the first n_stream tokens of the
    stream (it may be truncated by --fit-tokens). The other stories stay in the CE stream."""
    story_len = pairs["story_hi"] - pairs["story_lo"] + 1 + k + end
    sum_len = pairs["sum_hi"] - pairs["sum_lo"] + 1 + end
    return np.flatnonzero((story_len <= block_size) & (sum_len <= block_size) & (pairs["sum_hi"] <= n_stream))


def batch_views(stream, pairs, rows, k, end=True):
    """Padded story views (EOT + story, then k slots for [PRED]) and summary views (EOT + "\\nSummary: ...").
    Returns (story ids (B, Ls), story lengths, summary ids (B, Lm), summary lengths) as int64 arrays;
    lengths count the tokens before the [PRED] slots / closing EOT. Padding is EOT, so with end=True
    the closing EOT is the first padding position; later padding is never attended to by the read-out."""
    st = [stream[pairs["story_lo"][r] - 1:pairs["story_hi"][r]] for r in rows]
    sm = [np.concatenate([[0], stream[pairs["sum_lo"][r]:pairs["sum_hi"][r]]]) for r in rows]
    ls, lm = np.array([len(x) for x in st]), np.array([len(x) for x in sm])
    S = np.zeros((len(rows), ls.max() + k + end), np.int64)
    M = np.zeros((len(rows), lm.max() + end), np.int64)
    for i, (a, b) in enumerate(zip(st, sm)):
        S[i, :len(a)], M[i, :len(b)] = a, b
    return S, ls, M, lm


def llmjepa_loss(model, pred, story, story_len, summary, summary_len, sg=False, end=True, views=False):
    """1 - cos(Pred(Enc(story)), Enc(summary)), mean over the batch. Tensors as from batch_views.
    views=True also returns the two read-outs; the target keeps its gradient even with sg=True,
    since sg stops only the alignment gradient."""
    B = story.shape[0]
    ar = torch.arange(B, device=story.device)
    emb = model.tok(story)
    k = pred.k
    if k:
        t = torch.arange(story.shape[1], device=story.device)[None]
        slot = t - story_len[:, None]
        is_pred = (slot >= 0) & (slot < k)
        emb = torch.where(is_pred[..., None], pred.weight[slot.clamp(0, k - 1)], emb)
    _, h = model(story, return_hidden=True, embeds=emb)
    p = h[ar, story_len + k - 1 + end]
    _, hs = model(summary, return_hidden=True)
    tgt = hs[ar, summary_len - 1 + end]
    loss = 1 - F.cosine_similarity(p.float(), (tgt.detach() if sg else tgt).float(), dim=-1).mean()
    return (loss, p, tgt) if views else loss


def volume_terms(z, eps=1e-12):
    """(variance, decorrelation) penalties of a batch of embeddings (B, d): -mean_j log Var(z_j) and
    ||Corr(z) - I||^2_F / d. As in 2601.06478 but divided by d, so the weights don't scale with the width.
    On unit-normalized embeddings, because cosine alignment doesn't oppose growth in scale: on raw
    embeddings the variance penalty could fall without limit by inflating them. Always float32 (a
    matmul under autocast would run in bf16)."""
    with torch.autocast(z.device.type, enabled=False):
        z = F.normalize(z.float(), dim=-1)
        z = z - z.mean(0)
        var = z.pow(2).sum(0) / (z.shape[0] - 1)
        std = (var + eps).sqrt()
        corr = (z.T @ z / (z.shape[0] - 1)) / (std[:, None] * std[None])
        off = corr - corr.diag().diag()
        return -torch.log(var + eps).mean(), off.pow(2).sum() / z.shape[1]
