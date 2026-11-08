"""LLM-JEPA adapted to summary-story pairs (report 010; Huang, LeCun & Balestriero, arXiv 2509.14252).

  L = CE + lam * (1 - cos(Pred(Enc(story)), Enc(summary)))

As in the paper:
- Enc(view) is the last-layer hidden state at the view's last token. Here that's h after ln_f.
- The predictor is the LM itself: k learned [PRED] embeddings are appended after the story, and
  the hidden state at the last one is Pred(Enc(story)). With k = 0 the predictor is the identity.
- The two views are encoded separately (the paper packs them into one sequence with a block mask
  that stops them attending to each other; separate sequences are the same computation).
- The loss is cosine; the paper's equation has no stop-gradient on the target, so by default both
  views get gradient (`sg=True` detaches the target).

Direction: story -> summary (the reverse of the paper's default Text -> Code). CE is on the paired
stream, where "\\nSummary: <summary>" follows each story, so the CE baseline sees the same text.
[PRED] embeddings are input-only (no output row) and are saved under "aux", so the checkpoint's
"model" is a plain GPT with E0's shape.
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


def eligible_pairs(pairs, n_stream, k, block_size):
    """Rows usable for the JEPA term: both views fit in one window (the story with its k [PRED]
    slots, about 96% of pairs) and lie inside the first n_stream tokens of the stream (it may be
    truncated by --fit-tokens). The other stories stay in the CE stream."""
    story_len = pairs["story_hi"] - pairs["story_lo"] + 1 + k
    sum_len = pairs["sum_hi"] - pairs["sum_lo"] + 1
    return np.flatnonzero((story_len <= block_size) & (sum_len <= block_size) & (pairs["sum_hi"] <= n_stream))


def batch_views(stream, pairs, rows, k):
    """Padded story views (EOT + story, then k slots for [PRED]) and summary views (EOT + "\\nSummary: ...").
    Returns (story ids (B, Ls), story lengths, summary ids (B, Lm), summary lengths) as int64 arrays;
    lengths count real tokens, and padding is EOT (never attended to by the read-out positions)."""
    st = [stream[pairs["story_lo"][r] - 1:pairs["story_hi"][r]] for r in rows]
    sm = [np.concatenate([[0], stream[pairs["sum_lo"][r]:pairs["sum_hi"][r]]]) for r in rows]
    ls, lm = np.array([len(x) for x in st]), np.array([len(x) for x in sm])
    S = np.zeros((len(rows), ls.max() + k), np.int64)
    M = np.zeros((len(rows), lm.max()), np.int64)
    for i, (a, b) in enumerate(zip(st, sm)):
        S[i, :len(a)], M[i, :len(b)] = a, b
    return S, ls, M, lm


def llmjepa_loss(model, pred, story, story_len, summary, summary_len, sg=False):
    """1 - cos(Pred(Enc(story)), Enc(summary)), mean over the batch. Tensors as from batch_views."""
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
    p = h[ar, story_len + k - 1]
    _, hs = model(summary, return_hidden=True)
    tgt = hs[ar, summary_len - 1]
    if sg:
        tgt = tgt.detach()
    return 1 - F.cosine_similarity(p.float(), tgt.float(), dim=-1).mean()
