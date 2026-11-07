"""Count-based n-gram baselines: add-k and interpolated Kneser-Ney.

n-gram keys are int64: key = sum_i tok_i * V^(n-1-i). V = 4096 allows n <= 5.
All streams are left-padded with (N-1) EOTs so every target has a full context.
"""
import numpy as np

from data import EOT_ID


def pad(stream, order):
    return np.concatenate([np.full(order - 1, EOT_ID, dtype=stream.dtype), stream])


def ngram_keys(s, n, V, start):
    """Keys of the n-grams ending at positions start..len(s)-1 of s (int64)."""
    L = len(s)
    key = np.zeros(L - start, dtype=np.int64)
    for i in range(n):
        key *= V
        key += s[start - n + 1 + i: L - n + 1 + i].astype(np.int64)
    return key


def lookup(sorted_keys, values, q):
    """values[sorted_keys == q], or 0 where q is absent."""
    idx = np.searchsorted(sorted_keys, q)
    idx = np.minimum(idx, len(sorted_keys) - 1)
    hit = sorted_keys[idx] == q
    return np.where(hit, values[idx], 0), hit


class Level:
    """Counts c(h, w) for one order, plus per-context totals and type counts."""

    def __init__(self, keys, counts, V):
        self.keys, self.counts = keys, counts.astype(np.float64)
        ctx = keys // V
        self.ctx_keys, start, n_types = np.unique(ctx, return_index=True, return_counts=True)
        self.ctx_total = np.add.reduceat(self.counts, start)
        self.ctx_types = n_types.astype(np.float64)


class NGram:
    def __init__(self, stream, V, order):
        self.V, self.order = V, order
        s = pad(stream, order)
        start = order - 1 + 1  # targets are stream positions 1.. -> padded index >= order
        self.raw = {}
        for n in range(1, order + 1):
            k, c = np.unique(ngram_keys(s, n, V, start), return_counts=True)
            self.raw[n] = Level(k, c, V)
        # Kneser-Ney continuation counts for orders < N: N1+(. h w)
        self.cont = {order: self.raw[order]}
        for n in range(order - 1, 0, -1):
            suffix = self.raw[n + 1].keys % (V ** n)
            k, c = np.unique(suffix, return_counts=True)
            self.cont[n] = Level(k, c, V)
        # discount D = n1 / (n1 + 2 n2) from the counts-of-counts each level is built on
        def discount(lev):
            n1, n2 = np.sum(lev.counts == 1), np.sum(lev.counts == 2)
            return n1 / (n1 + 2 * n2) if n1 > 0 else 0.5  # tiny corpora only
        self.D_raw = {n: discount(lev) for n, lev in self.raw.items()}
        self.D_cont = {n: discount(lev) for n, lev in self.cont.items()}

    def _targets(self, stream, n):
        s = pad(stream, self.order)
        return ngram_keys(s, n, self.V, self.order)

    def logprob_addk(self, stream, n, k):
        """Per-target log P(w | h) under add-k at order n."""
        lev = self.raw[n]
        q = self._targets(stream, n)
        c, _ = lookup(lev.keys, lev.counts, q)
        ch, _ = lookup(lev.ctx_keys, lev.ctx_total, q // self.V)
        return np.log((c + k) / (ch + k * self.V))

    def logprob_kn(self, stream, order=None):
        """Per-target log P(w | h) under interpolated Kneser-Ney (single discount per order)."""
        order = order or self.order
        V = self.V
        p = None
        for n in range(1, order + 1):
            lev = self.raw[n] if n == order else self.cont[n]
            D = self.D_raw[n] if n == order else self.D_cont[n]
            q = self._targets(stream, n)
            c, _ = lookup(lev.keys, lev.counts, q)
            ch, hit = lookup(lev.ctx_keys, lev.ctx_total, q // V)
            nt, _ = lookup(lev.ctx_keys, lev.ctx_types, q // V)
            lower = np.full(len(q), 1.0 / V) if p is None else p
            ch_safe = np.where(hit, ch, 1.0)
            interp = np.maximum(c - D, 0.0) / ch_safe + D * nt / ch_safe * lower
            p = np.where(hit, interp, lower)
        return np.log(p)

    def kn_next_logprob(self, ctx):
        """log P(w | ctx) for every w under interpolated KN; ctx is (B, order-1), returns (B, V).

        Same formula as logprob_kn. Each context's counts are a contiguous key range
        [h*V, (h+1)*V), so they are read with two searchsorteds instead of B*V lookups.
        """
        V, order = self.V, self.order
        ctx = np.asarray(ctx, dtype=np.int64)
        B = len(ctx)
        p = None
        for n in range(1, order + 1):
            lev = self.raw[n] if n == order else self.cont[n]
            D = self.D_raw[n] if n == order else self.D_cont[n]
            h = np.zeros(B, dtype=np.int64)
            for i in range(order - n, order - 1):
                h = h * V + ctx[:, i]
            lo, hi = np.searchsorted(lev.keys, h * V), np.searchsorted(lev.keys, (h + 1) * V)
            rows = np.repeat(np.arange(B), hi - lo)
            at = np.arange(rows.size) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + np.repeat(lo, hi - lo)
            c = np.zeros((B, V))
            c[rows, lev.keys[at] - h[rows] * V] = lev.counts[at]
            ch, hit = lookup(lev.ctx_keys, lev.ctx_total, h)
            nt, _ = lookup(lev.ctx_keys, lev.ctx_types, h)
            lower = np.full((B, V), 1.0 / V) if p is None else p
            ch_safe = np.where(hit, ch, 1.0)[:, None]
            interp = np.maximum(c - D, 0.0) / ch_safe + D * nt[:, None] / ch_safe * lower
            p = np.where(hit[:, None], interp, lower)
        return np.log(p)
