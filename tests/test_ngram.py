import numpy as np

from ngram import NGram


def corpus(V=7, L=3000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(1, V, size=L).astype(np.uint16)
    s[rng.random(L) < 0.05] = 0  # EOT
    s[0] = 0
    return s


def all_next(context, V):
    """Streams whose last target is each possible next token after `context`."""
    return [np.array(list(context) + [w], dtype=np.uint16) for w in range(V)]


def test_kn_and_addk_normalize():
    V, order = 7, 3
    lm = NGram(corpus(V), V, order)
    for ctx in [(0, 1, 2), (0, 3, 3), (0, 6, 1), (0, 0, 0)]:
        streams = all_next(ctx, V)
        p_kn = np.exp([lm.logprob_kn(s)[-1] for s in streams])
        assert abs(p_kn.sum() - 1) < 1e-9, p_kn.sum()
        for n in range(1, order + 1):
            p = np.exp([lm.logprob_addk(s, n, 0.5)[-1] for s in streams])
            assert abs(p.sum() - 1) < 1e-9, (n, p.sum())


def test_kn_unseen_context_normalizes():
    V = 7
    s = np.array([0, 1, 2, 1, 2, 3, 0, 1, 2], dtype=np.uint16)
    lm = NGram(s, V, 3)
    p = np.exp([lm.logprob_kn(t)[-1] for t in all_next((0, 6, 5), V)])
    assert abs(p.sum() - 1) < 1e-9


def test_kn_next_logprob_matches_stream_scoring():
    V, order = 7, 3
    lm = NGram(corpus(V), V, order)
    test = corpus(V, L=200, seed=1)
    ref = lm.logprob_kn(test)  # targets test[1:], context = previous order-1 tokens (EOT-padded)
    padded = np.concatenate([np.zeros(order - 1, np.uint16), test])
    ctx = np.stack([padded[t:t + order - 1] for t in range(1, len(test))])
    lp = lm.kn_next_logprob(ctx)
    assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-12)
    assert np.allclose(lp[np.arange(len(ctx)), test[1:]], ref, atol=1e-12)
