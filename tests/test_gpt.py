import numpy as np
import torch
import torch.nn.functional as F

from gpt import GPT, GPTConfig, score_windows, stream_ce


def _tiny(T=8):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=11, block_size=T, n_layer=2, n_head=2, d_model=16))


def test_causal_future_tokens_do_not_change_past_logits():
    m = _tiny()
    a = torch.randint(0, 11, (1, 8))
    b = a.clone()
    b[0, 5:] = (b[0, 5:] + 1) % 11
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[0, :5], lb[0, :5], atol=1e-6)
    assert not torch.allclose(la[0, 5:], lb[0, 5:])


def test_score_windows_cover_every_target_once_with_enough_context():
    for n, T, stride in [(50, 8, 4), (8, 8, 4), (5, 8, 4), (33, 8, 3), (100, 16, 16)]:
        wins = score_windows(n, min(T, n), stride)
        hit = np.zeros(n + 1, int)
        for s, lo, hi in wins:
            assert s + 1 <= lo <= hi <= s + min(T, n)
            hit[lo:hi + 1] += 1
            if s > 0:
                assert lo - 1 - s >= min(T, n) - stride  # tokens of context before target lo
        assert hit[0] == 0 and np.all(hit[1:] == 1), (n, T, stride)


def test_stream_ce_equals_brute_force_over_its_windows():
    T = 8
    m = _tiny(T).eval()
    stream = np.random.default_rng(0).integers(0, 11, size=41).astype(np.uint16)
    got = stream_ce(m, stream, "cpu", T=T, stride=4, batch=3)
    tot, n = 0.0, len(stream) - 1
    for s, lo, hi in score_windows(n, T, 4):
        tok = torch.from_numpy(stream[s:s + T + 1].astype(np.int64))[None]
        with torch.no_grad():
            nll = F.cross_entropy(m(tok[:, :-1])[0], tok[0, 1:], reduction="none")
        tot += nll[lo - s - 1:hi - s].double().sum().item()
    assert abs(got - tot / n) < 1e-6
