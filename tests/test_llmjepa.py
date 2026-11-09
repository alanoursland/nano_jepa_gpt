import numpy as np
import torch

from gpt import GPT, GPTConfig
from llmjepa import PredTokens, batch_views, eligible_pairs, llmjepa_loss, volume_terms


def _setup(k=2):
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=11, block_size=16, n_layer=2, n_head=2, d_model=16))
    # stream: EOT s0 summ0 EOT s1 summ1 EOT, story tokens 1-5, summary tokens 6-10
    stream = np.array([0, 1, 2, 3, 6, 7, 0, 4, 5, 8, 9, 10, 0], np.uint16)
    pairs = {"story_lo": np.array([1, 7]), "story_hi": np.array([4, 9]),
             "sum_lo": np.array([4, 9]), "sum_hi": np.array([6, 12])}
    return m, PredTokens(16, k), stream, pairs


def _t(*xs):
    return [torch.from_numpy(x) for x in xs]


def test_views_are_eot_plus_story_and_summary():
    _, _, stream, pairs = _setup()
    S, ls, M, lm = batch_views(stream, pairs, [0, 1], 2, end=False)
    assert S.shape == (2, 4 + 2) and list(ls) == [4, 3]
    assert list(S[0, :4]) == [0, 1, 2, 3] and list(S[1, :3]) == [0, 4, 5]
    assert list(lm) == [3, 4] and list(M[0, :3]) == [0, 6, 7] and list(M[1]) == [0, 8, 9, 10]


def test_prediction_reads_last_pred_token_and_ignores_padding():
    m, pred, stream, pairs = _setup(k=2)
    S, ls, M, lm = _t(*batch_views(stream, pairs, [0, 1], 2, end=False))
    both = llmjepa_loss(m, pred, S, ls, M, lm, end=False)
    # row 1 alone (no padding): build its sequence by hand and read the hidden at the last [PRED]
    emb = torch.cat([m.tok(torch.tensor([[0, 4, 5]])), pred.weight[None]], 1)
    _, h = m(torch.zeros(1, 5, dtype=torch.long), return_hidden=True, embeds=emb)
    _, hs = m(torch.tensor([[0, 8, 9, 10]]), return_hidden=True)
    one = 1 - torch.nn.functional.cosine_similarity(h[0, 4], hs[0, 3], dim=0)
    S1, ls1, M1, lm1 = _t(*batch_views(stream, pairs, [1], 2, end=False))
    assert torch.allclose(llmjepa_loss(m, pred, S1, ls1, M1, lm1, end=False), one, atol=1e-6)
    S0, ls0, M0, lm0 = _t(*batch_views(stream, pairs, [0], 2, end=False))
    assert torch.allclose(both, (llmjepa_loss(m, pred, S0, ls0, M0, lm0, end=False) + one) / 2, atol=1e-6)


def test_k0_is_identity_predictor():
    m, pred, stream, pairs = _setup(k=0)
    S, ls, M, lm = _t(*batch_views(stream, pairs, [0], 0, end=False))
    _, h = m(torch.tensor([[0, 1, 2, 3]]), return_hidden=True)
    _, hs = m(torch.tensor([[0, 6, 7]]), return_hidden=True)
    ref = 1 - torch.nn.functional.cosine_similarity(h[0, 3], hs[0, 2], dim=0)
    assert torch.allclose(llmjepa_loss(m, pred, S, ls, M, lm, end=False), ref, atol=1e-6)


def test_stop_gradient_option():
    m, pred, stream, pairs = _setup(k=1)
    S, ls, M, lm = _t(*batch_views(stream, pairs, [0], 1))
    # token 7 occurs only in the summary view, so its embedding gets gradient only through the target
    for sg, expect in [(False, True), (True, False)]:
        m.zero_grad()
        pred.zero_grad()
        llmjepa_loss(m, pred, S, ls, M, lm, sg=sg).backward()
        assert (m.tok.weight.grad[7].abs().max() > 0) == expect
        assert pred.weight.grad.abs().max() > 0


def test_eligible_pairs_respect_truncation_and_window():
    _, _, stream, pairs = _setup()
    assert list(eligible_pairs(pairs, len(stream), 2, 16)) == [0, 1]
    assert list(eligible_pairs(pairs, 11, 2, 16)) == [0]  # pair 1's summary ends at 12, past the cut
    assert list(eligible_pairs(pairs, len(stream), 2, 5, end=False)) == [1]  # pair 0's story view needs 1 + 3 + 2 = 6
    assert list(eligible_pairs(pairs, len(stream), 2, 6)) == [1]  # with the closing EOT: 7 and 6


def test_end_readout_closes_each_view_with_eot():
    m, pred, stream, pairs = _setup(k=2)
    S, ls, M, lm = batch_views(stream, pairs, [0, 1], 2)
    assert S.shape == (2, 4 + 2 + 1) and S[0, 6] == 0 and S[1, 5] == 0  # EOT after the two [PRED] slots
    assert M.shape == (2, 4 + 1) and M[0, 3] == 0 and M[1, 4] == 0
    # row 1 by hand: EOT 4 5 [P1] [P2] EOT, read at the closing EOT; summary EOT 8 9 10 EOT, read at its EOT
    emb = torch.cat([m.tok(torch.tensor([[0, 4, 5]])), pred.weight[None], m.tok(torch.tensor([[0]]))], 1)
    _, h = m(torch.zeros(1, 6, dtype=torch.long), return_hidden=True, embeds=emb)
    _, hs = m(torch.tensor([[0, 8, 9, 10, 0]]), return_hidden=True)
    ref = 1 - torch.nn.functional.cosine_similarity(h[0, 5], hs[0, 4], dim=0)
    S1, ls1, M1, lm1 = _t(*batch_views(stream, pairs, [1], 2))
    assert torch.allclose(llmjepa_loss(m, pred, S1, ls1, M1, lm1), ref, atol=1e-6)
    St, lst, Mt, lmt = _t(S, ls, M, lm)  # padding in a batch doesn't change row 1
    S0, ls0, M0, lm0 = _t(*batch_views(stream, pairs, [0], 2))
    both = llmjepa_loss(m, pred, St, lst, Mt, lmt)
    assert torch.allclose(both, (llmjepa_loss(m, pred, S0, ls0, M0, lm0) + ref) / 2, atol=1e-6)


def test_eligible_pairs_drop_overlong_summary():
    _, _, stream, pairs = _setup()
    # pair 1's summary view is EOT + 3 tokens + closing EOT = 5; pair 0's is 4; stories need 7 and 6
    assert list(eligible_pairs(pairs, len(stream), 0, 4)) == []  # pair 1 summary 5 > 4; pair 0 story 1 + 3 + 1 = 5 > 4
    p = {k: v.copy() for k, v in pairs.items()}
    p["sum_hi"][0] = p["sum_lo"][0] + 10  # make pair 0's summary too long for a window of 8
    assert list(eligible_pairs(p, 100, 2, 8)) == [1]


def test_volume_terms_formula():
    z = torch.randn(32, 6)
    v, c = volume_terms(z)
    u = torch.nn.functional.normalize(z, dim=-1).numpy()
    assert abs(v.item() + np.log(u.var(0, ddof=1)).mean()) < 1e-3
    corr = np.corrcoef(u.T)
    assert abs(c.item() - ((corr - np.eye(6))**2).sum() / 6) < 1e-3


def test_volume_terms_scale_invariant():
    z = torch.randn(32, 6)
    for a, b in zip(volume_terms(z), volume_terms(100 * z)):
        assert torch.allclose(a, b, atol=1e-4)


def test_variance_penalty_higher_when_concentrated():
    z = torch.randn(64, 8)
    mean = torch.zeros(8)
    mean[0] = 100.0
    assert volume_terms(z + mean)[0] > volume_terms(z)[0]


def test_decorrelation_penalty_sees_duplicated_features():
    z = torch.randn(256, 8)
    dup = z.clone()
    dup[:, 1:4] = z[:, 0:1]
    assert volume_terms(dup)[1] > 2 * volume_terms(z)[1]


def test_volume_terms_finite_on_identical_embeddings():
    z = torch.ones(8, 4, requires_grad=True)
    v, c = volume_terms(z)
    assert torch.isfinite(v) and torch.isfinite(c)
    (v + c).backward()
    assert torch.isfinite(z.grad).all()


def test_volume_terms_float32_under_autocast():
    z = torch.randn(16, 4, requires_grad=True)
    plain = volume_terms(z)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = volume_terms(z)
    for a, b in zip(plain, cast):
        assert a.dtype == torch.float32 and torch.equal(a, b)


def test_views_returns_loss_and_target_keeps_grad_under_sg():
    m, pred, stream, pairs = _setup(k=2)
    S, ls, M, lm = _t(*batch_views(stream, pairs, [0, 1], 2))
    loss, p, t = llmjepa_loss(m, pred, S, ls, M, lm, sg=True, views=True)
    assert torch.allclose(loss, llmjepa_loss(m, pred, S, ls, M, lm, sg=True))
    assert t.requires_grad and p.shape == t.shape == (2, 16)
