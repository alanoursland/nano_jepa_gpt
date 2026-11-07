import numpy as np
import torch

from context_spectral import (PairFeatures, RatioDecoder, accumulate_stats, cca_basis, cca_target,
                              ridge_from_stats, whiten_target)
from readout import context_ids, pad_stream


def _toy(V=12, k=3, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((V, k)), rng.integers(0, V, size=n).astype(np.uint16)


def test_pair_features_match_explicit_outer_products():
    e, _ = _toy()
    f = PairFeatures(e, c=3)
    ids = torch.tensor([[1, 2, 3], [4, 4, 0]])
    got = f.phi(ids).double().numpy()
    for row, (a, b, c) in zip(got, ids.tolist()):
        want = np.concatenate([e[a], e[b], e[c], np.outer(e[a], e[b]).ravel(),
                               np.outer(e[a], e[c]).ravel(), np.outer(e[b], e[c]).ravel()])
        assert np.allclose(row, want, atol=1e-6)
    assert f.raw_dim == got.shape[1] == 3 * 3 + 3 * 9


def test_stats_equal_direct_float64():
    V = 12
    e, s = _toy(V)
    f = PairFeatures(e, c=3)
    n = 3000
    m, C, Cy, py = accumulate_stats(f, s, V, n, batch=700, seed=1, device="cpu")
    # same positions, computed directly
    pos = np.random.default_rng(1).integers(0, len(s) - 1, size=n) + 1 + 3
    padded = pad_stream(s, 3)
    X = f.phi(torch.from_numpy(context_ids(padded, pos, 3))).double().numpy()
    Y = np.eye(V)[padded[pos].astype(np.int64)]
    Xc = X - X.mean(0)
    assert np.allclose(m, X.mean(0), atol=1e-5)
    assert np.allclose(C, Xc.T @ Xc / n, atol=1e-5)
    assert np.allclose(Cy, Xc.T @ Y / n, atol=1e-6)
    assert np.allclose(py, Y.mean(0))


def test_cca_layer_is_whitened_and_ridge_matches_lstsq():
    V = 12
    e, s = _toy(V)
    f = PairFeatures(e, c=3)
    n = 3000
    m, C, Cy, py = accumulate_stats(f, s, V, n, batch=1000, seed=2, device="cpu")
    R, U, S, Vt, _ = cca_basis(C, Cy, py, eps_rel=1e-10)
    d = 5
    W = R @ U[:, :d]
    assert np.allclose(W.T @ C @ W, np.eye(d), atol=1e-6)
    assert np.all(S[:d] <= 1 + 1e-8)  # canonical correlations
    # token side of the same SVD: whitened and centered under p; ridge onto it is diag(S)
    v = cca_target(Vt, py, d)
    assert np.allclose((v * py[:, None]).T @ v, np.eye(d), atol=1e-8)
    # centering holds to the fp32 chunk accumulation error (~1e-8 in C_phi,y row sums)
    assert np.allclose(py @ v, 0, atol=1e-6)
    Bv, c0v = ridge_from_stats(W, C, Cy, py, v, lam=0.0)
    assert np.allclose(Bv, np.diag(S[:d]), atol=1e-6)
    assert np.allclose(c0v, 0, atol=1e-6)
    # ridge from statistics == least squares on the explicit design
    u = whiten_target(np.random.default_rng(3).standard_normal((V, 4)), np.full(V, 1 / V))
    B, c0 = ridge_from_stats(W, C, Cy, py, u, lam=0.0)
    pos = np.random.default_rng(2).integers(0, len(s) - 1, size=n) + 1 + 3
    padded = pad_stream(s, 3)
    X = f.phi(torch.from_numpy(context_ids(padded, pos, 3))).double().numpy()
    H = (X - m) @ W
    Yu = u[padded[pos].astype(np.int64)]
    sol = np.linalg.lstsq(np.hstack([H, np.ones((n, 1))]), Yu, rcond=None)[0]
    assert np.allclose(B, sol[:-1], atol=1e-6)
    assert np.allclose(c0, sol[-1], atol=1e-6)


def test_ratio_decoder_recovers_conditional_with_complete_basis():
    V = 7
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.ones(V))
    q = rng.dirichlet(np.ones(V))
    u = whiten_target(rng.standard_normal((V, V - 1)), p)  # complete basis orthogonal to constants
    assert np.allclose((u * p[:, None]).T @ u, np.eye(V - 1))
    u_hat = q @ u  # E_q[u(s)]
    dec = RatioDecoder(np.eye(V - 1), np.zeros(V - 1), u, np.log(p), delta=1e-12)
    got = torch.softmax(dec(torch.as_tensor(u_hat[None], dtype=torch.float32)).double(), 1).numpy()[0]
    assert np.allclose(got, q, atol=1e-5)


def test_additive_head_equals_linear_on_concatenated_one_hots():
    from readout import AdditiveHead
    V, c = 9, 3
    head = AdditiveHead(c, V)
    with torch.no_grad():
        head.W.normal_()
        head.bias.normal_()
    ids = torch.tensor([[1, 2, 3], [8, 0, 8]])
    X = torch.cat([torch.nn.functional.one_hot(ids[:, j], V).float() for j in range(c)], 1)
    lin = X @ head.W.reshape(c * V, V) + head.bias
    assert torch.allclose(head(ids), lin, atol=1e-6)
