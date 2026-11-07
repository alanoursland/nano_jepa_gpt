"""Report 005 Part B: a first layer built from fixed pairwise token features and a
spectral (CCA) projection, plus the JEPA-ridge head.

  phi_t = [e_1, ..., e_c, e_i (x) e_j for i < j],   e_i = e(s_{t-i})
  h_t   = W1^T (phi_t - m),   W1 = (C + eps I)^{-1/2} U_d
  U_d   = top-d left singular vectors of (C + eps I)^{-1/2} C_phi,y diag(p)^{-1/2}

with C = Cov(phi), C_phi,y = E[(phi - m) onehot(s_t)^T] and p the next-token marginal.
Sufficient statistics are summed in float64. The solves run in float64 on the CPU.
"""
import itertools

import numpy as np
import torch
import torch.nn as nn

from readout import context_ids, pad_stream


class PairFeatures(nn.Module):
    """phi(ids) and the deployed layer ((phi - shift) * scale) @ W. Every part is optional."""

    def __init__(self, e, c=3, shift=None, scale=None, W=None):
        super().__init__()
        self.register_buffer("e", torch.as_tensor(e, dtype=torch.float32))
        self.c = c
        self.pairs = list(itertools.combinations(range(c), 2))
        k = self.e.shape[1]
        self.raw_dim = c * k + len(self.pairs) * k * k
        for name, t in [("shift", shift), ("scale", scale), ("W", W)]:
            self.register_buffer(name, None if t is None else torch.as_tensor(t, dtype=torch.float32))
        self.dim = self.raw_dim if W is None else self.W.shape[1]

    def phi(self, ids):
        x = self.e[ids]  # (B, c, k)
        B = x.shape[0]
        outer = [(x[:, i, :, None] * x[:, j, None, :]).reshape(B, -1) for i, j in self.pairs]
        return torch.cat([x.flatten(1)] + outer, dim=1)

    def forward(self, ids):
        f = self.phi(ids)
        if self.shift is not None:
            f = f - self.shift
        if self.scale is not None:
            f = f * self.scale
        if self.W is not None:
            f = f @ self.W
        return f


@torch.no_grad()
def accumulate_stats(feats, stream, V, n_points, batch, seed, device):
    """Moments of phi and of phi by next token, over n_points uniformly sampled targets.

    Each chunk is computed in fp32 after subtracting a fixed shift (the first chunk's mean,
    against cancellation) and summed into float64. Returns float64 numpy arrays
    m (P,), C (P, P), Cy (P, V), py (V,).
    """
    c, P = feats.c, feats.raw_dim
    padded = pad_stream(stream, c)
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, len(stream) - 1, size=n_points) + 1 + c
    f64 = dict(dtype=torch.float64, device=device)
    S1, S2, Sy = torch.zeros(P, **f64), torch.zeros(P, P, **f64), torch.zeros(V, P, **f64)
    shift = None
    for a in range(0, n_points, batch):
        p = pos[a:a + batch]
        ids = torch.from_numpy(context_ids(padded, p, c)).to(device)
        y = torch.from_numpy(padded[p].astype(np.int64)).to(device)
        f = feats.phi(ids)
        if shift is None:
            shift = f.mean(0)
        f = f - shift
        S1 += f.sum(0).double()
        S2 += (f.T @ f).double()
        Sy.index_put_((y,), f.double(), accumulate=True)  # deterministic under deterministic mode
    py = np.bincount(padded[pos].astype(np.int64), minlength=V) / n_points
    mu = (S1 / n_points).cpu().numpy()
    C = (S2 / n_points).cpu().numpy() - np.outer(mu, mu)
    Cy = (Sy / n_points).cpu().numpy().T - np.outer(mu, py)
    return shift.double().cpu().numpy() + mu, C, Cy, py


def inv_sqrt(C, eps_rel):
    """(C + eps I)^{-1/2}, with eps = eps_rel * mean eigenvalue. float64, CPU."""
    w, Q = np.linalg.eigh(C)
    eps = eps_rel * float(np.trace(C)) / len(C)
    R = (Q / np.sqrt(np.maximum(w, 0.0) + eps)) @ Q.T
    return R, {"eps": eps, "eig_min": float(w[0]), "eig_max": float(w[-1]),
               "n_eig_below_eps": int((w < eps).sum())}


def cca_basis(C, Cy, py, eps_rel):
    """R = (C + eps I)^{-1/2} and the SVD U S Vt of R C_phi,y diag(p)^{-1/2}.

    The layer for width d is W1 = R @ U[:, :d]. The token side of the same SVD is
    cca_target(Vt, py, d): v_i(y) = Vt[i, y] / sqrt(p_y), whitened under p by construction.
    """
    R, info = inv_sqrt(C, eps_rel)
    keep = py > 0
    U, S, Vt = np.linalg.svd(R @ (Cy[:, keep] / np.sqrt(py[keep])), full_matrices=False)
    Vfull = np.zeros((len(Vt), len(py)))
    Vfull[:, keep] = Vt
    return R, U, S, Vfull, info


def cca_target(Vt, py, d):
    """(V, d) token embedding from the right singular vectors: sum_y p_y v v^T = I and
    sum_y p_y v = 0 (rows of Vt are orthogonal to sqrt(p) because phi is centered).
    With this target, ridge from h = W1^T (phi - m) recovers B = diag(S[:d]) (up to eps),
    and the ratio decoder becomes the truncated CCA reconstruction
    p(y | ctx) = p_y (1 + sum_i S_i h_i v_i(y))."""
    keep = py > 0
    v = np.zeros((len(py), d))
    v[keep] = Vt[:d, keep].T / np.sqrt(py[keep])[:, None]
    return v


def random_basis(P, d, seed):
    """Random orthonormal (P, d), the same-architecture control for U[:, :d]."""
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((P, d)))
    return Q


# ---------------------------------------------------------------- JEPA-ridge head

def whiten_target(E, p):
    """Center and whiten token embeddings under the measure p: sum p u = 0, sum p u u^T = I."""
    u = E - p @ E
    w, Q = np.linalg.eigh((u * p[:, None]).T @ u)
    return u @ (Q / np.sqrt(w)) @ Q.T


def ridge_from_stats(W, C, Cy, py, u, lam):
    """Ridge from h = W^T (phi - m) to u(s_t), written in terms of phi statistics:
    E[h h^T] = W^T C W and E[h u^T] = W^T C_phi,y u, since u(s_t) = onehot(s_t)^T u.
    Returns B (d, k_t) and the intercept c0 = E[u(s_t)]."""
    Chh = W.T @ C @ W
    Chu = W.T @ Cy @ u
    B = np.linalg.solve(Chh + lam * np.eye(len(Chh)), Chu)
    return B, py @ u


class RatioDecoder(nn.Module):
    """p(v | ctx) proportional to p_v * max(1 + u_hat . u(v), delta).

    If u is a complete basis whitened under p, E[u(s_t) | ctx] . u(v) = P(v | ctx) / p_v - 1,
    so this decoder has no fitted parameters. delta only guards against negative mass.
    """

    def __init__(self, B, c0, u, logp, delta):
        super().__init__()
        for name, t in [("B", B), ("c0", c0), ("u", u), ("logp", logp)]:
            self.register_buffer(name, torch.as_tensor(t, dtype=torch.float32))
        self.delta = delta

    def scores(self, h):
        return (h @ self.B + self.c0) @ self.u.T

    def forward(self, h):
        return self.logp + torch.log(torch.clamp(1.0 + self.scores(h), min=self.delta))


class ScaledDecoder(RatioDecoder):
    """logit_v = beta * u_hat . u(v) + log p_v, with one fitted scalar beta."""

    def __init__(self, B, c0, u, logp, beta):
        super().__init__(B, c0, u, logp, delta=0.0)
        self.beta = beta

    def forward(self, h):
        return self.logp + self.beta * self.scores(h)
