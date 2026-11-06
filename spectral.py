"""Stage 1: spectral token embeddings (2610.39302, Prop. 1).

Kernel here is the *bad-view* (same-document) kind: symmetric window
co-occurrence inside one story. E(u) = (v_1(u), ..., v_k(u)) / sqrt(p(u)),
where v_i are the top non-trivial eigenvectors of D^-1/2 A D^-1/2 and p is the
degree measure of A itself (not separately smoothed frequencies).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from data import EOT_ID


def window_cooccurrence(stream, V, window):
    """A[u, v] = #{(t, t+d): 1 <= d <= window, same story, s_t = u, s_t+d = v} + transpose."""
    s = stream.astype(np.int64)
    story = np.cumsum(s == EOT_ID)
    A = np.zeros(V * V, dtype=np.float64)
    for d in range(1, window + 1):
        same = story[:-d] == story[d:]
        A += np.bincount(s[:-d][same] * V + s[d:][same], minlength=V * V)
    A = A.reshape(V, V)
    return A + A.T


def spectral_embedding(A, k, reg=0.0):
    """Returns E (V, k) float64, info dict. Tokens outside the giant component get E = 0.

    reg > 0 adds a uniform background A + reg * mean_degree / V * 11^T (regularized
    spectral clustering). Every degree grows by reg * mean_degree, the graph becomes
    connected, and p is the degree measure of the regularized graph. Explicit here
    because V is small and A is already dense.
    """
    V = A.shape[0]
    if reg > 0:
        A = A + reg * A.sum() / V / V
    deg_all = A.sum(1)
    n_comp, labels = connected_components(sp.csr_matrix(A > 0), directed=False)
    sizes = np.bincount(labels)
    # isolated zero-degree vertices are their own components; the giant one is the largest
    giant = labels == np.argmax(sizes)
    idx = np.flatnonzero(giant)
    Ag = A[np.ix_(idx, idx)]
    deg = Ag.sum(1)
    p = deg / deg.sum()
    dis = 1.0 / np.sqrt(deg)
    K = dis[:, None] * Ag * dis[None, :]
    evals, evecs = np.linalg.eigh(K)              # float64, CPU, ascending
    evals, evecs = evals[::-1], evecs[:, ::-1]
    assert abs(evals[0] - 1.0) < 1e-8, evals[:3]
    assert evals[1] < 1.0 - 1e-8, "lambda=1 has multiplicity > 1 inside the giant component"
    Eg = evecs[:, 1:k + 1] / np.sqrt(p)[:, None]
    E = np.zeros((V, k))
    E[idx] = Eg
    C = (Eg * p[:, None]).T @ Eg
    info = {
        "n_components": int(n_comp),
        "giant_size": int(idx.size),
        "outside_giant": int(V - idx.size),
        "outside_giant_zero_degree": int(np.sum(deg_all[~giant] == 0)),
        "lambda_top": evals[:6].round(6).tolist(),
        "lambda_k": float(evals[k]),
        "lambda_min": float(evals[-1]),
        "whiten_err_max": float(np.abs(C - np.eye(k)).max()),
        "mean_err_max": float(np.abs(p @ Eg).max()),
    }
    return E, p, idx, info
