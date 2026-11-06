"""Mahalanobis mixture block (README Stage 3).

A diagonal-Gaussian mixture whose deployed forward pass is a Linear layer on
[z^2, z] followed by softmax. Its logits are exactly
    log pi_k + log N(z; mu_k, diag(var_k)),
including the log-det and mixing weights, with no temperature. The EM E-step
calls the same forward, so fit and deployment compute the same quantity.
"""
import math

import torch
import torch.nn as nn


class DiagGaussianMixture(nn.Module):
    def __init__(self, K, D):
        super().__init__()
        self.K, self.D = K, D
        self.register_buffer("mu", torch.zeros(K, D, dtype=torch.float64))
        self.register_buffer("var", torch.ones(K, D, dtype=torch.float64))
        self.register_buffer("log_pi", torch.full((K,), -math.log(K), dtype=torch.float64))
        self.lin = nn.Linear(2 * D, K)
        self.lin.requires_grad_(False)
        self.sync()

    @torch.no_grad()
    def sync(self):
        """Write (pi, mu, var), held in float64, into the deployed Linear layer."""
        prec = 1.0 / self.var
        W = torch.cat([-0.5 * prec, self.mu * prec], dim=1)
        b = (self.log_pi - 0.5 * (self.mu ** 2 * prec).sum(1)
             - 0.5 * self.var.log().sum(1) - 0.5 * self.D * math.log(2 * math.pi))
        self.lin.weight.copy_(W.to(self.lin.weight.dtype))
        self.lin.bias.copy_(b.to(self.lin.bias.dtype))

    def log_joint(self, z):
        """log pi_k + log N(z; mu_k, var_k), shape (N, K)."""
        return self.lin(torch.cat([z * z, z], dim=-1))

    def forward(self, z):
        """Responsibilities r_k(z) = p(k | z). This is the deployed forward."""
        return torch.softmax(self.log_joint(z), dim=-1)


def reference_responsibilities(z, mu, var, log_pi):
    """Textbook GMM posterior in float64, computed directly from (z - mu)^2. Test oracle."""
    z, mu, var, log_pi = (t.double() for t in (z, mu, var, log_pi))
    d2 = ((z[:, None, :] - mu[None]) ** 2 / var[None]).sum(-1)
    logp = log_pi[None] - 0.5 * (d2 + var.log().sum(1)[None] + z.shape[1] * math.log(2 * math.pi))
    return torch.softmax(logp, dim=-1)


@torch.no_grad()
def kmeans_pp(X, K, gen):
    """k-means++ seeding on X (M, D); returns (K, D)."""
    M = X.shape[0]
    centers = [X[torch.randint(M, (1,), generator=gen, device="cpu").item()]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, K):
        i = torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=gen).item()
        centers.append(X[i])
        d2 = torch.minimum(d2, ((X - X[i]) ** 2).sum(1))
    return torch.stack(centers)


@torch.no_grad()
def em_pass(gmm, batches):
    """One E-step over all batches using gmm.forward's logits; M-step sufficient
    statistics accumulated in float64. Never materializes (N, K, D)."""
    K, D = gmm.K, gmm.D
    dev = gmm.mu.device
    Nk = torch.zeros(K, dtype=torch.float64, device=dev)
    Sz = torch.zeros(K, D, dtype=torch.float64, device=dev)
    Szz = torch.zeros(K, D, dtype=torch.float64, device=dev)
    ll, n = 0.0, 0
    for z in batches():
        lj = gmm.log_joint(z)
        lse = torch.logsumexp(lj, dim=-1, keepdim=True)
        r = torch.exp(lj - lse)
        Nk += r.sum(0).double()
        Sz += (r.T @ z).double()
        Szz += (r.T @ (z * z)).double()
        ll += lse.double().sum().item()
        n += z.shape[0]
    return Nk, Sz, Szz, ll / n, n


@torch.no_grad()
def m_step(gmm, Nk, Sz, Szz, n, var_floor, min_count, reseed_points, gen):
    """Closed-form M-step with a variance floor. Components with Nk < min_count are
    reseeded at random data points with unit variance. Returns #reseeded."""
    safe = Nk.clamp_min(1e-12)[:, None]
    mu = Sz / safe
    var = (Szz / safe - mu ** 2).clamp_min(var_floor)
    dead = Nk < min_count
    n_dead = int(dead.sum())
    if n_dead:
        pick = torch.randint(reseed_points.shape[0], (n_dead,), generator=gen).to(mu.device)
        mu[dead] = reseed_points[pick].double()
        var[dead] = 1.0
    pi = torch.where(dead, torch.full_like(Nk, min_count), Nk)
    gmm.mu.copy_(mu)
    gmm.var.copy_(var)
    gmm.log_pi.copy_((pi / pi.sum()).log())
    gmm.sync()
    return n_dead
