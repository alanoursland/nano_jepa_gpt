"""Gate: deployed-forward responsibilities == EM E-step responsibilities == GMM posterior."""
import torch

from model import DiagGaussianMixture, em_pass, m_step, reference_responsibilities


def random_gmm(K, D, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    gmm = DiagGaussianMixture(K, D).to(dtype)
    gmm.mu.copy_(torch.randn(K, D, generator=g, dtype=torch.float64))
    gmm.var.copy_(torch.rand(K, D, generator=g, dtype=torch.float64) * 2 + 0.05)
    pi = torch.rand(K, generator=g, dtype=torch.float64) + 0.1
    gmm.log_pi.copy_((pi / pi.sum()).log())
    gmm.sync()
    return gmm, g


def test_forward_is_gmm_posterior_float64():
    gmm, g = random_gmm(K=17, D=9, dtype=torch.float64)
    z = torch.randn(500, 9, generator=g, dtype=torch.float64) * 1.5
    r_fwd = gmm(z)
    r_ref = reference_responsibilities(z, gmm.mu, gmm.var, gmm.log_pi)
    assert torch.allclose(r_fwd, r_ref, atol=1e-10, rtol=0)


def test_forward_is_gmm_posterior_float32():
    gmm, g = random_gmm(K=64, D=32, dtype=torch.float32)
    z = torch.randn(2000, 32, generator=g).float()
    r_fwd = gmm(z).double()
    r_ref = reference_responsibilities(z, gmm.mu, gmm.var, gmm.log_pi)
    assert (r_fwd - r_ref).abs().max() < 1e-4


def test_estep_uses_forward_responsibilities():
    """em_pass's Nk/Sz/Szz must equal sums over the deployed forward's r."""
    gmm, g = random_gmm(K=11, D=5, dtype=torch.float64)
    z = torch.randn(300, 5, generator=g, dtype=torch.float64)
    chunks = lambda: iter([z[:100], z[100:250], z[250:]])
    Nk, Sz, Szz, _, n = em_pass(gmm, chunks)
    r = gmm(z)
    assert n == 300
    assert torch.allclose(Nk, r.sum(0), atol=1e-10)
    assert torch.allclose(Sz, r.T @ z, atol=1e-10)
    assert torch.allclose(Szz, r.T @ (z * z), atol=1e-10)


def test_em_loglik_nondecreasing():
    g = torch.Generator().manual_seed(1)
    centers = torch.randn(4, 3, generator=g, dtype=torch.float64) * 4
    z = (centers[torch.randint(4, (2000,), generator=g)]
         + torch.randn(2000, 3, generator=g, dtype=torch.float64))
    gmm = DiagGaussianMixture(4, 3).double()
    gmm.mu.copy_(z[:4])
    gmm.sync()
    batches = lambda: iter(z.split(512))
    lls = []
    for _ in range(15):
        Nk, Sz, Szz, ll, n = em_pass(gmm, batches)
        lls.append(ll)
        assert m_step(gmm, Nk, Sz, Szz, n, var_floor=1e-6, min_count=0.0,
                      reseed_points=z, gen=g) == 0
    assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:])), lls
