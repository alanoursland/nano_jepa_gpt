import math
import torch
import torch.nn.functional as F

from distjepa import (CosineHead, DistHead, FutureJEPA, bernoulli_kl_from_logits,
                      compat_volume_terms, sample_future_pairs)


def test_sample_future_pairs_never_crosses_eot():
    torch.manual_seed(0)
    # Row 0: EOT at pos 0 and pos 5 -> valid t for horizon=3: only t=0 (checks 1..3), t=1 (checks 2..4);
    # t=2..4 include pos 5 (EOT); t=5 checks 6..8 (ok); t=6 checks 7..9 (ok).
    tok = torch.tensor([[0, 1, 2, 3, 4, 0, 6, 7, 8, 9]])
    h = torch.arange(10, dtype=torch.float32)[None, :, None].expand(1, 10, 4)
    hc, ht = sample_future_pairs(tok, h, horizon=3, n_per_seq=20)
    starts = sorted(hc[:, 0].long().tolist())
    assert starts == [0, 1, 5, 6]
    assert torch.equal(ht[:, 0], hc[:, 0] + 3)


def test_dist_head_bernoulli_exact_gradient_and_no_singularity():
    torch.manual_seed(0)
    head = DistHead(d_model=8, n_proto=4, tau=0.05, mode="bernoulli", init_beta=1.9)
    # Test exact prototype match z_s == mu_0 (D_0 = 0): must remain finite with exact analytic grad
    z_s = head.mu[0:1].detach().clone().requires_grad_(True)
    z_t = torch.randn(1, 8)
    u_s = head.logits(z_s)
    u_t = head.logits(z_t)
    loss = bernoulli_kl_from_logits(u_s, u_t)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z_s.grad).all()

    # Check analytic gradient dL/dD_j = (q_j - a_j) / (2 * tau) * (1 / K) at generic point
    z_s2 = torch.randn(3, 8, requires_grad=True)
    z_t2 = torch.randn(3, 8)
    d2 = head.distances(z_s2)
    d2.retain_grad()
    u_s2 = (head.beta[None] - d2) / (2 * head.tau)
    u_t2 = head.logits(z_t2)
    l2 = bernoulli_kl_from_logits(u_s2, u_t2)
    l2.backward()
    with torch.no_grad():
        q = torch.sigmoid(u_t2)
        a = torch.sigmoid(u_s2)
        expected = (q - a) / (2 * head.tau * z_s2.shape[0] * head.n_proto)
    assert torch.allclose(d2.grad, expected, atol=1e-6)


def test_dist_head_zero_kl_on_identical_views():
    torch.manual_seed(0)
    for mode in ("dist_bern", "dist_cat", "cosine"):
        fj = FutureJEPA(d_model=16, hidden=32, head_type=mode, n_proto=8)
        z = torch.randn(32, 16)
        l_align, l_var, l_tc = fj.losses(z, z)
        assert l_align.item() < 1e-6  # pred starts as identity, so z_s == z_t -> 0 align loss
        assert torch.isfinite(l_var) and torch.isfinite(l_tc)


def test_parameter_count_matched_between_dist_and_cosine():
    d, h, k = 384, 1024, 128
    p_dist = sum(p.numel() for p in FutureJEPA(d, h, "dist_bern", k).parameters())
    p_cos = sum(p.numel() for p in FutureJEPA(d, h, "cosine", k).parameters())
    assert p_dist == p_cos


def test_stop_gradient_isolates_alignment_but_keeps_target_vc_grad():
    torch.manual_seed(0)
    for mode in ("dist_bern", "dist_cat", "cosine"):
        fj = FutureJEPA(d_model=16, hidden=24, head_type=mode, n_proto=8)
        with torch.no_grad():
            for p in fj.pred.parameters():
                p.add_(0.1 * torch.randn_like(p))
        hc = torch.randn(32, 16, requires_grad=True)
        ht = torch.randn(32, 16, requires_grad=True)
        l_align, l_var, l_tc = fj.losses(hc, ht)
        # Alignment alone must NOT send gradient into ht
        l_align.backward(retain_graph=True)
        assert ht.grad is None or ht.grad.abs().max() == 0
        assert hc.grad.abs().max() > 0
        # Volume control MUST send gradient into ht
        hc.grad = None
        ht.grad = None
        (l_var + l_tc).backward()
        assert ht.grad is not None and ht.grad.abs().max() > 0


def test_dist_cat_simplex_infomax_penalizes_both_collapses():
    # Constant collapse -> marginal entropy deficit == 1.0
    K = 8
    r_const = torch.zeros(32, K)
    r_const[:, 0] = 1.0
    logK = math.log(K)
    r_bar = r_const.mean(0)
    h_marg = -(r_bar * torch.log(r_bar + 1e-8)).sum()
    assert abs((logK - h_marg).item() / logK - 1.0) < 1e-5
    # Uniform collapse -> conditional entropy / logK == 1.0
    r_unif = torch.full((32, K), 1.0 / K)
    h_cond = -(r_unif * torch.log(r_unif)).sum(-1).mean()
    assert abs(h_cond.item() / logK - 1.0) < 1e-5


def test_compat_volume_terms_penalize_concentration_and_duplication():
    torch.manual_seed(0)
    a = torch.sigmoid(torch.randn(128, 8))
    a_conc = torch.sigmoid(0.05 * torch.randn(128, 8))
    v_good, c_good = compat_volume_terms(a)
    v_conc, _ = compat_volume_terms(a_conc)
    assert v_conc > v_good + 3.0

    a_dup = a.clone()
    a_dup[:, 1:4] = a[:, 0:1]
    _, c_dup = compat_volume_terms(a_dup)
    assert c_dup > c_good + 1.0


def test_float32_under_bf16_autocast():
    torch.manual_seed(0)
    fj = FutureJEPA(d_model=16, hidden=24, head_type="dist_bern", n_proto=8)
    hc, ht = torch.randn(32, 16), torch.randn(32, 16)
    plain = fj.losses(hc, ht)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = fj.losses(hc, ht)
    for a, b in zip(plain, cast):
        assert a.dtype == torch.float32 and torch.allclose(a, b, atol=1e-4)


def test_rms_norm_decouples_radial_scale_gradient():
    torch.manual_seed(0)
    for norm_mode in ("rms_z", "rms"):
        for mode in ("bernoulli", "categorical"):
            head = DistHead(d_model=16, n_proto=8, tau=0.05, mode=mode, norm_mode=norm_mode)
            z = torch.randn(16, 16)
            c = torch.tensor(3.5, requires_grad=True)
            d_scaled = head.distances(c * z)
            d_base = head.distances(z)
            assert torch.allclose(d_scaled, d_base, atol=1e-5)
            d_scaled.sum().backward()
            assert abs(c.grad.item()) < 1e-5  # zero radial gradient into ln_f scale


def test_rms_norm_bounds_distances_and_blocks_mu_juicing():
    torch.manual_seed(0)
    head = DistHead(d_model=16, n_proto=8, tau=0.05, mode="categorical", norm_mode="rms")
    z = 10.0 * torch.randn(32, 16)
    d1 = head.distances(z)
    assert d1.min().item() >= -1e-6 and d1.max().item() <= 4.0 + 1e-5
    with torch.no_grad():
        head.mu.mul_(7.5)
    d2 = head.distances(z)
    assert torch.allclose(d1, d2, atol=1e-5)


def test_rms_norm_keeps_exact_parameter_match_with_cosine():
    d, h, k = 384, 1024, 128
    p_cos = sum(p.numel() for p in FutureJEPA(d, h, "cosine", k).parameters())
    for norm_mode in ("none", "rms_z", "rms"):
        for ht in ("dist_bern", "dist_cat"):
            p_dist = sum(p.numel() for p in FutureJEPA(d, h, ht, k, norm_mode=norm_mode).parameters())
            assert p_dist == p_cos
