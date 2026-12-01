"""Dense Future-Span Distance-JEPA and matched Cosine-JEPA control (report 012).

Predicts an in-sequence future hidden state h_{t+W} (same story, no EOT crossing) from h_t
through a shared prototype-distance head or a parameter-matched linear cosine head:

  z_s = P_psi(h_t),   z_t = h_{t+W}    (both post-ln_f)

1. Distance head (`DistHead`, Oursland 2410.19352 / 2512.24780 / 2601.06478):
   Squared isotropic Mahalanobis distance normalized by width:
     D_j(z) = ||z - mu_j||^2 / d    (small = strong match)

   - mode="bernoulli" (radius-shifted energy logistic, singularity-free Candidate B):
       u_j(z) = (beta_j - D_j(z)) / (2 * tau),   a_j(z) = sigmoid(u_j(z))
       L_align = mean Bernoulli_KL(sg[a(z_t)] || a(z_s))
       Gradient wrt D_j(z_s) is exactly (q_j - a_j) / (2 * tau): bounded everywhere,
       zero when non-matching (q_j = a_j = 0), attracts on close matches (q_j > a_j).
       Volume control on a in (0, 1)^K (naturally bounded; no unit normalization):
         L_var = -mean_j log(Var(a_j) + eps)
         L_tc  = sum_{j != k} Corr(a_j, a_k)^2 / K

   - mode="categorical" (Candidate A mixture responsibilities + simplex InfoMax):
       r(z) = softmax(-D(z) / (2 * tau))
       L_align = mean KL(sg[r(z_t)] || r(z_s))
       Volume control (normalized to [0, 1]):
         L_var = (log K - H(mean_i r_i)) / log K    (marginal occupancy)
         L_tc  = mean_i H(r_i) / log K              (assignment sharpness)

2. Matched-head Cosine control (`CosineHead`):
   Exact same parameter count (K * d + K) as DistHead, mapping z -> Linear(d, K)(z),
   with 1 - cos(proj(z_s), sg[proj(z_t)]) + unit-sphere variance & decorrelation.

Because pairs are sampled densely across sequences (N = B * n_per_seq >> K, e.g. 1024 >> 128),
volume-control covariance estimates are full-rank and low-noise, and the objective shapes
the working residual stream directly without colliding with CE's closing-EOT reset.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import EOT_ID
from nextlat import LatentDynamics


def sample_future_pairs(tok, h, horizon=8, n_per_seq=16, generator=None):
    """Sample same-story (h_t, h_{t+horizon}) pairs from a batch.

    tok: (B, T) input token ids (same length as h).
    h:   (B, T, d) hidden states (post-ln_f).
    Excludes any t where EOT occurs in tok[:, t+1 : t+horizon+1], so context and target
    always belong to the same story. Returns (h_ctx, h_tgt) of shape (N, d).
    """
    B, T, _ = h.shape
    L = T - horizon
    assert L > 0, f"sequence length {T} must exceed horizon {horizon}"
    # valid[b, t] is True iff no EOT in tok[b, t+1 .. t+horizon]
    is_eot = (tok == EOT_ID).to(torch.int32)
    cs = torch.cat([torch.zeros(B, 1, dtype=torch.int32, device=tok.device), is_eot.cumsum(dim=1)], dim=1)
    # count of EOTs in [t+1, t+horizon] inclusive = cs[:, t+horizon+1] - cs[:, t+1]
    eots_between = cs[:, horizon + 1:L + horizon + 1] - cs[:, 1:L + 1]
    valid = eots_between == 0  # (B, L)

    # Sample up to n_per_seq valid positions per sequence using random priorities
    scores = torch.rand(B, L, device=tok.device, generator=generator)
    scores = scores.masked_fill(~valid, -1.0)
    k = min(n_per_seq, L)
    vals, idx = scores.topk(k, dim=1)
    keep = vals >= 0.0  # (B, k)
    b_idx = torch.arange(B, device=tok.device)[:, None].expand_as(idx)[keep]
    t_idx = idx[keep]
    return h[b_idx, t_idx], h[b_idx, t_idx + horizon]


def bernoulli_kl_from_logits(u_s, u_t):
    """Mean KL(sigmoid(sg[u_t]) || sigmoid(u_s)), numerically stable in float32."""
    with torch.autocast(u_s.device.type, enabled=False):
        us, ut = u_s.float(), u_t.detach().float()
        q = torch.sigmoid(ut)
        bce = F.binary_cross_entropy_with_logits(us, q, reduction="none")
        # entropy of q: -q log q - (1-q) log(1-q) = softplus(ut) - q * ut
        ent = F.softplus(ut) - q * ut
        return (bce - ent).clamp_min(0.0).mean()


def compat_volume_terms(a, eps=1e-8):
    """(variance, decorrelation) on bounded compatibilities a (N, K) in (0, 1).

    Always float32. Returns (-mean_j log(Var(a_j) + eps), sum_{j!=k} Corr(a_j, a_k)^2 / K).
    """
    with torch.autocast(a.device.type, enabled=False):
        x = a.float()
        x = x - x.mean(0, keepdim=True)
        n = max(x.shape[0] - 1, 1)
        var = x.pow(2).sum(0) / n
        std = (var + eps).sqrt()
        corr = (x.T @ x / n) / (std[:, None] * std[None, :])
        off = corr - torch.diag(corr.diag())
        return -torch.log(var + eps).mean(), off.pow(2).sum() / x.shape[1]


def sphere_volume_terms(z, eps=1e-12):
    """Unit-sphere (variance, decorrelation) on z (N, K), float32 (matches llmjepa.volume_terms)."""
    with torch.autocast(z.device.type, enabled=False):
        u = F.normalize(z.float(), dim=-1)
        u = u - u.mean(0, keepdim=True)
        n = max(u.shape[0] - 1, 1)
        var = u.pow(2).sum(0) / n
        std = (var + eps).sqrt()
        corr = (u.T @ u / n) / (std[:, None] * std[None, :])
        off = corr - torch.diag(corr.diag())
        return -torch.log(var + eps).mean(), off.pow(2).sum() / u.shape[1]


def _rms_norm(x, eps=1e-8):
    """Parameter-free RMS normalization: mean(x^2, dim=-1) == 1 (||x||^2 / d == 1)."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class DistHead(nn.Module):
    """Shared Mahalanobis prototype head (isotropic Sigma = d * I, learned prototypes mu).

    Parameters: mu (K, d) and beta (K,) -> K * (d + 1) total.
    norm_mode:
      - "none":  raw z and mu (report 012)
      - "rms_z": RMS-normalize z only (decouples ln_f scale while keeping free prototype radii)
      - "rms":   RMS-normalize both z and mu (D_j in [0, 4], strictly prevents radial scale juicing)
    """

    def __init__(self, d_model, n_proto=128, tau=0.05, mode="bernoulli", init_beta=1.9, norm_mode="none"):
        super().__init__()
        assert mode in ("bernoulli", "categorical")
        assert norm_mode in ("none", "rms_z", "rms")
        self.d_model = d_model
        self.n_proto = n_proto
        self.tau = tau
        self.mode = mode
        self.norm_mode = norm_mode
        # Initialize prototypes with unit RMS (matching ln_f output scale)
        mu = torch.randn(n_proto, d_model)
        mu = mu / mu.pow(2).mean(dim=-1, keepdim=True).sqrt()
        self.mu = nn.Parameter(mu)
        self.beta = nn.Parameter(torch.full((n_proto,), float(init_beta)))

    def distances(self, z):
        """Squared Mahalanobis distance normalized by d: D_j(z) = ||z - mu_j||^2 / d, float32."""
        with torch.autocast(z.device.type, enabled=False):
            zf = z.float()
            mf = self.mu.float()
            if self.norm_mode in ("rms_z", "rms"):
                zf = _rms_norm(zf)
            if self.norm_mode == "rms":
                mf = _rms_norm(mf)
            d2 = torch.cdist(zf, mf).pow(2) / self.d_model
            return d2

    def logits(self, z):
        d2 = self.distances(z)
        if self.mode == "bernoulli":
            return (self.beta.float()[None, :] - d2) / (2.0 * self.tau)
        return -d2 / (2.0 * self.tau)

    def compat(self, z):
        u = self.logits(z)
        return torch.sigmoid(u) if self.mode == "bernoulli" else torch.softmax(u, dim=-1)


class CosineHead(nn.Module):
    """Parameter-matched linear projection head: K * (d + 1) params, same as DistHead."""

    def __init__(self, d_model, n_proto=128):
        super().__init__()
        self.proj = nn.Linear(d_model, n_proto, bias=True)
        nn.init.normal_(self.proj.weight, 0.0, 1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.proj.bias)

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            return self.proj(z.float())


class FutureJEPA(nn.Module):
    """Predictor MLP + shared readout head (DistHead or parameter-matched CosineHead)."""

    def __init__(self, d_model, hidden, head_type="dist_bern", n_proto=128, tau=0.05, init_beta=1.9, norm_mode="none"):
        super().__init__()
        self.head_type = head_type
        self.norm_mode = norm_mode
        self.pred = LatentDynamics(d_model, hidden, with_token=False)
        if head_type == "dist_bern":
            self.head = DistHead(d_model, n_proto=n_proto, tau=tau, mode="bernoulli",
                                 init_beta=init_beta, norm_mode=norm_mode)
        elif head_type == "dist_cat":
            self.head = DistHead(d_model, n_proto=n_proto, tau=tau, mode="categorical",
                                 init_beta=init_beta, norm_mode=norm_mode)
        elif head_type == "cosine":
            self.head = CosineHead(d_model, n_proto=n_proto)
        else:
            raise ValueError(head_type)

    def losses(self, h_ctx, h_tgt, eps=1e-8):
        """Returns (l_align, l_var, l_tc) in float32.

        Stop-gradient is applied to the alignment target only; volume control receives
        gradients through both predicted and target views so prototypes stay alive and spread.
        """
        z_s = self.pred(h_ctx)
        z_t = h_tgt
        with torch.autocast(z_s.device.type, enabled=False):
            if self.head_type == "dist_bern":
                u_s = self.head.logits(z_s)
                u_t = self.head.logits(z_t)
                l_align = bernoulli_kl_from_logits(u_s, u_t)
                a_s, a_t = torch.sigmoid(u_s), torch.sigmoid(u_t)
                vs, cs = compat_volume_terms(a_s, eps=eps)
                vt, ct = compat_volume_terms(a_t, eps=eps)
                return l_align, 0.5 * (vs + vt), 0.5 * (cs + ct)

            if self.head_type == "dist_cat":
                u_s = self.head.logits(z_s)
                u_t = self.head.logits(z_t)
                logp_s = F.log_softmax(u_s, dim=-1)
                logp_t = F.log_softmax(u_t, dim=-1)
                q = logp_t.detach().exp()
                l_align = (q * (logp_t.detach() - logp_s)).sum(-1).clamp_min(0.0).mean()
                # InfoMax volume control on simplex: (marginal entropy deficit, conditional entropy)
                logK = math.log(self.head.n_proto)
                r_s, r_t = logp_s.exp(), logp_t.exp()
                def simplex_vc(r, logp):
                    r_bar = r.mean(0)
                    h_marg = -(r_bar * torch.log(r_bar + eps)).sum()
                    h_cond = -(r * logp).sum(-1).mean()
                    return (logK - h_marg) / logK, h_cond / logK
                vs, cs = simplex_vc(r_s, logp_s)
                vt, ct = simplex_vc(r_t, logp_t)
                return l_align, 0.5 * (vs + vt), 0.5 * (cs + ct)

            # cosine control
            p_s = self.head(z_s)
            p_t = self.head(z_t)
            l_align = 1.0 - F.cosine_similarity(p_s, p_t.detach(), dim=-1).mean()
            vs, cs = sphere_volume_terms(p_s)
            vt, ct = sphere_volume_terms(p_t)
            return l_align, 0.5 * (vs + vt), 0.5 * (cs + ct)
