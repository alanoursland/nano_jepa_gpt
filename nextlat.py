"""NextLat auxiliary loss (report 008, E1; Teoh et al., arXiv:2511.05963).

A latent dynamics model p_psi predicts the next final-layer hidden state from the current one and
the next token, rolled out d steps with teacher-forced tokens:

  h^_{t+i} = h^_{t+i-1} + f_psi(LN([h^_{t+i-1}; e(x_{t+i})])),   h^_t = h_t
  L_next-h = (1/d) sum_i SmoothL1(sg[h_{t+i}], h^_{t+i})
  L_KL     = (1/d) sum_i KL(p(. | sg[h_{t+i}]) || p(. | h^_{t+i})),   output head frozen
  L        = CE + lam_h * L_next-h + lam_kl * L_KL

As in the paper (Appendix C): f_psi is a 3-layer GELU MLP; the targets are stop-gradient, so the
aux gradient reaches the model only through h_t (and the token embedding e). h is taken after
ln_f, so head(h) gives the model's own logits. The predictor is used only in training; the model
it trains is the same shape as E0.

Control (report 008, "multi-token prediction"): `mtp_loss` trains the same MLP, without the
next-token input, to predict the token k ahead (default k = 2) directly from h_t, by CE through
the same frozen head. Same architecture, same gradient path (through h_t only); the only change
is the target: a token instead of a latent. It separates "predicting latents" from "any
future-prediction auxiliary loss".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentDynamics(nn.Module):
    def __init__(self, d_model, hidden, n_layers=3, with_token=True):
        super().__init__()
        d_in = (2 if with_token else 1) * d_model
        self.ln = nn.LayerNorm(d_in, bias=False)
        dims = [d_in] + [hidden] * (n_layers - 1) + [d_model]
        self.layers = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        for lin in self.layers:
            nn.init.normal_(lin.weight, 0.0, 0.02)
        nn.init.zeros_(self.layers[-1].weight)  # starts as the identity map h^_{t+1} = h_t

    def forward(self, h, e=None):
        x = self.ln(h if e is None else torch.cat([h, e], -1))
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = F.gelu(x)
        return h + x


def nextlat_losses(model, dyn, idx, logits, h, d):
    """(L_next-h, L_KL) for one batch. idx: (B, T) inputs; logits, h: the model's outputs on idx.

    Starts are t = 0 .. T-1-d, so every rollout step has a target inside the window.
    """
    T = idx.shape[1]
    n = T - d
    W = model.head.weight.detach()
    hh, l_h, l_kl = h[:, :n], 0.0, 0.0
    for i in range(1, d + 1):
        hh = dyn(hh, model.tok(idx[:, i:n + i]))
        tgt = h[:, i:n + i].detach()
        l_h = l_h + F.smooth_l1_loss(hh.float(), tgt.float())
        logp_tgt = F.log_softmax(logits[:, i:n + i].detach().float(), -1)
        logp_hat = F.log_softmax(F.linear(hh, W).float(), -1)
        l_kl = l_kl + (logp_tgt.exp() * (logp_tgt - logp_hat)).sum(-1).mean()
    return l_h / d, l_kl / d


def mtp_loss(model, head_mlp, tok, h, k=2):
    """CE of predicting token t + k from h_t (the control). tok: (B, T + 1), the batch with targets;
    h: (B, T), the model's final hidden states on tok[:, :-1]. Starts are t = 0 .. T-k."""
    T = h.shape[1]
    hh = head_mlp(h[:, :T - k + 1])
    logits = F.linear(hh, model.head.weight.detach()).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tok[:, k:T + 1].reshape(-1))
