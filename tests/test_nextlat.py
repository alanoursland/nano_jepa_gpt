import torch
import torch.nn.functional as F

from gpt import GPT, GPTConfig
from nextlat import LatentDynamics, mtp_loss, nextlat_losses


def _tiny(T=8):
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=11, block_size=T, n_layer=2, n_head=2, d_model=16))
    return m, LatentDynamics(16, 24)


def _perturb(dyn):
    with torch.no_grad():  # move off the zero-init identity so every path is exercised
        for p in dyn.parameters():
            p.add_(0.1 * torch.randn_like(p))


def test_return_hidden_gives_logits_through_head():
    m, _ = _tiny()
    x = torch.randint(0, 11, (2, 8))
    logits, h = m(x, return_hidden=True)
    assert torch.allclose(logits, m(x))
    assert torch.allclose(logits, m.head(h))


def test_dynamics_starts_as_identity():
    _, dyn = _tiny()
    h, e = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    assert torch.equal(dyn(h, e), h)


def test_zero_weight_gives_ce_gradients():
    m, dyn = _tiny()
    _perturb(dyn)
    x = torch.randint(0, 11, (2, 9))
    grads = []
    for lam in [None, 0.0]:
        m.zero_grad()
        logits, h = m(x[:, :-1], return_hidden=True)
        loss = F.cross_entropy(logits.reshape(-1, 11), x[:, 1:].reshape(-1))
        if lam is not None:
            l_h, l_kl = nextlat_losses(m, dyn, x[:, :-1], logits, h, 2)
            loss = loss + lam * l_h + lam * l_kl
        loss.backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    for a, b in zip(*grads):
        assert torch.equal(a, b)


def test_targets_and_head_get_no_gradient():
    m, dyn = _tiny()
    _perturb(dyn)
    x = torch.randint(0, 11, (2, 8))
    for d in [1, 3]:
        logits, h = m(x, return_hidden=True)
        logits.retain_grad()
        h.retain_grad()
        l_h, l_kl = nextlat_losses(m, dyn, x, logits, h, d)
        m.zero_grad()
        (l_h + l_kl).backward()
        assert logits.grad is None or logits.grad.abs().max() == 0  # KL target is detached
        # only starts t = 0 .. T-1-d feed the rollout; later positions are targets only
        assert h.grad[:, 8 - d:].abs().max() == 0
        assert h.grad[:, :8 - d].abs().max() > 0
        # the head is frozen in the KL term; its tied weight still gets gradient as the token embedding e
        m.zero_grad()
        nextlat_losses(m, dyn, x, logits.detach(), h.detach(), d)[1].backward()
        emb_grad = m.tok.weight.grad
        used = torch.zeros(11, dtype=torch.bool)
        used[x[:, 1:].unique()] = True
        assert emb_grad[~used].abs().max() == 0


def test_kl_matches_reference():
    m, dyn = _tiny()
    _perturb(dyn)
    x = torch.randint(0, 11, (2, 8))
    with torch.no_grad():
        logits, h = m(x, return_hidden=True)
        _, l_kl = nextlat_losses(m, dyn, x, logits, h, 1)
        hh = dyn(h[:, :7], m.tok(x[:, 1:]))
        ref = F.kl_div(F.log_softmax(m.head(hh), -1), F.log_softmax(logits[:, 1:], -1),
                       log_target=True, reduction="none").sum(-1).mean()
    assert torch.allclose(l_kl, ref, atol=1e-6)


def test_mtp_targets_are_k_ahead_and_head_frozen():
    m, _ = _tiny()
    mlp = LatentDynamics(16, 24, with_token=False)
    _perturb(mlp)
    tok = torch.randint(0, 11, (2, 9))
    logits, h = m(tok[:, :-1], return_hidden=True)
    for k in [2, 3]:
        loss = mtp_loss(m, mlp, tok, h, k)
        ref = F.cross_entropy(m.head(mlp(h[:, :8 - k + 1])).reshape(-1, 11), tok[:, k:].reshape(-1))
        assert torch.allclose(loss, ref, atol=1e-6)
    m.zero_grad()
    mtp_loss(m, mlp, tok, h.detach(), 2).backward()
    assert m.head.weight.grad is None or m.head.weight.grad.abs().max() == 0


def test_mtp_zero_weight_gives_ce_gradients():
    m, _ = _tiny()
    mlp = LatentDynamics(16, 24, with_token=False)
    _perturb(mlp)
    tok = torch.randint(0, 11, (2, 9))
    grads = []
    for lam in [None, 0.0]:
        m.zero_grad()
        logits, h = m(tok[:, :-1], return_hidden=True)
        loss = F.cross_entropy(logits.reshape(-1, 11), tok[:, 1:].reshape(-1))
        if lam is not None:
            loss = loss + lam * mtp_loss(m, mlp, tok, h, 2)
        loss.backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    for a, b in zip(*grads):
        assert torch.equal(a, b)
