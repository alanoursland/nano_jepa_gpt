"""Phase 0 instrumentation tests (plan): equivalence, no-op patching, causality, head
reconstruction, and known patch effects, on a small random GPT on the CPU."""
import torch
import torch.nn.functional as F

from gpt import GPT, GPTConfig
from interpretability.hooks import head_contribution, run, sites
from interpretability.interventions import head_sweep, logit_diff, replace_head, replace_positions, residual_sweep


def tiny(T=10):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=13, block_size=T, n_layer=3, n_head=2, d_model=16)).eval()


def toks(seed, B=3, T=10):
    return torch.randint(0, 13, (B, T), generator=torch.Generator().manual_seed(seed))


def test_instrumented_logits_match_forward():
    m, x = tiny(), toks(0)
    logits, cache = run(m, x, cache="all")
    with torch.no_grad():
        assert torch.allclose(logits, m(x), atol=1e-5)
    assert set(cache) == set(sites(m))


def test_noop_patch_changes_nothing():
    m, x = tiny(), toks(1)
    ref, _ = run(m, x)
    patched, _ = run(m, x, patch={s: (lambda t: t.clone()) for s in sites(m)})
    assert torch.equal(ref, patched)


def test_attention_is_causal_and_normalized():
    m, x = tiny(), toks(2)
    _, c = run(m, x, cache=[f"L{l}.attn.pattern" for l in range(3)])
    for l in range(3):
        a = c[f"L{l}.attn.pattern"]
        assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-6)
        assert (a.triu(1) == 0).all()


def test_head_outputs_reconstruct_attention_output():
    m, x = tiny(), toks(3)
    _, c = run(m, x, cache=["L1.attn.head_out", "L1.attn_out"])
    total = sum(head_contribution(m, 1, c["L1.attn.head_out"], h) for h in range(2))
    assert torch.allclose(total, c["L1.attn_out"], atol=1e-5)


def test_patching_a_position_cannot_change_the_past():
    m, x, d = tiny(), toks(4), toks(5)
    _, dc = run(m, d, cache="all")
    ref, _ = run(m, x)
    for s in ["L0.resid_pre", "L1.attn.v", "L1.attn.head_out", "L2.mlp.act", "L2.resid_post"]:
        out, _ = run(m, x, patch={s: replace_positions(dc[s], [6]) if "attn.v" not in s else
                                  (lambda t, dv=dc[s]: torch.cat([t[:, :, :6], dv[:, :, 6:7], t[:, :, 7:]], 2))})
        assert torch.allclose(out[:, :6], ref[:, :6], atol=1e-6), s
        assert not torch.allclose(out[:, 6:], ref[:, 6:]), s


def test_full_residual_patch_reproduces_the_donor():
    """Positive control: replacing every position of a block's input with the donor's gives the donor's logits."""
    m, x, d = tiny(), toks(6), toks(7)
    dref, dc = run(m, d, cache=["L1.resid_pre"])
    out, _ = run(m, x, patch={"L1.resid_pre": replace_positions(dc["L1.resid_pre"], slice(None))})
    assert torch.allclose(out, dref, atol=1e-5)


def test_sweeps_have_known_effects():
    m, x, d = tiny(), toks(8), toks(9)
    metric = lambda logits: logit_diff(logits, -1, 1, 2)
    eff, base_m, donor_m = residual_sweep(m, x, d, metric)
    # patching the final residual at the last position transfers the donor's metric exactly
    assert abs(eff["L2.resid_post"][-1] - (donor_m - base_m).mean().item()) < 1e-5
    # after the last block nothing mixes positions: earlier positions there have exactly no effect
    assert all(abs(v) < 1e-6 for v in eff["L2.resid_post"][:-1])
    # before the first block they can (through attention)
    assert any(abs(v) > 1e-6 for v in eff["L0.resid_pre"][:-1])
    # a head patched with the base's own output has no effect
    _, bc = run(m, x, cache=["L0.attn.head_out"])
    out, _ = run(m, x, patch={"L0.attn.head_out": replace_head(bc["L0.attn.head_out"], 0)})
    assert torch.allclose(out, run(m, x)[0])
    hs = head_sweep(m, x, d, metric)
    assert len(hs) == 3 and len(hs[0]) == 2
