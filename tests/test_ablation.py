import torch
from tokenizers import Tokenizer

import data
from gpt import GPT, GPTConfig
from interpretability.agreement_ablation import TEMPLATES, build, factor_effects, head_patches
from interpretability.hooks import run


def test_templates_are_token_aligned_and_roles_found():
    bpe = Tokenizer.from_file(str(data.tok_dir(4096) / "tokenizer.json"))
    for t in TEMPLATES:
        cells, factors, pos = build(t, 12, 0, bpe)
        assert len(cells) == 2 ** len(factors)
        T = next(iter(cells.values())).shape[1]
        assert pos["d"] == T - 1 and pos["s"] < pos["d"]
        for r, p in pos.items():  # flipping a role's number changes the token at its position
            i = factors.index(r)
            c = tuple("P" if j == i else "S" for j in range(len(factors)))
            assert (cells[c][:, p] != cells[tuple("S" * len(factors))][:, p]).all()


def test_factor_effects_recover_an_additive_metric():
    g = torch.arange(5.0)
    m = {(a, b): 2.0 * (a == "P") - 3.0 * (b == "P") + g for a in "SP" for b in "SP"}
    e = factor_effects(m, "sd")
    assert abs(e["s"][0] - 2) < 1e-6 and abs(e["d"][0] + 3) < 1e-6 and e["s"][1] < 1e-6


def test_mean_ablation_patch_sets_the_head_and_only_that_head():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=13, block_size=8, n_layer=2, n_head=2, d_model=16)).eval()
    x = torch.randint(0, 13, (3, 8))
    ref = torch.randn(1, 8, 2, 8).expand(3, -1, -1, -1)
    pf = head_patches([(1, 0)], lambda l, xx: ref, slice(None))
    _, c = run(m, x, cache=["L1.attn.head_out"], patch=pf(None, x))
    _, c0 = run(m, x, cache=["L1.attn.head_out"])
    assert torch.equal(c["L1.attn.head_out"][:, :, 0], ref[:, :, 0])
    assert torch.equal(c["L1.attn.head_out"][:, :, 1], c0["L1.attn.head_out"][:, :, 1])


def test_components_sum_to_the_head_input_and_qk_matches():
    from interpretability.agreement_qk import cache_names, components, qk_from
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=13, block_size=8, n_layer=3, n_head=2, d_model=16)).eval()
    x = torch.randint(0, 13, (3, 8))
    _, c = run(m, x, cache=cache_names(2) + ["L2.attn.q", "L2.attn.k"])
    total = sum(components(m, 2, c, x).values())
    assert torch.allclose(total, c["L2.resid_pre"], atol=1e-5)
    q, k = qk_from(m, 2, c["L2.resid_pre"])
    assert torch.allclose(q, c["L2.attn.q"], atol=1e-6) and torch.allclose(k, c["L2.attn.k"], atol=1e-6)


def test_marker_free_possessor_templates_vary_only_the_possessor_word():
    bpe = Tokenizer.from_file(str(data.tok_dir(4096) / "tokenizer.json"))
    for t in ["poss_irregular", "poss_pronoun"]:
        cells, factors, pos = build(t, 8, 0, bpe)
        a, b = cells[("S", "S", "S")], cells[("P", "S", "S")]
        assert ((a != b).sum(1) == 1).all() and (a[:, pos["f"]] != b[:, pos["f"]]).all()


def test_head_output_is_pattern_times_values():
    """The decomposition in agreement_qk relies on head_out[:, t, h] = pattern[:, h, t] @ v[:, h]."""
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=13, block_size=8, n_layer=2, n_head=2, d_model=16)).eval()
    x = torch.randint(0, 13, (3, 8))
    _, c = run(m, x, cache=["L1.attn.v", "L1.attn.pattern", "L1.attn.head_out"])
    o = torch.einsum("bt,btd->bd", c["L1.attn.pattern"][:, 1, -1], c["L1.attn.v"][:, 1])
    assert torch.allclose(o, c["L1.attn.head_out"][:, -1, 1], atol=1e-6)
