"""What a subject-number head reads, and what makes it select it (report 009).

  python -m interpretability.agreement_qk --model d384_l6 --heads L4H2           # -> runs/009/qk_<model>.json
  python -m interpretability.agreement_qk --model d512_l8 --heads L4H1 L5H1

Same templates and seeds as agreement_ablation. Positions are where a head reads, not
necessarily the word that is "about": by the head's layer a position's residual can hold
features written there from neighbouring tokens (in hyperdiagram terms, linking labels sit
on the right edge of their constituent). So nothing here assumes a word is read at its own
position.

Value side, per factor X (f, s, d) and source position j: patch the head's value vector at j
alone with the donor's (donor differs only in X's number). The effect on the verb metric says
which positions' states carry X's number into this head.

Key and query side: the head's input residual is an exact sum of components (token embedding,
position embedding, each earlier head, each earlier MLP). Each component is mean-ablated
(per-position mean over the balanced reference set) only inside this head's key computation
(all positions), or only inside its query computation (verb position). Reported: change in
attention from the verb to f, s, d, and in the subject and distractor effects.
"""
import argparse
import json

import torch

import data
from interpretability.agreement_ablation import TEMPLATES, build, factor_effects
from interpretability.behavior import ROOT, V, load_model
from interpretability.hooks import head_contribution, run
from interpretability.interventions import logit_diff


def components(model, layer, cache, idx):
    """{name: (B, T, C)} summing exactly to L{layer}.resid_pre."""
    T = idx.shape[1]
    comps = {"tok": model.tok(idx), "pos": model.pos(torch.arange(T, device=idx.device)).expand(idx.shape[0], -1, -1)}
    for l in range(layer):
        for h in range(model.cfg.n_head):
            comps[f"L{l}H{h}"] = head_contribution(model, l, cache[f"L{l}.attn.head_out"], h)
        comps[f"L{l}.mlp"] = cache[f"L{l}.mlp_out"]
    return comps


def cache_names(layer):
    return [f"L{layer}.resid_pre"] + [f"L{l}.{s}" for l in range(layer) for s in ("attn.head_out", "mlp_out")]


def qk_from(model, layer, resid):
    """Per-head q, k (B, H, T, dh) computed from a residual."""
    blk = model.blocks[layer]
    B, T, C = resid.shape
    H = blk.attn.n_head
    q, k, _ = (t.view(B, T, H, C // H).transpose(1, 2) for t in blk.attn.qkv(blk.ln1(resid)).split(C, dim=2))
    return q, k


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d384_l6")
    ap.add_argument("--heads", nargs="+", default=["L4H2"])
    ap.add_argument("--groups", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--ref-seed", type=int, default=3)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    were, was = bpe.token_to_id("Ġwere"), bpe.token_to_id("Ġwas")
    metric = lambda logits: logit_diff(logits, -1, were, was)
    model = load_model(args.model, args.device, ROOT / "runs" / "007")
    dev = args.device
    out = {"model": args.model, "args": vars(args), "templates": {}}

    for t in TEMPLATES:
        cells, factors, pos = build(t, args.groups, args.seed, bpe)
        ref, _, _ = build(t, args.groups, args.ref_seed, bpe)
        ref_x = torch.cat(list(ref.values())).to(dev)
        T = ref_x.shape[1]
        toks = [bpe.id_to_token(int(i)).replace("Ġ", "") if i else "EOT" for i in cells[tuple("S" * len(factors))][0]]
        clean = {c: metric(run(model, x.to(dev))[0]).cpu() for c, x in cells.items()}
        res = {"positions": pos, "T": T, "example": bpe.decode(cells[tuple("S" * len(factors))][0].tolist()),
               "clean_effects": factor_effects(clean, factors), "heads": {}}
        print(f"\n== {t}: {res['example']!r}  roles {pos}")
        print("  clean effects: " + ", ".join(f"{r} {v[0]:+.2f}" for r, v in res["clean_effects"].items()))
        for name in args.heads:
            l, h = int(name[1:name.index("H")]), int(name[name.index("H") + 1:])
            hr = {}
            # value side: which positions carry each factor's number into this head
            vside = {}
            for i, r in enumerate(factors):
                row = []
                for j in range(T):
                    deltas = []
                    for c in cells:
                        if c[i] != "S":
                            continue
                        dc = c[:i] + ("P",) + c[i + 1:]
                        dv = run(model, cells[dc].to(dev), cache=[f"L{l}.attn.v"])[1][f"L{l}.attn.v"]

                        def pv(v, dv=dv, j=j):
                            v = v.clone()
                            v[:, h, j] = dv[:, h, j]
                            return v
                        m = metric(run(model, cells[c].to(dev), patch={f"L{l}.attn.v": pv})[0]).cpu()
                        deltas.append(m - clean[c])
                    row.append(torch.stack(deltas).mean().item())
                vside[r] = row
            hr["value_patch_by_position"] = vside

            # decomposition at the verb position: the head's output there is pattern @ values.
            # value-only = base pattern with donor values, pattern-only = donor pattern with base
            # values, both = the donor's output; interaction = both - value-only - pattern-only.
            # whole_head = the donor's head output at every position (the earlier patch).
            sites_ = [f"L{l}.attn.v", f"L{l}.attn.pattern", f"L{l}.attn.head_out"]
            dec = {}
            for i, r in enumerate(factors):
                acc_ = {k: [] for k in ("value_only", "pattern_only", "both", "whole_head")}
                for c in cells:
                    if c[i] != "S":
                        continue
                    dc = c[:i] + ("P",) + c[i + 1:]
                    _, bc = run(model, cells[c].to(dev), cache=sites_)
                    _, dcc = run(model, cells[dc].to(dev), cache=sites_)
                    A, Ad = bc[sites_[1]][:, h, -1], dcc[sites_[1]][:, h, -1]   # (B, T)
                    Vb, Vd = bc[sites_[0]][:, h], dcc[sites_[0]][:, h]          # (B, T, dh)
                    outs = {"value_only": torch.einsum("bt,btd->bd", A, Vd),
                            "pattern_only": torch.einsum("bt,btd->bd", Ad, Vb),
                            "both": torch.einsum("bt,btd->bd", Ad, Vd)}
                    for k, o in outs.items():
                        def f(z, o=o):
                            z = z.clone()
                            z[:, -1, h] = o
                            return z
                        acc_[k].append(metric(run(model, cells[c].to(dev), patch={sites_[2]: f})[0]).cpu() - clean[c])
                    dh_all = dcc[sites_[2]]

                    def g(z, dh_all=dh_all):
                        z = z.clone()
                        z[:, :, h] = dh_all[:, :, h]
                        return z
                    acc_["whole_head"].append(metric(run(model, cells[c].to(dev), patch={sites_[2]: g})[0]).cpu() - clean[c])
                d_ = {k: torch.cat(v).mean().item() for k, v in acc_.items()}
                d_["interaction"] = d_["both"] - d_["value_only"] - d_["pattern_only"]
                dec[r] = d_
            hr["value_pattern_decomposition"] = dec

            # key geometry: cosine between role keys and the query-key score per role, per item
            kq = {"cos": {}, "score": {}, "score_diff_sd": {}}
            K, S = [], []
            for x in cells.values():
                _, cc = run(model, x.to(dev), cache=[f"L{l}.attn.k", f"L{l}.attn.q"])
                k_, q_ = cc[f"L{l}.attn.k"][:, h], cc[f"L{l}.attn.q"][:, h, -1]
                K.append(k_)
                S.append(torch.einsum("btd,bd->bt", k_, q_) / k_.shape[-1] ** 0.5)
            K, S = torch.cat(K), torch.cat(S)
            roles = list(pos)
            for ia, ra in enumerate(roles):
                kq["score"][ra] = S[:, pos[ra]].mean().item()
                for rb in roles[ia + 1:]:
                    kq["cos"][f"{ra}-{rb}"] = torch.nn.functional.cosine_similarity(K[:, pos[ra]], K[:, pos[rb]], dim=-1).mean().item()
                    dd = S[:, pos[ra]] - S[:, pos[rb]]
                    kq["score_diff_sd"][f"{ra}-{rb}"] = [dd.mean().item(), dd.std().item()]
            hr["key_geometry"] = kq

            # key / query side component ablation
            _, rc = run(model, ref_x, cache=cache_names(l))
            ref_comps = {k: v.mean(0, keepdim=True) for k, v in components(model, l, rc, ref_x).items()}

            def evaluate(mod_fn):
                """mod_fn(x, cache) -> patch dict; returns attention to roles and factor effects."""
                m, att = {}, []
                for c, x in cells.items():
                    x = x.to(dev)
                    _, cc = run(model, x, cache=cache_names(l))
                    logits, st = run(model, x, cache=[f"L{l}.attn.pattern"], patch=mod_fn(x, cc))
                    m[c] = metric(logits).cpu()
                    att.append(st[f"L{l}.attn.pattern"][:, h, -1].cpu())
                a = torch.cat(att)
                return {r: a[:, p].mean().item() for r, p in pos.items()}, factor_effects(m, factors)

            base_att, base_eff = evaluate(lambda x, cc: {})
            hr["attention"] = base_att
            names = list(ref_comps)
            for side in ("key", "query"):
                rows = {}
                for comp in names:
                    def mod(x, cc, comp=comp, side=side):
                        comps = components(model, l, cc, x)
                        resid = cc[f"L{l}.resid_pre"]
                        alt = resid - comps[comp] + ref_comps[comp].expand_as(comps[comp])
                        q2, k2 = qk_from(model, l, alt)
                        site = f"L{l}.attn.k" if side == "key" else f"L{l}.attn.q"
                        new = k2 if side == "key" else q2

                        def f(z, new=new, side=side):
                            z = z.clone()
                            if side == "key":
                                z[:, h] = new[:, h]
                            else:
                                z[:, h, -1] = new[:, h, -1]
                            return z
                        return {site: f}
                    att, eff = evaluate(mod)
                    rows[comp] = {"attention_change": {r: att[r] - base_att[r] for r in pos},
                                  "effect_change": {r: eff[r][0] - base_eff[r][0] for r in factors}}
                hr[f"{side}_ablation"] = rows
            # key-side swap: exchange one component's contribution between two role positions
            # in this head's keys only. A per-position mean keeps "a noun is here", so it can't
            # remove role information; a swap moves it.
            swaps = {}
            for a_r, b_r in [("s", "d")] + ([("s", "f")] if "f" in pos else []):
                pa, pb = pos[a_r], pos[b_r]
                rows = {}
                for comp in ["all"] + names:
                    def mod(x, cc, comp=comp, pa=pa, pb=pb):
                        resid = cc[f"L{l}.resid_pre"]
                        c = resid if comp == "all" else components(model, l, cc, x)[comp]
                        alt = resid.clone()
                        alt[:, pa] += c[:, pb] - c[:, pa]
                        alt[:, pb] += c[:, pa] - c[:, pb]
                        _, k2 = qk_from(model, l, alt)

                        def f(z, k2=k2):
                            z = z.clone()
                            z[:, h] = k2[:, h]
                            return z
                        return {f"L{l}.attn.k": f}
                    att, eff = evaluate(mod)
                    rows[comp] = {"attention_change": {r: att[r] - base_att[r] for r in pos},
                                  "effect_change": {r: eff[r][0] - base_eff[r][0] for r in factors}}
                swaps[f"{a_r}<->{b_r}"] = rows
            hr["key_swap"] = swaps
            res["heads"][name] = hr

            print(f"  -- {name}: attention from verb " + ", ".join(f"{r} {v:.2f}" for r, v in base_att.items()))
            for r, d_ in hr["value_pattern_decomposition"].items():
                print(f"     decomposition {r}: " + ", ".join(f"{k} {v:+.2f}" for k, v in d_.items()))
            kg = hr["key_geometry"]
            print("     key cos " + ", ".join(f"{k} {v:.2f}" for k, v in kg["cos"].items())
                  + " | score " + ", ".join(f"{k} {v:+.2f}" for k, v in kg["score"].items())
                  + " | score diff mean/sd " + ", ".join(f"{k} {v[0]:+.2f}/{v[1]:.2f}" for k, v in kg["score_diff_sd"].items()))
            print("     value patch by source position:")
            print("       tok   " + " ".join(f"{w[-6:]:>6s}" for w in toks))
            for r, row in vside.items():
                print(f"       {r}     " + " ".join(f"{v:+6.2f}" for v in row))
            for side in ("key", "query"):
                rows = hr[f"{side}_ablation"]
                top = sorted(rows, key=lambda k: -abs(rows[k]["attention_change"]["s"]))[:args.top]
                print(f"     {side}-side ablation, top by |d attn(s)|:")
                for k in top:
                    a, e = rows[k]["attention_change"], rows[k]["effect_change"]
                    print(f"       {k:8s} d_attn " + " ".join(f"{r} {v:+.2f}" for r, v in a.items())
                          + " | d_effect " + " ".join(f"{r} {v:+.2f}" for r, v in e.items()))
            for pair, rows in hr["key_swap"].items():
                a_r = pair.split("<->")[0]
                top = ["all"] + sorted((k for k in rows if k != "all"), key=lambda k: -abs(rows[k]["attention_change"][a_r]))[:args.top]
                print(f"     key swap {pair}, top by |d attn({a_r})|:")
                for k in top:
                    a, e = rows[k]["attention_change"], rows[k]["effect_change"]
                    print(f"       {k:8s} d_attn " + " ".join(f"{r} {v:+.2f}" for r, v in a.items())
                          + " | d_effect " + " ".join(f"{r} {v:+.2f}" for r, v in e.items()))
        out["templates"][t] = res
    (ROOT / "runs" / "009" / f"qk_{args.model}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
