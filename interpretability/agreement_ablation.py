"""Necessity and role tests for the subject-number heads found by agreement_patching (report 009).

  python -m interpretability.agreement_ablation --model d384_l6 --k 1   # -> runs/009/ablation_<model>.json
  python -m interpretability.agreement_ablation --model d512_l8 --k 4

The tested heads are the top-k heads of the seed-1 patching sweep (runs/009/patching_<model>.json,
subject contrast); everything here uses fresh items (seed 2; mean/resample references seed 3).

Templates (verb predicted after the last token; metric logit(' were') - logit(' was')):
  base        The {s} {p} the {d}                    subject at position 2 and the first noun
  clause      When the {f} came, the {s} {p} the {d} subject moved to position 7; an earlier noun f
  possessive  The {f}'s {s} {p} the {d}              first noun is the possessor; the head noun s is
                                                     the subject ("'s" / "'" also marks f's number)
  poss_irregular  The {child|children}'s {s} ...     possessor number without a marker change
  poss_pronoun    {His|Her / Their} {s} ...          possessor number on a pronoun, no marker
Each factor (f, s, d) is crossed singular/plural within a group. A factor's effect is
mean[m(X plural) - m(X singular)] over the other factors, per group; SE over groups.

Tests:
  attention    the heads' attention from the verb position to f, s, d
  patch        each factor's effect carried by the heads (donor differs only in that factor)
  ablation     factor effects and accuracy with the heads mean-ablated (head output replaced by
               its per-position mean over a balanced reference set) or resample-ablated (by the
               output on a random reference prompt, 10 draws; effects average the draws, accuracy is the
               mean of per-draw accuracies), at all positions or the verb only
  sweep        single-head mean ablation of every head, subject effect on the base template
"""
import argparse
import itertools
import json

import numpy as np
import torch

import data
from interpretability.behavior import ROOT, V, load_model
from interpretability.hooks import run
from interpretability.interventions import logit_diff, replace_head
from interpretability.tasks import NOUNS, PREPS

TEMPLATES = {  # factors, format, optional fixed lexicon for a role (default: NOUNS)
    "base": ("sd", lambda f, s, d, p: f"The {s} {p} the {d}", {}),
    "clause": ("fsd", lambda f, s, d, p: f"When the {f} came, the {s} {p} the {d}", {}),
    "possessive": ("fsd", lambda f, s, d, p: f"The {f}{chr(39) + 's' if f[-1] != 's' else chr(39)} {s} {p} the {d}", {}),
    # marker-free possessor number: irregular plurals keep "'s"; pronouns have no marker
    "poss_irregular": ("fsd", lambda f, s, d, p: f"The {f}'s {s} {p} the {d}", {"f": [("child", "children"), ("person", "people")]}),
    "poss_pronoun": ("fsd", lambda f, s, d, p: f"{f} {s} {p} the {d}", {"f": [("His", "Their"), ("Her", "Their")]}),
}


def build(template, n_groups, seed, bpe):
    """{cell: LongTensor (G, T)} for every number crossing, plus role positions (incl. EOT)."""
    factors, fmt, lex = TEMPLATES[template]
    rng = np.random.default_rng(seed)
    preps = [p for p in PREPS if " " not in p]
    cells = {c: [] for c in itertools.product("SP", repeat=len(factors))}
    for g in range(n_groups):
        nouns = dict(zip("fsd", rng.choice(len(NOUNS), 3, replace=False)))
        p = preps[g % len(preps)]
        for c in cells:
            num = dict(zip(factors, c))
            w = {r: (lex[r][g % len(lex[r])] if r in lex else NOUNS[nouns[r]])[num.get(r, "S") == "P"] for r in "fsd"}
            cells[c].append([data.EOT_ID] + bpe.encode(fmt(w["f"], w["s"], w["d"], p)).ids)
    assert len({len(x) for v in cells.values() for x in v}) == 1, f"{template}: not token-aligned"
    toks = cells[tuple("S" * len(factors))][0]
    pos = {}
    for r in factors:  # find each role by flipping its number and seeing which token changes
        c = tuple("P" if f == r else "S" for f in factors)
        diff = [i for i, (a, b) in enumerate(zip(toks, cells[c][0])) if a != b]
        pos[r] = diff[0]
    return {c: torch.tensor(v) for c, v in cells.items()}, factors, pos


def factor_effects(m, factors):
    """m: {cell: (G,) metric}. Per factor: (mean, SE) of m(P) - m(S) averaged over the other factors."""
    out = {}
    for i, r in enumerate(factors):
        per = torch.stack([m[c] - m[c[:i] + ("S",) + c[i + 1:]] for c in m if c[i] == "P"]).mean(0)
        out[r] = (per.mean().item(), (per.std() / len(per) ** 0.5).item())
    return out


def accuracy(m, factors):
    """Share of items preferring the subject's number, per cell (were for plural subjects)."""
    si = factors.index("s")
    return {"".join(c): ((v > 0) == (c[si] == "P")).float().mean().item() for c, v in m.items()}


def metrics(model, cells, metric, patch_for=None, dev="cpu"):
    out = {}
    for c, x in cells.items():
        x = x.to(dev)
        out[c] = metric(run(model, x, patch=patch_for(c, x) if patch_for else None)[0]).cpu()
    return out


def head_patches(heads, value_fn, positions):
    """Patch dict replacing each (layer, head) output at `positions` with value_fn(layer) (B, T, H, dh)."""
    by_layer = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)

    def make(l, hs, val):
        def f(x):
            for h in hs:
                x = replace_head(val, h, positions)(x)
            return x
        return f
    return lambda c, x: {f"L{l}.attn.head_out": make(l, hs, value_fn(l, x)) for l, hs in by_layer.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d384_l6")
    ap.add_argument("--k", type=int, default=1, help="top-k heads from the seed-1 patching sweep")
    ap.add_argument("--groups", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--ref-seed", type=int, default=3)
    ap.add_argument("--resamples", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    were, was = bpe.token_to_id("Ġwere"), bpe.token_to_id("Ġwas")
    metric = lambda logits: logit_diff(logits, -1, were, was)
    model = load_model(args.model, args.device, ROOT / "runs" / "007")
    n, H = model.cfg.n_layer, model.cfg.n_head
    sweep1 = json.loads((ROOT / "runs" / "009" / f"patching_{args.model}.json").read_text())
    hs1 = sweep1["contrasts"]["subject S_P<-P_P"]["heads"]
    ranked = sorted(((hs1[l][h], l, h) for l in range(n) for h in range(H)), reverse=True)
    heads = [(l, h) for _, l, h in ranked[:args.k]]
    names = [f"L{l}H{h}" for l, h in heads]
    print(f"{args.model}: testing {names} (seed-1 subject patch effects "
          f"{[round(v, 2) for v, _, _ in ranked[:args.k]]})")
    layers = [f"L{l}.attn.head_out" for l in range(n)]
    out = {"model": args.model, "args": vars(args), "heads": names, "templates": {}}

    for t in TEMPLATES:
        cells, factors, pos = build(t, args.groups, args.seed, bpe)
        ref, _, _ = build(t, args.groups, args.ref_seed, bpe)
        ref_x = torch.cat(list(ref.values())).to(args.device)  # balanced over all crossings
        _, rc = run(model, ref_x, cache=layers)
        T = ref_x.shape[1]
        verb = [T - 1]
        res = {"positions": pos, "T": T}

        clean = metrics(model, cells, metric, dev=args.device)
        res["clean"] = {"effects": factor_effects(clean, factors), "accuracy": accuracy(clean, factors)}

        # attention of each tested head from the verb position
        att = {}
        for (l, h), nm in zip(heads, names):
            a = torch.cat([run(model, x.to(args.device), cache=[f"L{l}.attn.pattern"])[1][f"L{l}.attn.pattern"][:, h, -1]
                           for x in cells.values()])
            att[nm] = {r: a[:, p].mean().item() for r, p in pos.items()} | {"max_other": a[:, [i for i in range(T) if i not in pos.values()]].max(1).values.mean().item()}
        res["attention_from_verb"] = att

        # patch: effect of each factor carried by the heads (donor differs only in that factor)
        patch = {}
        for i, r in enumerate(factors):
            for hset, label in [(heads, "+".join(names))] + ([([hd], nm) for hd, nm in zip(heads, names)] if len(heads) > 1 else []):
                deltas = []
                for c in cells:
                    if c[i] != "S":
                        continue
                    dc = c[:i] + ("P",) + c[i + 1:]
                    _, dcache = run(model, cells[dc].to(args.device), cache=layers)
                    pf = head_patches(hset, lambda l, x: dcache[f"L{l}.attn.head_out"], slice(None))
                    m = metric(run(model, cells[c].to(args.device), patch=pf(c, None))[0]).cpu()
                    deltas.append(m - clean[c])
                d = torch.stack(deltas).mean(0)
                patch.setdefault(r, {})[label] = (d.mean().item(), (d.std() / len(d) ** 0.5).item())
        res["patch_effect"] = patch

        # ablations of the head set
        abl = {}
        for where, positions in [("all", slice(None)), ("verb", verb)]:
            mean_val = lambda l, x: rc[f"L{l}.attn.head_out"].mean(0, keepdim=True).expand(x.shape[0], -1, -1, -1)
            m = metrics(model, cells, metric, head_patches(heads, mean_val, positions), args.device)
            abl[f"mean/{where}"] = {"effects": factor_effects(m, factors), "accuracy": accuracy(m, factors)}
            gen = torch.Generator().manual_seed(0)
            draws = []
            for _ in range(args.resamples):
                pick = {}
                def rs_val(l, x):
                    if x.shape[0] not in pick:
                        pick[x.shape[0]] = torch.randint(0, ref_x.shape[0], (x.shape[0],), generator=gen)
                    return rc[f"L{l}.attn.head_out"][pick[x.shape[0]].to(args.device)]
                draws.append(metrics(model, cells, metric, head_patches(heads, rs_val, positions), args.device))
                pick.clear()
            m = {c: torch.stack([d[c] for d in draws]).mean(0) for c in cells}
            # accuracy: mean over draws of per-draw accuracy (the expected accuracy under one random
            # intervention); accuracy_of_mean_margin: sign of the draw-averaged margin
            per_draw = [accuracy(d, factors) for d in draws]
            abl[f"resample/{where}"] = {"effects": factor_effects(m, factors),
                                        "accuracy": {c: sum(a[c] for a in per_draw) / len(per_draw) for c in per_draw[0]},
                                        "accuracy_of_mean_margin": accuracy(m, factors)}
        res["ablation"] = abl

        # single-head mean-ablation sweep (subject effect), base template only
        if t == "base":
            sweep = [[None] * H for _ in range(n)]
            for l in range(n):
                for h in range(H):
                    mv = lambda ll, x: rc[f"L{ll}.attn.head_out"].mean(0, keepdim=True).expand(x.shape[0], -1, -1, -1)
                    m = metrics(model, cells, metric, head_patches([(l, h)], mv, slice(None)), args.device)
                    sweep[l][h] = factor_effects(m, factors)["s"][0]
            res["sweep_subject_effect_after_mean_ablation"] = sweep

        out["templates"][t] = res
        e = res["clean"]["effects"]
        print(f"\n== {t} (T={T}, roles {pos})")
        print("  clean effects: " + ", ".join(f"{r} {v[0]:+.2f}±{v[1]:.2f}" for r, v in e.items()))
        print("  clean accuracy: " + ", ".join(f"{c} {v:.2f}" for c, v in res["clean"]["accuracy"].items()))
        for nm, a in att.items():
            print(f"  attention {nm}: " + ", ".join(f"{r} {v:.2f}" for r, v in a.items()))
        for r, d in patch.items():
            print(f"  patch {r}: " + ", ".join(f"{k} {v[0]:+.2f}±{v[1]:.2f}" for k, v in d.items()))
        for k, a in abl.items():
            print(f"  ablate {k:14s} effects " + ", ".join(f"{r} {v[0]:+.2f}" for r, v in a["effects"].items())
                  + " | acc " + ", ".join(f"{c} {v:.2f}" for c, v in a["accuracy"].items()))
        if t == "base":
            s0 = e["s"][0]
            print(f"  sweep (subject effect {s0:+.2f} clean), drop per head:")
            for l in range(n):
                print(f"    L{l} " + " ".join(f"{s0 - v:+.2f}" for v in res["sweep_subject_effect_after_mean_ablation"][l]))
    (ROOT / "runs" / "009" / f"ablation_{args.model}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
