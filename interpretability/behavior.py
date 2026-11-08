"""Hook-free behavior screen (plan, Phase 0; report 009): score contrast items with the plain
forward pass and decide which tasks are viable for mechanism work.

  python -m interpretability.behavior --models d384_l6 d512_l8      # -> runs/009/screen.json, items.jsonl

Per item: the model sees EOT + prefix; the correct and the foil continuation are scored by the
summed log-probability of all their tokens; margin = log P(correct) - log P(foil). Reported
per task cell: preference accuracy, mean margin, and 95% intervals from a bootstrap over
scenario groups (items within a group are not independent). Shortcut baselines are scored on
the same items. Boundary audit: whether tokenizing prefix + continuation jointly gives the
same tokens as tokenizing them apart (the scored tokens are the separate encodings).

These templates are discovery data (plan, Phase 0): results here choose tasks, they don't
confirm anything.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from baselines import env_info
from gpt import GPT, GPTConfig
from interpretability.tasks import agreement_items, location_items

V = 4096
ROOT = Path(__file__).resolve().parent.parent
GATE_ACC, GATE_LO = 0.80, 0.70  # plan's provisional thresholds; the CI lower bound must also beat the best shortcut


def load_model(name, dev, ckpt_dir):
    ck = torch.load(Path(ckpt_dir) / f"{name}.pt", map_location=dev)
    m = GPT(GPTConfig(**ck["cfg"])).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval()


def encode_items(items, bpe):
    """Token ids of EOT + prefix, of each continuation, and the boundary audit."""
    out = []
    for it in items:
        p = [data.EOT_ID] + bpe.encode(it.prefix).ids
        c, f = bpe.encode(it.correct).ids, bpe.encode(it.foil).ids
        joint_ok = all(bpe.encode(it.prefix + x).ids == p[1:] + bpe.encode(x).ids for x in (it.correct, it.foil))
        out.append((p, c, f, joint_ok))
    return out


@torch.no_grad()
def continuation_logprobs(model, seqs, dev, batch=64):
    """seqs: list of (prefix ids, continuation ids). Summed log P(continuation | prefix), fp32."""
    out = []
    for a in range(0, len(seqs), batch):
        chunk = seqs[a:a + batch]
        L = max(len(p) + len(c) for p, c in chunk)
        idx = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, (p, c) in enumerate(chunk):
            idx[i, :len(p) + len(c)] = torch.tensor(p + c)
        lp = F.log_softmax(model(idx.to(dev)).float(), -1).cpu()
        for i, (p, c) in enumerate(chunk):
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)  # position t predicts token t + 1
            out.append(lp[i, pos, torch.tensor(c)].sum().item())
    return out


def score(model, enc, dev):
    lc = continuation_logprobs(model, [(p, c) for p, c, _, _ in enc], dev)
    lf = continuation_logprobs(model, [(p, f) for p, _, f, _ in enc], dev)
    return np.array(lc) - np.array(lf)


def group_bootstrap(values, groups, n_boot=2000, seed=0):
    """Mean and 95% interval, resampling whole groups."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, values), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    return float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def shortcuts(it):
    """{name: predicted continuation} for the heuristics a task must beat (plan: the gate
    requires beating the strongest shortcut, not just chance)."""
    if it.task == "agreement":
        return {"nearest_noun": it.meta["nearest_noun_says"], "always_was": " was"}
    story = it.prefix[:it.prefix.rindex(QUERY_START[it.meta["form"]])]
    cands = [it.correct.strip(), it.foil.strip()]
    mentions = [w for w in re.findall(r"\w+", story) if w in cands]
    o = it.meta["object"]
    any_put = re.findall(r"(?:put|moved) (?:the \w+|it) (?:in|to) the (\w+)", story)
    obj_put = re.findall(rf"(?:put|moved) (?:the {o}|it) (?:in|to) the (\w+)", story)
    return {"last_mentioned": " " + mentions[-1], "last_placement": " " + any_put[-1],
            "last_placement_of_object": " " + obj_put[-1], "first_placement_of_object": " " + obj_put[0]}


QUERY_START = {"fact": " Now the", "search": " Later,"}


def summarize(items, margins, select):
    idx = [i for i, it in enumerate(items) if select(it)]
    if not idx:
        return None
    g = [items[i].group for i in idx]
    m = margins[idx]
    acc, lo, hi = group_bootstrap(m > 0, g)
    mm, mlo, mhi = group_bootstrap(m, g)
    sc = {}
    for i in idx:
        for k, v in shortcuts(items[i]).items():
            sc.setdefault(k, []).append(v == items[i].correct)
    sc = {k: float(np.mean(v)) for k, v in sc.items()}
    best = max(sc.values())
    return {"n_items": len(idx), "n_groups": len(set(g)), "acc": acc, "acc_ci": [lo, hi],
            "margin": mm, "margin_ci": [mlo, mhi], "shortcuts": sc, "best_shortcut": best,
            "passes_gate": acc >= GATE_ACC and lo > GATE_LO and lo > best}


def baselines(items):
    """Accuracy of shortcut predictors on the same items (by construction, mostly 0.5 or 0)."""
    agr = [it for it in items if it.task == "agreement"]
    loc = [it for it in items if it.task == "location"]
    out = {}
    if agr:
        out["agreement/nearest_noun"] = float(np.mean([it.meta["nearest_noun_says"] == it.correct for it in agr]))
        out["agreement/nearest_noun_conflict"] = float(np.mean([it.meta["nearest_noun_says"] == it.correct
                                                                 for it in agr if it.meta["conflict"]]))
        out["agreement/always_was"] = float(np.mean([it.correct == " was" for it in agr]))
    if loc:
        out["location/last_mentioned"] = float(np.mean([it.meta["recency_on_answer"] for it in loc]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["d384_l6", "d512_l8"])
    ap.add_argument("--ckpt-dir", default=str(ROOT / "runs" / "007"))
    ap.add_argument("--agreement-groups", type=int, default=50)
    ap.add_argument("--location-groups", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    items = agreement_items(args.agreement_groups, args.seed) + location_items(args.location_groups, args.seed)
    enc = encode_items(items, bpe)
    cells = sorted({(it.task, it.cell) for it in items})
    out = {"env": env_info(args.device), "args": vars(args), "gate": {"acc": GATE_ACC, "ci_lower": GATE_LO},
           "boundary_audit_mismatches": int(sum(not e[3] for e in enc)),
           "n_items": len(items), "baselines": baselines(items), "results": {}}
    margins = {}
    for name in args.models:
        t0 = time.perf_counter()
        model = load_model(name, args.device, args.ckpt_dir)
        m = score(model, enc, args.device)
        margins[name] = m
        r = {f"{t}/{c}": summarize(items, m, lambda it, t=t, c=c: it.task == t and it.cell == c) for t, c in cells}
        r["agreement/all"] = summarize(items, m, lambda it: it.task == "agreement")
        r["agreement/conflict"] = summarize(items, m, lambda it: it.task == "agreement" and it.meta["conflict"])
        r["location/all"] = summarize(items, m, lambda it: it.task == "location")
        for form in ["fact", "search"]:
            r[f"location/all/{form}"] = summarize(items, m, lambda it, f=form: it.task == "location" and it.meta["form"] == f)
        # how often the model's chosen continuation equals each shortcut's prediction (location items,
        # per query form). A shortcut can predict a container that is neither candidate (first
        # placement in two_moves); those items count as disagreement and are also reported apart.
        agree = {}
        for form in ["fact", "search"]:
            li = [i for i, it in enumerate(items) if it.task == "location" and it.meta["form"] == form]
            for k in shortcuts(items[li[0]]):
                pred = [shortcuts(items[i])[k] for i in li]
                chosen = [items[i].correct if m[i] > 0 else items[i].foil for i in li]
                agree[f"{form}/{k}"] = float(np.mean([p == c for p, c in zip(pred, chosen)]))
                agree[f"{form}/{k}/out_of_candidates"] = float(np.mean([p not in (items[i].correct, items[i].foil)
                                                                         for p, i in zip(pred, li)]))
        out.setdefault("shortcut_agreement", {})[name] = agree
        for form in ["fact", "search"]:
            for rec in [True, False]:
                r[f"location/all_levels/{form}/recency_on_{'answer' if rec else 'foil'}"] = summarize(
                    items, m, lambda it, f=form, q=rec: it.task == "location" and it.meta["form"] == f
                    and it.meta["recency_on_answer"] == q)
        out["results"][name] = r
        out.setdefault("score_s", {})[name] = time.perf_counter() - t0
        del model
    d = ROOT / "runs" / "009"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (d / f"screen{tag}.json").write_text(json.dumps(out, indent=1))
    with open(d / f"items{tag}.jsonl", "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            f.write(json.dumps(it.to_dict() | {"joint_tokenization_same": enc[i][3],
                                               **{f"margin_{n}": float(margins[n][i]) for n in args.models}}) + "\n")
    for name in args.models:
        print(f"== {name}")
        for k, v in out["results"][name].items():
            if v:
                print(f"  {k:48s} acc {v['acc']:.3f} [{v['acc_ci'][0]:.2f}, {v['acc_ci'][1]:.2f}]  "
                      f"margin {v['margin']:+.2f}  best shortcut {v['best_shortcut']:.2f}  n={v['n_items']}/{v['n_groups']}g  {'PASS' if v['passes_gate'] else ''}")
        print("  agreement with shortcuts: " + ", ".join(f"{k} {v:.2f}" for k, v in out["shortcut_agreement"][name].items()))
    print("baselines", out["baselines"], "boundary mismatches", out["boundary_audit_mismatches"])


if __name__ == "__main__":
    main()
