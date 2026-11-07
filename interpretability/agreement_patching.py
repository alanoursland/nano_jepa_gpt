"""Residual and head patching on token-aligned attraction-agreement pairs (report 009).

  python -m interpretability.agreement_patching --model d384_l6     # -> runs/009/patching_<model>.json

Prompts: EOT The <subj> <prep> the <dist>, with no preamble and one-token prepositions, so
every role sits at the same position (0 EOT, 1 The, 2 subject, 3 prep, 4 the, 5 distractor);
the verb is predicted at position 5. Metric: logit(' were') - logit(' was') there.
Contrasts (base <- donor), each in both directions:
  distractor: S_S <- S_P and S_P <- S_S   (only the distractor's number differs)
  subject:    S_P <- P_P and P_P <- S_P   (only the subject's number differs)
Discovery data: a seed distinct from the behavior screen's.
"""
import argparse
import json
from pathlib import Path

import torch

import data
from interpretability.behavior import ROOT, V, load_model
from interpretability.interventions import head_sweep, logit_diff, residual_sweep
from interpretability.tasks import PREPS, agreement_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d384_l6")
    ap.add_argument("--groups", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    one_tok = [p for p in PREPS if " " not in p]
    items = agreement_items(args.groups, args.seed, preambles=[""], preps=one_tok)
    by = {(it.group, it.cell): [data.EOT_ID] + bpe.encode(it.prefix).ids for it in items}
    assert {len(v) for v in by.values()} == {6}, "roles must be token-aligned"
    groups = sorted({it.group for it in items})
    batch = lambda cell: torch.tensor([by[(g, cell)] for g in groups], device=args.device)
    were, was = bpe.token_to_id("Ġwere"), bpe.token_to_id("Ġwas")
    metric = lambda logits: logit_diff(logits, 5, were, was)
    model = load_model(args.model, args.device, ROOT / "runs" / "007")
    out = {"model": args.model, "args": vars(args), "positions": ["EOT", "The", "subj", "prep", "the", "dist"],
           "metric": "logit(were) - logit(was) at the distractor position", "n_pairs": len(groups), "contrasts": {}}
    for name, base, donor in [("distractor S_S<-S_P", "S_S", "S_P"), ("distractor S_P<-S_S", "S_P", "S_S"),
                              ("subject S_P<-P_P", "S_P", "P_P"), ("subject P_P<-S_P", "P_P", "S_P")]:
        eff, bm, dm = residual_sweep(model, batch(base), batch(donor), metric)
        heads = head_sweep(model, batch(base), batch(donor), metric)
        out["contrasts"][name] = {"base_metric": bm.mean().item(), "donor_metric": dm.mean().item(),
                                  "total_effect": (dm - bm).mean().item(), "residual": eff, "heads": heads}
        print(f"== {name}: base {bm.mean():+.2f} donor {dm.mean():+.2f}")
        for s, row in eff.items():
            print(f"  {s:16s} " + " ".join(f"{v:+6.2f}" for v in row))
        print("  heads (all positions), per block: " + " | ".join(" ".join(f"{v:+.2f}" for v in h) for h in heads))
    d = ROOT / "runs" / "009"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"patching_{args.model}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
