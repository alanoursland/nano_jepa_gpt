"""Report 012 unified evaluation for new runs/012 checkpoints (and comparators).

  python -m eval_012 --models e0plus_s0 dj_bern_s0 dj_cat_s0 dj_cos_s0 --out eval_full

Evaluates each checkpoint on:
  1. Decomposed val_unseen CE: all, in-story, closing-EOT, plus state-dependent tokens
     (top-20 names, pronouns he/she/they/him/her, was/were) to see if JEPA helps on
     payoff tokens rather than diluting across boilerplate tokens.
  2. Representation probes (same 6k fit / 3k unseen-val stories & positions as probes.py):
     L4, L5, L6 pre-ln_f, L6 post-ln_f for fut_1/4/8/16 and to_end, PLUS few-shot frozen
     probes (100 and 500 stories) on to_end and fut_8, and unified fp64 effective rank.
  3. Behavior screen (interpretability/behavior.py): agreement attraction (S_P, P_S,
     conflict) and location levels, fp32 (allow_tf32=False).
  4. Future-span head diagnostics (if checkpoint has aux FutureJEPA): pred vs identity vs
     shuffled alignment loss on held-out val_unseen (h_t, h_{t+W}) pairs, prototype
     occupancy/entropy/variance/decorrelation, and 1,024-way future-state retrieval.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from baselines import env_info
from diag_012 import collect_selected_layers, decomposed_stream_ce, load_gpt
from distjepa import FutureJEPA, compat_volume_terms, sample_future_pairs, sphere_volume_terms
from gpt import score_windows
from interpretability.behavior import encode_items, score as score_behavior, summarize
from interpretability.tasks import agreement_items, location_items
from probes import FIXED_WD, NAMES, effective_rank, fit_ridge, fit_softmax, stories

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "012"
V = 4096

PAYOFF_WORDS = {
    "was_were": [" was", " were"],
    "pronouns": [" he", " she", " they", " him", " her", " his", " their"],
    "names": [" " + n for n in NAMES],
}


@torch.no_grad()
def payoff_token_ce(model, stream, tok_sets, dev, T=512, stride=256, batch=32, amp=True):
    """Exact val_unseen CE broken down by target token subsets (names, pronouns, was/were)."""
    n = len(stream) - 1
    wins = score_windows(n, min(T, n), stride)
    Tw = min(T, n)
    id_tensors = {k: torch.tensor(ids, dtype=torch.long, device=dev) for k, ids in tok_sets.items()}
    sums = {k: 0.0 for k in tok_sets}
    cnts = {k: 0 for k in tok_sets}
    model.eval()
    for a in range(0, len(wins), batch):
        chunk = wins[a:a + batch]
        idx = np.stack([np.arange(s, s + Tw + 1) for s, _, _ in chunk])
        tok = torch.from_numpy(stream[idx].astype(np.int64)).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and str(dev).startswith("cuda")):
            logits = model(tok[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), tok[:, 1:], reduction="none")
        pos = torch.arange(Tw, device=dev)[None] + torch.tensor([s for s, _, _ in chunk], device=dev)[:, None] + 1
        lo = torch.tensor([l for _, l, _ in chunk], device=dev)[:, None]
        hi = torch.tensor([h for _, _, h in chunk], device=dev)[:, None]
        m = (pos >= lo) & (pos <= hi)
        tgt = tok[:, 1:]
        for k, ids in id_tensors.items():
            mk = m & torch.isin(tgt, ids)
            sums[k] += nll[mk].double().sum().item()
            cnts[k] += int(mk.sum().item())
    return {k: {"ce": sums[k] / max(cnts[k], 1), "n": cnts[k]} for k in tok_sets}


@torch.no_grad()
def future_head_diag(model, ck, vu, dev, n_pairs=1024):
    """Diagnose a FutureJEPA head on held-out val_unseen (h_t, h_{t+W}) pairs."""
    args = ck.get("args", {})
    if args.get("aux") != "distjepa" or "aux" not in ck:
        return None
    d_model = ck["cfg"]["d_model"]
    dyn = FutureJEPA(
        d_model,
        args.get("dyn_hidden") or round(8 * d_model / 3),
        head_type=args["dj_head"],
        n_proto=args["dj_proto"],
        tau=args["dj_tau"],
        init_beta=args["dj_beta"],
        norm_mode=args.get("dj_norm", "none"),
    ).to(dev).eval()
    dyn.load_state_dict(ck["aux"])
    horizon = args["dj_horizon"]
    T = ck["cfg"]["block_size"]
    rng = np.random.default_rng(12345)
    starts = rng.integers(0, len(vu) - T - 1, size=64)
    offs = np.arange(T)
    tok = torch.from_numpy(vu[starts[:, None] + offs].astype(np.int64)).to(dev)
    _, h = model(tok, return_hidden=True)
    gen = torch.Generator(device=dev).manual_seed(12345)
    hc, ht = sample_future_pairs(tok, h, horizon=horizon, n_per_seq=24, generator=gen)
    hc, ht = hc[:n_pairs], ht[:n_pairs]
    perm = torch.roll(torch.arange(len(hc), device=dev), 1)

    l_pred, l_var, l_tc = dyn.losses(hc, ht)
    # Identity predictor baseline: feed hc directly into head (bypassing pred)
    z_s = dyn.pred(hc)
    with torch.autocast(dev if isinstance(dev, str) else dev.type, enabled=False):
        if dyn.head_type == "dist_bern":
            from distjepa import bernoulli_kl_from_logits
            us_p, us_id, ut = dyn.head.logits(z_s), dyn.head.logits(hc), dyn.head.logits(ht)
            l_id = bernoulli_kl_from_logits(us_id, ut)
            l_shuf = bernoulli_kl_from_logits(us_p, ut[perm])
            ap, at = torch.sigmoid(us_p), torch.sigmoid(ut)
            P, Q = ap, at
            extra = {
                "mean_compat_pred": ap.mean().item(),
                "mean_compat_tgt": at.mean().item(),
                "min_proto_std_tgt": at.std(0).min().item(),
                "median_proto_std_tgt": at.std(0).median().item(),
                "dead_protos_std_lt_0.02": int((at.std(0) < 0.02).sum().item()),
                "beta_min_med_max": [dyn.head.beta.min().item(), dyn.head.beta.median().item(), dyn.head.beta.max().item()],
            }
        elif dyn.head_type == "dist_cat":
            us_p, us_id, ut = dyn.head.logits(z_s), dyn.head.logits(hc), dyn.head.logits(ht)
            lp_p, lp_id, lp_t = F.log_softmax(us_p, -1), F.log_softmax(us_id, -1), F.log_softmax(ut, -1)
            q = lp_t.exp()
            l_id = (q * (lp_t - lp_id)).sum(-1).mean()
            l_shuf = (q[perm] * (lp_t[perm] - lp_p)).sum(-1).mean()
            P, Q = lp_p.exp(), q
            r_bar = q.mean(0)
            eff_k = math.exp(-(r_bar * torch.log(r_bar + 1e-12)).sum().item())
            extra = {"eff_active_protos": eff_k, "max_proto_share": r_bar.max().item()}
        else:
            ps_p, ps_id, pt = dyn.head(z_s), dyn.head(hc), dyn.head(ht)
            l_id = 1.0 - F.cosine_similarity(ps_id, pt, -1).mean()
            l_shuf = 1.0 - F.cosine_similarity(ps_p, pt[perm], -1).mean()
            P, Q = ps_p, pt
            extra = {}

    # 1024-way centered retrieval in head output space
    Pc, Qc = P.double() - P.double().mean(0), Q.double() - Q.double().mean(0)
    S = F.normalize(Pc, dim=1) @ F.normalize(Qc, dim=1).T
    rank = (S >= S.diag()[:, None]).sum(1) - 1
    return {
        "head_type": dyn.head_type,
        "n_pairs": int(len(hc)),
        "align_pred": l_pred.item(),
        "align_identity": l_id.item(),
        "align_shuffled": l_shuf.item(),
        "vol_var": l_var.item(),
        "vol_tc": l_tc.item(),
        "eff_rank_pred_fp64": effective_rank(P.cpu()),
        "eff_rank_tgt_fp64": effective_rank(Q.cpu()),
        "retrieval_centered_top1": (rank == 0).float().mean().item(),
        "retrieval_centered_top10": (rank < 10).float().mean().item(),
        **extra,
    }


def resolve_ckpt(spec):
    if ":" in spec:
        folder, name = spec.split(":", 1)
        return name, ROOT / "runs" / folder / f"{name}.pt"
    return spec, OUT_DIR / f"{spec}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="checkpoint names in runs/012, or dir:name (e.g. 007:d384_l6)")
    ap.add_argument("--out", default="eval_012")
    ap.add_argument("--out-dir", default="012", help="output folder under runs/ (default 012)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = ROOT / "runs" / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    tok_sets = {k: [bpe.encode(w).ids[0] for w in ws if len(bpe.encode(w).ids) == 1] for k, ws in PAYOFF_WORDS.items()}
    name_ids = [bpe.token_to_id("Ġ" + n) for n in NAMES]
    decode = lambda ids: bpe.decode([int(t) for t in ids if t != data.EOT_ID])
    punct_ids = np.array([i for i in range(V) if re.search(r"[.!?]", bpe.decode([i]))])

    vu, _ = data.load_unseen("val", V)
    tr_st = stories(data.load_tokens("fit", V), 6000, 512)
    te_st = stories(vu, 3000, 512)
    beh_items = agreement_items(50, seed=0) + location_items(25, seed=0)
    beh_enc = encode_items(beh_items, bpe)

    layer_names = ["L4", "L5", "L6_pre_lnf", "L6_post_lnf"]
    out = {"env": env_info(dev), "models": {}, "layer_names": layer_names}
    pos_r2 = None
    t0 = time.perf_counter()

    for spec in args.models:
        name, path = resolve_ckpt(spec)
        m, ck = load_gpt(path, dev)
        ce = decomposed_stream_ce(m, vu, dev)
        payoff = payoff_token_ce(m, vu, tok_sets, dev)
        head_diag = future_head_diag(m, ck, vu, dev)

        margins = score_behavior(m, beh_enc, dev)
        beh = {
            "agr_conflict": summarize(beh_items, margins, lambda it: it.task == "agreement" and it.meta["conflict"]),
            "agr_P_S": summarize(beh_items, margins, lambda it: it.task == "agreement" and it.cell == "P_S"),
            "agr_S_P": summarize(beh_items, margins, lambda it: it.task == "agreement" and it.cell == "S_P"),
            "loc_all": summarize(beh_items, margins, lambda it: it.task == "location"),
            "loc_fact": summarize(beh_items, margins, lambda it: it.task == "location" and it.meta["form"] == "fact"),
            "loc_search": summarize(beh_items, margins, lambda it: it.task == "location" and it.meta["form"] == "search"),
        }

        Xtr, ltr = collect_selected_layers(m, tr_st, 16, dev, np.random.default_rng(0), name_ids, punct_ids, decode)
        Xte, lte = collect_selected_layers(m, te_st, 16, dev, np.random.default_rng(1), name_ids, punct_ids, decode)
        ptr, pte = ltr.pop("position"), lte.pop("position")
        gtr, _ = ltr.pop("story"), lte.pop("story")
        if pos_r2 is None:
            onehot = lambda q: F.one_hot(torch.from_numpy(q.astype(np.int64)), 512).float()
            mtr, mte = ~np.isnan(ltr["to_end"]), ~np.isnan(lte["to_end"])
            pos_r2 = fit_ridge(onehot(ptr[mtr]), ltr["to_end"][mtr], onehot(pte[mte]), lte["to_end"][mte])
            out["to_end_position_only"] = pos_r2

        prb = {}
        for li, ln in enumerate(layer_names):
            r = {"eff_rank_fp64": effective_rank(Xte[li])}
            for k in ["fut_1", "fut_4", "fut_8", "fut_16", "to_end"]:
                mtr = ~np.isnan(ltr[k]) if k == "to_end" else ltr[k] >= 0
                mte = ~np.isnan(lte[k]) if k == "to_end" else lte[k] >= 0
                if k == "to_end":
                    r[k] = fit_ridge(Xtr[li][mtr], ltr[k][mtr], Xte[li][mte], lte[k][mte])
                    r["to_end_fewshot_r2"] = {
                        str(ns): fit_ridge(Xtr[li][mtr & (gtr < ns)], ltr[k][mtr & (gtr < ns)],
                                           Xte[li][mte], lte[k][mte])["r2"]
                        for ns in [100, 500]
                    }
                else:
                    r[k] = fit_softmax(Xtr[li][mtr], ltr[k][mtr].astype(np.int64),
                                       Xte[li][mte], lte[k][mte].astype(np.int64), V, dev, gtr[mtr],
                                       wds=(FIXED_WD[k],))
                    if k == "fut_8":
                        r["fut_8_fewshot_gain"] = {
                            str(ns): fit_softmax(Xtr[li][mtr & (gtr < ns)], ltr[k][mtr & (gtr < ns)].astype(np.int64),
                                                 Xte[li][mte], lte[k][mte].astype(np.int64), V, dev, gtr[mtr & (gtr < ns)],
                                                 wds=(FIXED_WD[k],))["gain"]
                            for ns in [250, 1000]
                        }
            prb[ln] = r

        p0 = pos_r2["r2"]
        out["models"][name] = {"ckpt": str(path), "step": ck.get("step"), "ce": ce, "payoff_ce": payoff,
                               "behavior": beh, "probes": prb, "head_diag": head_diag}
        print(f"[EVAL] {name:18s} vu={ce['all_ce']:.4f} (names={payoff['names']['ce']:.3f} pron={payoff['pronouns']['ce']:.3f}) "
              f"agr={beh['agr_conflict']['acc']:.3f} "
              f"L4(f8={prb['L4']['fut_8']['gain']:.3f},te={prb['L4']['to_end']['r2']-p0:.3f}) "
              f"L6post(f8={prb['L6_post_lnf']['fut_8']['gain']:.3f},te={prb['L6_post_lnf']['to_end']['r2']-p0:.3f},fs100={prb['L6_post_lnf']['to_end_fewshot_r2']['100']-p0:.3f})",
              flush=True)
        if head_diag:
            print(f"       head={head_diag['head_type']} align(pred={head_diag['align_pred']:.4f} id={head_diag['align_identity']:.4f} "
                  f"shuf={head_diag['align_shuffled']:.4f}) ret1={head_diag['retrieval_centered_top1']:.3f} "
                  f"erank={head_diag['eff_rank_tgt_fp64']:.1f}", flush=True)
        del m
        (out_dir / f"{args.out}.json").write_text(json.dumps(out, indent=1, default=float))

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    path = out_dir / f"{args.out}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path, "in", out["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
