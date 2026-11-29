"""Report 012 Phase 1 diagnostics on existing checkpoints (zero training).

  python -m diag_012 --part ce        # EOT vs in-story CE decomposition on val_unseen
  python -m diag_012 --part behavior  # agreement + location screen on E0, NextLat, MTP, LLM-JEPA
  python -m diag_012 --part probes    # L4/L5/L6/L6-post-ln_f + few-shot probes on E0, NextLat, MTP
  python -m diag_012                  # run all three parts -> runs/012/existing_diag.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from baselines import env_info
from gpt import GPT, GPTConfig, score_windows
from interpretability.behavior import encode_items, score as score_behavior, summarize
from interpretability.tasks import agreement_items, location_items
from probes import (FIXED_WD, FUT_K, NAMES, collect, effective_rank, fit_ridge,
                    fit_softmax, residuals, stories)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "012"
V = 4096


def load_gpt(path, dev, random_init=False):
    ck = torch.load(path, map_location=dev)
    torch.manual_seed(0)
    m = GPT(GPTConfig(**ck["cfg"])).to(dev)
    if not random_init:
        m.load_state_dict(ck["model"])
    return m.eval(), ck


@torch.no_grad()
def decomposed_stream_ce(model, stream, dev, T=None, stride=None, batch=32, amp=True):
    """Exact stream CE split into all, in-story (tgt!=EOT), closing-EOT (tgt==EOT),
    and story-start (prev==EOT) targets."""
    T = T or model.cfg.block_size
    stride = stride or T // 2
    n = len(stream) - 1
    wins = score_windows(n, min(T, n), stride)
    Tw = min(T, n)
    sums = {"all": 0.0, "story": 0.0, "eot": 0.0, "after_eot": 0.0}
    cnts = {k: 0 for k in sums}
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
        prv = tok[:, :-1]
        masks = {
            "all": m,
            "story": m & (tgt != data.EOT_ID),
            "eot": m & (tgt == data.EOT_ID),
            "after_eot": m & (prv == data.EOT_ID),
        }
        for k, mk in masks.items():
            sums[k] += nll[mk].double().sum().item()
            cnts[k] += int(mk.sum().item())
    return {f"{k}_ce": sums[k] / max(cnts[k], 1) for k in sums} | {f"{k}_n": cnts[k] for k in cnts}


@torch.no_grad()
def unpacked_story_ce(model, sts, dev, batch=64, amp=True):
    """Exact CE when each story is scored alone from position 0: [EOT, s_1, ..., s_L, EOT]."""
    sums = {"all": 0.0, "story": 0.0, "eot": 0.0, "after_eot": 0.0}
    cnts = {k: 0 for k in sums}
    model.eval()
    for a in range(0, len(sts), batch):
        chunk = sts[a:a + batch]
        L = max(len(s) for s in chunk)
        tok = torch.zeros(len(chunk), L, dtype=torch.long, device=dev)
        valid = torch.zeros(len(chunk), L - 1, dtype=torch.bool, device=dev)
        for i, s in enumerate(chunk):
            tok[i, :len(s)] = torch.from_numpy(s)
            valid[i, :len(s) - 1] = True
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and str(dev).startswith("cuda")):
            logits = model(tok[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), tok[:, 1:], reduction="none")
        tgt, prv = tok[:, 1:], tok[:, :-1]
        masks = {
            "all": valid,
            "story": valid & (tgt != data.EOT_ID),
            "eot": valid & (tgt == data.EOT_ID),
            "after_eot": valid & (prv == data.EOT_ID),
        }
        for k, mk in masks.items():
            sums[k] += nll[mk].double().sum().item()
            cnts[k] += int(mk.sum().item())
    return {f"{k}_ce": sums[k] / max(cnts[k], 1) for k in sums} | {f"{k}_n": cnts[k] for k in cnts}


def run_ce_decomp(dev):
    vu, _ = data.load_unseen("val", V)
    sts = stories(vu, 2000, 512)
    ckpts = [
        ("e0_s0", ROOT / "runs/007/d384_l6.pt"),
        ("e0_s1", ROOT / "runs/007/d384_l6_s1.pt"),
        ("e0_s2", ROOT / "runs/007/d384_l6_s2.pt"),
        ("nextlat_l0.1_s0", ROOT / "runs/010/nextlat_l0.1_s0.pt"),
        ("mtp_k2_l0.1_s0", ROOT / "runs/010/mtp_k2_l0.1_s0.pt"),
        ("e0paired_s0", ROOT / "runs/011/e0paired_s0.pt"),
        ("e0paired_s1", ROOT / "runs/011/e0paired_s1.pt"),
        ("e0paired_s2", ROOT / "runs/011/e0paired_s2.pt"),
        ("llmjepa_l1_s0", ROOT / "runs/011/llmjepa_l1_s0.pt"),
        ("llmjepa_l1_s1", ROOT / "runs/011/llmjepa_l1_s1.pt"),
        ("llmjepa_l1_s2", ROOT / "runs/011/llmjepa_l1_s2.pt"),
        ("llmjepa_sg_l1_s0", ROOT / "runs/011/llmjepa_sg_l1_s0.pt"),
        ("llmjepa_sg_l1_s1", ROOT / "runs/011/llmjepa_sg_l1_s1.pt"),
        ("llmjepa_sg_l1_s2", ROOT / "runs/011/llmjepa_sg_l1_s2.pt"),
        ("vol_w0.01_s0_full", ROOT / "runs/011/vol_w0.01_s0_full.pt"),
        ("vol_w0.01_s1_full", ROOT / "runs/011/vol_w0.01_s1_full.pt"),
        ("vol_w0.01_s2_full", ROOT / "runs/011/vol_w0.01_s2_full.pt"),
        ("vol_tc0.01_s0_full", ROOT / "runs/011/vol_tc0.01_s0_full.pt"),
        ("vol_tc0.01_s1_full", ROOT / "runs/011/vol_tc0.01_s1_full.pt"),
        ("vol_tc0.01_s2_full", ROOT / "runs/011/vol_tc0.01_s2_full.pt"),
        ("vol_var0.01_s0_full", ROOT / "runs/011/vol_var0.01_s0_full.pt"),
    ]
    out = {}
    for name, path in ckpts:
        if not path.exists():
            continue
        m, _ = load_gpt(path, dev)
        packed = decomposed_stream_ce(m, vu, dev)
        unpacked = unpacked_story_ce(m, sts, dev)
        out[name] = {"packed_val_unseen": packed, "unpacked_2k_val_unseen": unpacked}
        print(f"[CE] {name:20s} all={packed['all_ce']:.4f} story={packed['story_ce']:.4f} "
              f"eot={packed['eot_ce']:.3f} after_eot={packed['after_eot_ce']:.3f} | "
              f"unpacked_story={unpacked['story_ce']:.4f} unpacked_eot={unpacked['eot_ce']:.3f}", flush=True)
        del m
    return out


def run_behavior(dev):
    torch.backends.cuda.matmul.allow_tf32 = False
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    items = agreement_items(50, seed=0) + location_items(25, seed=0)
    enc = encode_items(items, bpe)
    ckpts = [
        ("d512_l8", ROOT / "runs/007/d512_l8.pt"),
        ("e0_s0", ROOT / "runs/007/d384_l6.pt"),
        ("e0_s1", ROOT / "runs/007/d384_l6_s1.pt"),
        ("e0_s2", ROOT / "runs/007/d384_l6_s2.pt"),
        ("nextlat_l0.1_s0", ROOT / "runs/010/nextlat_l0.1_s0.pt"),
        ("nextlat_l0.1_s1", ROOT / "runs/010/nextlat_l0.1_s1.pt"),
        ("nextlat_l0.1_s2", ROOT / "runs/010/nextlat_l0.1_s2.pt"),
        ("nextlat_l1_s0", ROOT / "runs/010/nextlat_l1_s0.pt"),
        ("mtp_k2_l0.1_s0", ROOT / "runs/010/mtp_k2_l0.1_s0.pt"),
        ("mtp_k2_l0.1_s1", ROOT / "runs/010/mtp_k2_l0.1_s1.pt"),
        ("mtp_k2_l0.1_s2", ROOT / "runs/010/mtp_k2_l0.1_s2.pt"),
        ("e0paired_s0", ROOT / "runs/011/e0paired_s0.pt"),
        ("llmjepa_l1_s0", ROOT / "runs/011/llmjepa_l1_s0.pt"),
        ("vol_w0.01_s0_full", ROOT / "runs/011/vol_w0.01_s0_full.pt"),
        ("vol_tc0.01_s0_full", ROOT / "runs/011/vol_tc0.01_s0_full.pt"),
    ]
    out = {}
    for name, path in ckpts:
        if not path.exists():
            continue
        m, _ = load_gpt(path, dev)
        margins = score_behavior(m, enc, dev)
        r = {
            "agr_conflict": summarize(items, margins, lambda it: it.task == "agreement" and it.meta["conflict"]),
            "agr_S_P": summarize(items, margins, lambda it: it.task == "agreement" and it.cell == "S_P"),
            "agr_P_S": summarize(items, margins, lambda it: it.task == "agreement" and it.cell == "P_S"),
            "agr_match": summarize(items, margins, lambda it: it.task == "agreement" and not it.meta["conflict"]),
            "loc_all": summarize(items, margins, lambda it: it.task == "location"),
            "loc_fact": summarize(items, margins, lambda it: it.task == "location" and it.meta["form"] == "fact"),
            "loc_search": summarize(items, margins, lambda it: it.task == "location" and it.meta["form"] == "search"),
        }
        out[name] = r
        print(f"[BEH] {name:20s} agr_conf={r['agr_conflict']['acc']:.3f} (m={r['agr_conflict']['margin']:+.2f}) "
              f"P_S={r['agr_P_S']['acc']:.2f} S_P={r['agr_S_P']['acc']:.2f} "
              f"loc={r['loc_all']['acc']:.3f} (fact={r['loc_fact']['acc']:.3f} srch={r['loc_search']['acc']:.3f})",
              flush=True)
        del m
    return out


@torch.no_grad()
def collect_selected_layers(model, sts, per_story, dev, rng, name_ids, punct_ids, decode, batch=64):
    """Collect L4, L5, L6 (pre-ln_f), and L6_lnf (post-ln_f) activations + labels."""
    from probes import ending_label, labels as make_labels
    acts, labs = [], {}
    model.eval()
    for a in range(0, len(sts), batch):
        chunk = sts[a:a + batch]
        L = max(len(s) for s in chunk)
        idx = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, s in enumerate(chunk):
            idx[i, :len(s)] = torch.from_numpy(s)
        R = residuals(model, idx.to(dev))
        sel = [R[4], R[5], R[-1], model.ln_f(R[-1])]
        rows, cols = [], []
        for i, s in enumerate(chunk):
            pos = np.sort(rng.choice(np.arange(1, len(s) - 1), min(per_story, len(s) - 2), replace=False))
            rows += [i] * len(pos)
            cols += pos.tolist()
            lab = make_labels(s, pos, name_ids, ending_label(decode(s)), punct_ids)
            lab["story"] += a + i
            for k, v in lab.items():
                labs.setdefault(k, []).append(v)
        r, c = torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)
        acts.append(torch.stack([h[r, c] for h in sel]).float().cpu())
    return torch.cat(acts, 1), {k: np.concatenate(v) for k, v in labs.items()}


def run_probes_lnf_and_fewshot(dev):
    torch.backends.cuda.matmul.allow_tf32 = False
    import re
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    name_ids = [bpe.token_to_id("Ġ" + n) for n in NAMES]
    decode = lambda ids: bpe.decode([int(t) for t in ids if t != data.EOT_ID])
    punct_ids = np.array([i for i in range(V) if re.search(r"[.!?]", bpe.decode([i]))])
    tr_st = stories(data.load_tokens("fit", V), 6000, 512)
    te_st = stories(data.load_unseen("val", V)[0], 3000, 512)
    layer_names = ["L4", "L5", "L6_pre_lnf", "L6_post_lnf"]
    ckpts = [
        ("e0_s0", ROOT / "runs/007/d384_l6.pt", False),
        ("e0_s1", ROOT / "runs/007/d384_l6_s1.pt", False),
        ("e0_s2", ROOT / "runs/007/d384_l6_s2.pt", False),
        ("nextlat_l0.1_s0", ROOT / "runs/010/nextlat_l0.1_s0.pt", False),
        ("nextlat_l0.1_s1", ROOT / "runs/010/nextlat_l0.1_s1.pt", False),
        ("nextlat_l0.1_s2", ROOT / "runs/010/nextlat_l0.1_s2.pt", False),
        ("mtp_k2_l0.1_s0", ROOT / "runs/010/mtp_k2_l0.1_s0.pt", False),
        ("mtp_k2_l0.1_s1", ROOT / "runs/010/mtp_k2_l0.1_s1.pt", False),
        ("mtp_k2_l0.1_s2", ROOT / "runs/010/mtp_k2_l0.1_s2.pt", False),
    ]
    out = {"layer_names": layer_names, "models": {}}
    pos_r2 = None
    for name, path, rnd in ckpts:
        m, _ = load_gpt(path, dev, random_init=rnd)
        Xtr, ltr = collect_selected_layers(m, tr_st, 16, dev, np.random.default_rng(0), name_ids, punct_ids, decode)
        Xte, lte = collect_selected_layers(m, te_st, 16, dev, np.random.default_rng(1), name_ids, punct_ids, decode)
        ptr, pte = ltr.pop("position"), lte.pop("position")
        gtr, _ = ltr.pop("story"), lte.pop("story")
        if pos_r2 is None:
            onehot = lambda q: F.one_hot(torch.from_numpy(q.astype(np.int64)), 512).float()
            mtr, mte = ~np.isnan(ltr["to_end"]), ~np.isnan(lte["to_end"])
            pos_r2 = fit_ridge(onehot(ptr[mtr]), ltr["to_end"][mtr], onehot(pte[mte]), lte["to_end"][mte])
            out["to_end_position_only"] = pos_r2
        res = {}
        for li, ln in enumerate(layer_names):
            r = {"eff_rank": effective_rank(Xte[li])}
            for k in ["fut_1", "fut_4", "fut_8", "fut_16", "to_end"]:
                mtr = ~np.isnan(ltr[k]) if k == "to_end" else ltr[k] >= 0
                mte = ~np.isnan(lte[k]) if k == "to_end" else lte[k] >= 0
                if k == "to_end":
                    r[k] = fit_ridge(Xtr[li][mtr], ltr[k][mtr], Xte[li][mte], lte[k][mte])
                    # few-shot ridge on 100 and 500 stories (1.6k and 8k positions)
                    fs = {}
                    for ns in [100, 500]:
                        sub = mtr & (gtr < ns)
                        fs[str(ns)] = fit_ridge(Xtr[li][sub], ltr[k][sub], Xte[li][mte], lte[k][mte])["r2"]
                    r["to_end_fewshot_r2"] = fs
                else:
                    r[k] = fit_softmax(Xtr[li][mtr], ltr[k][mtr].astype(np.int64),
                                       Xte[li][mte], lte[k][mte].astype(np.int64), V, dev, gtr[mtr],
                                       wds=(FIXED_WD[k],))
            res[ln] = r
        out["models"][name] = res
        p0 = pos_r2["r2"]
        print(f"[PRB] {name:16s} L4(f8={res['L4']['fut_8']['gain']:.3f},te={res['L4']['to_end']['r2']-p0:.3f}) "
              f"L6pre(f8={res['L6_pre_lnf']['fut_8']['gain']:.3f},te={res['L6_pre_lnf']['to_end']['r2']-p0:.3f},f1={res['L6_pre_lnf']['fut_1']['gain']:.3f}) "
              f"L6post(f8={res['L6_post_lnf']['fut_8']['gain']:.3f},te={res['L6_post_lnf']['to_end']['r2']-p0:.3f},f1={res['L6_post_lnf']['fut_1']['gain']:.3f}) "
              f"fs100_L6post={res['L6_post_lnf']['to_end_fewshot_r2']['100']-p0:.3f}", flush=True)
        del m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "ce", "behavior", "probes"], default="all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "existing_diag.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["env"] = env_info(args.device)
    t0 = time.perf_counter()
    if args.part in ("all", "ce"):
        out["ce_decomp"] = run_ce_decomp(args.device)
        path.write_text(json.dumps(out, indent=1, default=float))
    if args.part in ("all", "behavior"):
        out["behavior"] = run_behavior(args.device)
        path.write_text(json.dumps(out, indent=1, default=float))
    if args.part in ("all", "probes"):
        out["probes_lnf"] = run_probes_lnf_and_fewshot(args.device)
        path.write_text(json.dumps(out, indent=1, default=float))
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path, "in", out["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
