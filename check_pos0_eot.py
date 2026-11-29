"""Causal test of the pos-0 EOT mode-switch in Report 010's combined VC models (report 012).

  python -m check_pos0_eot

During Report 010 training, every JEPA view starts with EOT at position 0, whereas random
512-token CE windows almost never have EOT at position 0 (~0.5%). If combined VC learned
to use (pos 0 == EOT) as a mode switch into JEPA+VC behavior, then:
  1. Scoring val_unseen stories from [EOT, story...] (pos 0 == EOT) degrades CE sharply.
  2. Prepending a short unrelated prefix before EOT (putting EOT at pos 16 instead of 0)
     will immediately restore normal story CE AND normal L4/L6 probes!
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from diag_012 import load_gpt
from probes import FIXED_WD, NAMES, effective_rank, fit_ridge, fit_softmax, residuals, stories

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "012"
V = 4096


@torch.no_grad()
def story_ce_with_offset(model, sts, dev, prefix_tokens=None, batch=64):
    """Score non-EOT story tokens of `sts` (each [EOT, s_1, ..., s_L, EOT]).
    If prefix_tokens is given (1-D array, not starting with EOT), prepend it so the
    story's leading EOT sits at position len(prefix_tokens) instead of position 0.
    Also records per-position CE buckets (story tokens 1..10, 11..50, 51+)."""
    pre = np.array([], dtype=np.int64) if prefix_tokens is None else np.asarray(prefix_tokens, dtype=np.int64)
    off = len(pre)
    tot, cnt = 0.0, 0
    buckets = {"1_10": [0.0, 0], "11_50": [0.0, 0], "51_plus": [0.0, 0]}
    model.eval()
    for a in range(0, len(sts), batch):
        chunk = sts[a:a + batch]
        max_s = min(512 - off, max(len(s) for s in chunk))
        L = off + max_s
        tok = torch.zeros(len(chunk), L, dtype=torch.long, device=dev)
        if off:
            tok[:, :off] = torch.from_numpy(pre)
        for i, s in enumerate(chunk):
            s_cut = s[:max_s]
            tok[i, off:off + len(s_cut)] = torch.from_numpy(s_cut)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
            logits = model(tok[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), tok[:, 1:], reduction="none")
        for i, s in enumerate(chunk):
            s_len = min(len(s), max_s)
            # story token targets sit at tok indices off+1 .. off+s_len-2 (excluding closing EOT if closed)
            end = s_len - 1 if s[s_len - 1] == data.EOT_ID else s_len
            # target index j in tok corresponds to nll index j - 1
            if end <= 1:
                continue
            vals = nll[i, off:off + end - 1].double()
            tot += vals.sum().item()
            cnt += vals.numel()
            for bname, lo, hi in [("1_10", 0, 10), ("11_50", 10, 50), ("51_plus", 50, vals.numel())]:
                sl = vals[lo:min(hi, vals.numel())]
                if sl.numel():
                    buckets[bname][0] += sl.sum().item()
                    buckets[bname][1] += sl.numel()
    return {
        "story_ce": tot / max(cnt, 1),
        "n_tokens": cnt,
        "by_pos": {k: v[0] / max(v[1], 1) for k, v in buckets.items()},
    }


@torch.no_grad()
def collect_l4_l6_with_offset(model, sts, per_story, dev, rng, name_ids, punct_ids, decode, prefix_tokens=None, batch=64):
    """Same as probes.collect for L4 and L6, optionally prepending prefix_tokens before EOT."""
    from probes import ending_label, labels as make_labels
    pre = np.array([], dtype=np.int64) if prefix_tokens is None else np.asarray(prefix_tokens, dtype=np.int64)
    off = len(pre)
    max_s = 512 - off
    acts, labs = [], {}
    model.eval()
    for a in range(0, len(sts), batch):
        chunk = [s[:max_s] for s in sts[a:a + batch]]
        L = off + max(len(s) for s in chunk)
        idx = torch.zeros(len(chunk), L, dtype=torch.long)
        if off:
            idx[:, :off] = torch.from_numpy(pre)
        for i, s in enumerate(chunk):
            idx[i, off:off + len(s)] = torch.from_numpy(s)
        R = residuals(model, idx.to(dev))
        sel = [R[4], R[6]]
        rows, cols = [], []
        for i, s in enumerate(chunk):
            pos = np.sort(rng.choice(np.arange(1, len(s) - 1), min(per_story, len(s) - 2), replace=False))
            rows += [i] * len(pos)
            cols += (pos + off).tolist()
            lab = make_labels(s, pos, name_ids, ending_label(decode(s)), punct_ids)
            lab["story"] += a + i
            for k, v in lab.items():
                labs.setdefault(k, []).append(v)
        r, c = torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)
        acts.append(torch.stack([h[r, c] for h in sel]).float().cpu())
    return torch.cat(acts, 1), {k: np.concatenate(v) for k, v in labs.items()}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vu, _ = data.load_unseen("val", V)
    sts_ce = stories(vu, 2000, 496)
    # Grab a normal 16-token non-EOT story snippet as the dummy prefix (from fit, not val)
    fit = data.load_tokens("fit", V)
    pre16 = fit[10:26].astype(np.int64)
    assert (pre16 != data.EOT_ID).all()
    pre1 = fit[10:11].astype(np.int64)

    models = [
        ("e0_s0", ROOT / "runs/007/d384_l6.pt"),
        ("e0paired_s0", ROOT / "runs/011/e0paired_s0.pt"),
        ("e0paired_s1", ROOT / "runs/011/e0paired_s1.pt"),
        ("e0paired_s2", ROOT / "runs/011/e0paired_s2.pt"),
        ("llmjepa_l1_s0", ROOT / "runs/011/llmjepa_l1_s0.pt"),
        ("vol_w0.01_s0_full", ROOT / "runs/011/vol_w0.01_s0_full.pt"),
        ("vol_w0.01_s1_full", ROOT / "runs/011/vol_w0.01_s1_full.pt"),
        ("vol_w0.01_s2_full", ROOT / "runs/011/vol_w0.01_s2_full.pt"),
        ("vol_tc0.01_s0_full", ROOT / "runs/011/vol_tc0.01_s0_full.pt"),
        ("vol_var0.01_s0_full", ROOT / "runs/011/vol_var0.01_s0_full.pt"),
    ]
    out = {"prefix_16_ids": pre16.tolist(), "ce_offset": {}, "probe_offset": {}}
    for name, path in models:
        m, _ = load_gpt(path, dev)
        c0 = story_ce_with_offset(m, sts_ce, dev, prefix_tokens=None)
        c1 = story_ce_with_offset(m, sts_ce, dev, prefix_tokens=pre1)
        c16 = story_ce_with_offset(m, sts_ce, dev, prefix_tokens=pre16)
        out["ce_offset"][name] = {"pos0_eot": c0, "pos1_eot": c1, "pos16_eot": c16}
        print(f"[POS0] {name:20s} pos0={c0['story_ce']:.4f} (1-10:{c0['by_pos']['1_10']:.3f} 51+:{c0['by_pos']['51_plus']:.3f}) "
              f"| pos1={c1['story_ce']:.4f} | pos16={c16['story_ce']:.4f} "
              f"(delta pos0-pos16 = {c0['story_ce'] - c16['story_ce']:+.4f})", flush=True)
        del m

    # Now check L4 fut_8 and to_end probes with pos0 vs pos16 on e0paired_s0, llmjepa_l1_s0, vol_w0.01_s0_full!
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    name_ids = [bpe.token_to_id("Ġ" + n) for n in NAMES]
    decode = lambda ids: bpe.decode([int(t) for t in ids if t != data.EOT_ID])
    punct_ids = np.array([i for i in range(V) if re.search(r"[.!?]", bpe.decode([i]))])
    tr_st = stories(fit, 6000, 496)
    te_st = stories(vu, 3000, 496)

    pos_r2 = None
    for name in ["e0paired_s0", "llmjepa_l1_s0", "vol_w0.01_s0_full"]:
        path = ROOT / f"runs/011/{name}.pt"
        m, _ = load_gpt(path, dev)
        res = {}
        for mode, pre in [("pos0_eot", None), ("pos16_eot", pre16)]:
            Xtr, ltr = collect_l4_l6_with_offset(m, tr_st, 16, dev, np.random.default_rng(0), name_ids, punct_ids, decode, pre)
            Xte, lte = collect_l4_l6_with_offset(m, te_st, 16, dev, np.random.default_rng(1), name_ids, punct_ids, decode, pre)
            ptr, pte = ltr.pop("position"), lte.pop("position")
            gtr, _ = ltr.pop("story"), lte.pop("story")
            if pos_r2 is None:
                onehot = lambda q: F.one_hot(torch.from_numpy(q.astype(np.int64)), 512).float()
                mtr, mte = ~np.isnan(ltr["to_end"]), ~np.isnan(lte["to_end"])
                pos_r2 = fit_ridge(onehot(ptr[mtr]), ltr["to_end"][mtr], onehot(pte[mte]), lte["to_end"][mte])["r2"]
                out["to_end_pos_r2"] = pos_r2
            mr = {}
            for li, ln in enumerate(["L4", "L6"]):
                mtr_f, mte_f = ltr["fut_8"] >= 0, lte["fut_8"] >= 0
                f8 = fit_softmax(Xtr[li][mtr_f], ltr["fut_8"][mtr_f].astype(np.int64),
                                 Xte[li][mte_f], lte["fut_8"][mte_f].astype(np.int64), V, dev, gtr[mtr_f],
                                 wds=(FIXED_WD["fut_8"],))["gain"]
                mtr_t, mte_t = ~np.isnan(ltr["to_end"]), ~np.isnan(lte["to_end"])
                te = fit_ridge(Xtr[li][mtr_t], ltr["to_end"][mtr_t], Xte[li][mte_t], lte["to_end"][mte_t])["r2"] - pos_r2
                mr[ln] = {"fut_8": f8, "to_end_over_pos": te, "eff_rank": effective_rank(Xte[li])}
            res[mode] = mr
            print(f"[POS0-PRB] {name:18s} {mode:9s} L4(f8={mr['L4']['fut_8']:.3f},te={mr['L4']['to_end_over_pos']:.3f}) "
                  f"L6(f8={mr['L6']['fut_8']:.3f},te={mr['L6']['to_end_over_pos']:.3f})", flush=True)
        out["probe_offset"][name] = res
        del m

    p = OUT_DIR / "pos0_eot_check.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
