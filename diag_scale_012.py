"""Quick scale, logit-norm, and prototype-geometry diagnostic for report 012.

Checks the Error-Juicing / radial-scale hypothesis across all 7 evaluated
checkpoints in eval_full_s0, and prints compact aggregates from existing_diag.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from diag_012 import load_gpt
from distjepa import DistHead, FutureJEPA, sample_future_pairs
from eval_012 import resolve_ckpt

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "012"
V = 4096


def build_head(ck, device):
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
    ).to(device).eval()
    dyn.load_state_dict(ck["aux"])
    return dyn


def measure_model_scales(spec: str, device: str, x_val: torch.Tensor) -> dict:
    _, path = resolve_ckpt(spec)
    m, ck = load_gpt(path, device)
    args = ck.get("args", {})
    m.eval()

    w_lnf = m.ln_f.weight.detach().float()
    w_tok = m.tok.weight.detach().float()
    row_norms_tok = w_tok.norm(dim=-1)

    with torch.no_grad():
        B, T = x_val.shape
        pos = torch.arange(T, device=device)
        h = m.tok(x_val) + m.pos(pos)
        h_l4 = None
        for idx, blk in enumerate(m.blocks):
            h = blk(h)
            if idx == 3:
                h_l4 = h.detach().float()
        h_pre = h.detach().float()
        h_post = m.ln_f(h).detach().float()
        logits = m.head(m.ln_f(h)).float()
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

        out = {
            "lnf_weight_rms": float(w_lnf.pow(2).mean().sqrt().item()),
            "lnf_weight_min": float(w_lnf.min().item()),
            "lnf_weight_max": float(w_lnf.max().item()),
            "tok_row_norm_mean": float(row_norms_tok.mean().item()),
            "tok_row_norm_std": float(row_norms_tok.std().item()),
            "h_l4_norm_mean": float(h_l4.norm(dim=-1).mean().item()),
            "h_pre_norm_mean": float(h_pre.norm(dim=-1).mean().item()),
            "h_post_norm_mean": float(h_post.norm(dim=-1).mean().item()),
            "h_post_norm_std": float(h_post.norm(dim=-1).std().item()),
            "logit_std": float(logits.std().item()),
            "logit_max_minus_mean": float((logits.max(dim=-1).values - logits.mean(dim=-1)).mean().item()),
            "next_tok_entropy": float(ent.mean().item()),
        }

        dyn = build_head(ck, device)
        if dyn is not None:
            hd = {"head_type": dyn.head_type}
            g = torch.Generator(device=device).manual_seed(0)
            hc, ht = sample_future_pairs(
                x_val, h_post, horizon=int(args.get("dj_horizon", 8)),
                n_per_seq=int(args.get("dj_per_seq", 16)), generator=g,
            )
            z_s = dyn.pred(hc)
            hd["pred_norm_mean"] = float(z_s.norm(dim=-1).mean().item())
            hd["tgt_norm_mean"] = float(ht.norm(dim=-1).mean().item())
            if isinstance(dyn.head, DistHead):
                mu = dyn.head.mu.detach().float()
                hd["mu_norm_mean"] = float(mu.norm(dim=-1).mean().item())
                hd["mu_norm_std"] = float(mu.norm(dim=-1).std().item())
                if dyn.head.beta is not None:
                    b = dyn.head.beta.detach().float()
                    hd["beta_mean"] = float(b.mean().item())
                d_t = dyn.head.distances(ht)
                d_p = dyn.head.distances(z_s)
                hd["dist_tgt_mean"] = float(d_t.mean().item())
                hd["dist_tgt_std"] = float(d_t.std().item())
                hd["dist_tgt_min_per_sample_mean"] = float(d_t.min(dim=-1).values.mean().item())
                hd["dist_pred_mean"] = float(d_p.mean().item())
                hd["dist_pred_min_per_sample_mean"] = float(d_p.min(dim=-1).values.mean().item())
                u_t = dyn.head.logits(ht)
                u_p = dyn.head.logits(z_s)
                hd["head_logit_std_tgt"] = float(u_t.std().item())
                hd["head_logit_std_pred"] = float(u_p.std().item())
                if dyn.head.mode == "categorical":
                    q = F.softmax(u_t, dim=-1)
                    p = F.softmax(u_p, dim=-1)
                    hd["tgt_ent_mean"] = float((-(q * q.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
                    hd["pred_ent_mean"] = float((-(p * p.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
                    hd["tgt_max_prob_mean"] = float(q.max(dim=-1).values.mean().item())
                    hd["pred_max_prob_mean"] = float(p.max(dim=-1).values.mean().item())
                    top2 = d_t.topk(2, dim=-1, largest=False).values
                    hd["dist_gap_top2_minus_top1_tgt"] = float((top2[:, 1] - top2[:, 0]).mean().item())
            out["head_scale"] = hd

    # Single-batch gradient norm wrt h_post (CE vs aux)
    m.zero_grad(set_to_none=True)
    inp = x_val[:, :-1]
    tgt = x_val[:, 1:]
    pos = torch.arange(inp.shape[1], device=device)
    h = m.tok(inp) + m.pos(pos)
    for blk in m.blocks:
        h = blk(h)
    h_post_g = m.ln_f(h)
    h_post_g.retain_grad()
    loss_ce = F.cross_entropy(m.head(h_post_g).reshape(-1, V), tgt.reshape(-1))
    loss_ce.backward()
    out["ce_grad_h_post_norm"] = float(h_post_g.grad.float().norm().item())

    dyn = build_head(ck, device)
    if dyn is not None:
        m.zero_grad(set_to_none=True)
        h = m.tok(inp) + m.pos(pos)
        for blk in m.blocks:
            h = blk(h)
        h_post_g2 = m.ln_f(h)
        h_post_g2.retain_grad()
        g = torch.Generator(device=device).manual_seed(0)
        hc, ht = sample_future_pairs(
            inp, h_post_g2, horizon=int(args.get("dj_horizon", 8)),
            n_per_seq=int(args.get("dj_per_seq", 16)), generator=g,
        )
        l_align, l_var, l_tc = dyn.losses(hc, ht)
        loss_aux = (float(args.get("lam", 1.0)) * l_align
                    + float(args.get("vol_var", 0.0)) * l_var
                    + float(args.get("vol_tc", 0.0)) * l_tc)
        loss_aux.backward()
        out["aux_grad_h_post_norm"] = float(h_post_g2.grad.float().norm().item())
        out["aux_to_ce_grad_ratio"] = out["aux_grad_h_post_norm"] / max(out["ce_grad_h_post_norm"], 1e-12)
        # Also align-only gradient norm
        m.zero_grad(set_to_none=True)
        h = m.tok(inp) + m.pos(pos)
        for blk in m.blocks:
            h = blk(h)
        h_post_g3 = m.ln_f(h)
        h_post_g3.retain_grad()
        g = torch.Generator(device=device).manual_seed(0)
        hc, ht = sample_future_pairs(
            inp, h_post_g3, horizon=int(args.get("dj_horizon", 8)),
            n_per_seq=int(args.get("dj_per_seq", 16)), generator=g,
        )
        l_align, _, _ = dyn.losses(hc, ht)
        (float(args.get("lam", 1.0)) * l_align).backward()
        out["align_grad_h_post_norm"] = float(h_post_g3.grad.float().norm().item())
        out["align_to_ce_grad_ratio"] = out["align_grad_h_post_norm"] / max(out["ce_grad_h_post_norm"], 1e-12)

    return out


def summarize_existing():
    ed = json.loads((OUT_DIR / "existing_diag.json").read_text())
    print("\n=== EXISTING_DIAG: CE DECOMP (3-seed means) ===")
    groups = {
        "e0": ["e0_s0", "e0_s1", "e0_s2"],
        "e0paired": ["e0paired_s0", "e0paired_s1", "e0paired_s2"],
        "llmjepa_l1": ["llmjepa_l1_s0", "llmjepa_l1_s1", "llmjepa_l1_s2"],
        "llmjepa_sg": ["llmjepa_sg_l1_s0", "llmjepa_sg_l1_s1", "llmjepa_sg_l1_s2"],
        "vol_w0.01": ["vol_w0.01_s0_full", "vol_w0.01_s1_full", "vol_w0.01_s2_full"],
        "vol_tc0.01": ["vol_tc0.01_s0_full", "vol_tc0.01_s1_full", "vol_tc0.01_s2_full"],
        "vol_var0.01_s0": ["vol_var0.01_s0_full"],
    }
    for gname, keys in groups.items():
        p_all = [ed["ce_decomp"][k]["packed_val_unseen"]["all_ce"] for k in keys]
        p_sto = [ed["ce_decomp"][k]["packed_val_unseen"]["story_ce"] for k in keys]
        p_eot = [ed["ce_decomp"][k]["packed_val_unseen"]["eot_ce"] for k in keys]
        u_sto = [ed["ce_decomp"][k]["unpacked_2k_val_unseen"]["story_ce"] for k in keys]
        print(f"  {gname:16s} packed(all={np.mean(p_all):.4f} story={np.mean(p_sto):.4f} eot={np.mean(p_eot):.3f}) unpacked_story={np.mean(u_sto):.4f} vals={[round(v,4) for v in u_sto]}")

    print("\n=== EXISTING_DIAG: BEHAVIOR (all keys) ===")
    for k, bd in ed["behavior"].items():
        print(f"  {k:22s} agr={bd['agr_conflict']['acc']:.3f} (margin={bd['agr_conflict']['margin']:+.2f}) loc={bd['loc_all']['acc']:.3f} (margin={bd['loc_all']['margin']:+.2f})")

    print("\n=== EXISTING_DIAG: PROBES_LNF (L4/L5/L6_pre/L6_post) ===")
    pr = ed["probes_lnf"]
    pos_r2 = pr["to_end_position_only"]["r2"]
    print(f"  position-only to_end r2 = {pos_r2:.4f}")
    pmodels = pr["models"]
    for k, pd in pmodels.items():
        row = []
        for lyr in ["L4", "L5", "L6_pre_lnf", "L6_post_lnf"]:
            d = pd[lyr]
            f1 = d["fut_1"]["gain"]
            f8 = d["fut_8"]["gain"]
            te = d["to_end"]["r2"] - pos_r2
            fs = d["to_end_fewshot_r2"]["100"] - pos_r2
            row.append(f"{lyr}(f1={f1:.3f},f8={f8:.3f},te={te:.3f},fs100={fs:.3f})")
        print(f"  {k:20s} " + " | ".join(row))
    print("\n=== EXISTING_DIAG: PROBES_LNF 3-SEED MEANS ===")
    pgroups = {
        "e0": ["e0_s0", "e0_s1", "e0_s2"],
        "nextlat": ["nextlat_l0.1_s0", "nextlat_l0.1_s1", "nextlat_l0.1_s2"],
        "mtp": ["mtp_k2_l0.1_s0", "mtp_k2_l0.1_s1", "mtp_k2_l0.1_s2"],
    }
    for gname, keys in pgroups.items():
        for lyr in ["L4", "L6_pre_lnf", "L6_post_lnf"]:
            f1 = [pmodels[k][lyr]["fut_1"]["gain"] for k in keys]
            f4 = [pmodels[k][lyr]["fut_4"]["gain"] for k in keys]
            f8 = [pmodels[k][lyr]["fut_8"]["gain"] for k in keys]
            f16 = [pmodels[k][lyr]["fut_16"]["gain"] for k in keys]
            te = [pmodels[k][lyr]["to_end"]["r2"] - pos_r2 for k in keys]
            fs100 = [pmodels[k][lyr]["to_end_fewshot_r2"]["100"] - pos_r2 for k in keys]
            fs500 = [pmodels[k][lyr]["to_end_fewshot_r2"]["500"] - pos_r2 for k in keys]
            print(
                f"  {gname:8s} {lyr:11s} f1={np.mean(f1):.3f} f4={np.mean(f4):.3f} "
                f"f8={np.mean(f8):.3f} f16={np.mean(f16):.3f} te={np.mean(te):.3f} "
                f"fs100={np.mean(fs100):.3f} fs500={np.mean(fs500):.3f}"
            )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "007:d384_l6", "e0plus_s0", "010:nextlat_l0.1_s0", "010:mtp_k2_l0.1_s0",
        "dj_bern_s0", "dj_cos_s0", "dj_cat_s0",
    ])
    ap.add_argument("--out-dir", default="012")
    ap.add_argument("--out", default="scale_diag_012")
    ap.add_argument("--no-existing", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vu, _ = data.load_unseen("val", V)
    seqs = [vu[i * 512:(i + 1) * 512].astype(np.int64) for i in range(64)]
    x_val = torch.tensor(np.stack(seqs), dtype=torch.long, device=device)

    res = {}
    for sp in args.models:
        name = sp.split(":")[-1]
        r = measure_model_scales(sp, device, x_val)
        res[name] = r
        extra = ""
        if "aux_to_ce_grad_ratio" in r:
            extra = f" aux/ce={r['aux_to_ce_grad_ratio']:.3f} (align/ce={r['align_to_ce_grad_ratio']:.3f})"
        if "head_scale" in r and "mu_norm_mean" in r["head_scale"]:
            hs = r["head_scale"]
            extra += f" mu={hs['mu_norm_mean']:.1f} d_min={hs['dist_tgt_min_per_sample_mean']:.2f} u_std={hs['head_logit_std_tgt']:.1f}"
            if "tgt_ent_mean" in hs:
                extra += f" H(q)={hs['tgt_ent_mean']:.2f} max_q={hs['tgt_max_prob_mean']:.3f}"
        print(
            f"{name:22s} lnf_rms={r['lnf_weight_rms']:.3f} h_pre={r['h_pre_norm_mean']:.1f} "
            f"h_post={r['h_post_norm_mean']:.2f} logit_std={r['logit_std']:.2f} "
            f"ce_g={r['ce_grad_h_post_norm']:.4f}{extra}"
        )

    out_dir = ROOT / "runs" / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.out}.json"
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}")
    if not args.no_existing:
        summarize_existing()


if __name__ == "__main__":
    main()
