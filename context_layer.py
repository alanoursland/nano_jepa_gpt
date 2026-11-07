"""Report 005 Part B: pairwise token features -> CCA first layer -> supervised or JEPA-ridge head.

  python context_layer.py --k-e 16                     # B-full, B-cca, B-rand, B-jepa
  python context_layer.py --k-e 16 --embed random --d-grid 128 --skip-full --skip-rand --skip-jepa

One process per token code (statistics are computed once and shared by every head).
Selection is on `tune`; `val` is scored once per selected configuration.
Results: runs/005/layer_<embed>_k<k_e>[_tag].json.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import psutil
import torch

import data
from baselines import Stage, env_info, score, tune_eval_fn
from context_spectral import (PairFeatures, RatioDecoder, ScaledDecoder, accumulate_stats,
                              cca_basis, cca_target, random_basis, ridge_from_stats, whiten_target)
from readout import ce_window, context_ids, fit_window_readout, pad_stream

RUN_DIR = Path(__file__).resolve().parent / "runs" / "005"
V = 4096


def token_code(args):
    if args.embed == "random":
        # same draw as the Part A random control at this width
        return np.random.default_rng(args.seed).standard_normal((V, args.k_e))
    return np.load(RUN_DIR / f"E_w1_r10_k{args.k_e}.npy")


def supervised(args, out, meta, streams, feats, tag, device):
    with Stage(out, f"readout_{tag}", device):
        head, info = fit_window_readout(
            feats, streams["fit"], V, args.steps, args.batch, args.lr, 0.0, args.seed, device,
            eval_fn=tune_eval_fn(feats, streams["tune"], 500_000, device), eval_every=args.eval_every)
    with Stage(out, f"score_{tag}", device):
        r = {**info, **score(ce_window(feats, head, streams["tune"], device=device),
                             ce_window(feats, head, streams["val"], device=device), meta)}
    print(tag, {k: v for k, v in r.items() if k != "log"}, flush=True)
    return r


@torch.no_grad()
def target_mse(feats, Bs, u, stream, device, batch=32768):
    """Mean ||u_hat - u(s_t)||^2 over every target of the stream, for each (B, c0) in Bs."""
    c = feats.c
    padded = pad_stream(stream, c)
    ut = torch.as_tensor(u, dtype=torch.float32, device=device)
    Bt = [(torch.as_tensor(B, dtype=torch.float32, device=device),
           torch.as_tensor(c0, dtype=torch.float32, device=device)) for B, c0 in Bs]
    tot, n = np.zeros(len(Bs)), len(stream) - 1
    for a in range(0, n, batch):
        pos = np.arange(a, min(a + batch, n)) + 1 + c
        h = feats(torch.from_numpy(context_ids(padded, pos, c)).to(device))
        y = ut[torch.from_numpy(padded[pos].astype(np.int64)).to(device)]
        for i, (B, c0) in enumerate(Bt):
            tot[i] += ((h @ B + c0 - y) ** 2).sum().double().item()
    return tot / n


@torch.no_grad()
def clipped_mass(feats, dec, stream, device, n_tokens=200_000, batch=32768):
    """Mean over positions of sum_v p_v [1 + u_hat . u(v) < delta]."""
    c = feats.c
    padded = pad_stream(stream, c)
    p = dec.logp.exp()
    tot, n = 0.0, min(n_tokens, len(stream) - 1)
    for a in range(0, n, batch):
        pos = np.arange(a, min(a + batch, n)) + 1 + c
        s = dec.scores(feats(torch.from_numpy(context_ids(padded, pos, c)).to(device)))
        tot += ((1.0 + s < dec.delta).float() @ p).double().sum().item()
    return tot / n


def jepa(args, out, meta, streams, feats, W, stats, u, logp, tag, device):
    m, C, Cy, py = stats
    res = {}
    with Stage(out, f"ridge_{tag}", device):
        Bs = [ridge_from_stats(W, C, Cy, py, u, lam) for lam in args.lambda_grid]
        mse = target_mse(feats, Bs, u, streams["tune"], device)
    i = int(np.argmin(mse))
    res["ridge"] = {"lambda": args.lambda_grid[i], "tune_mse_grid": dict(zip(map(str, args.lambda_grid), mse)),
                    "val_mse": float(target_mse(feats, [Bs[i]], u, streams["val"], device)[0]),
                    "target_var": float(u.shape[1])}  # E||u||^2 = k_t under the whitening measure
    B, c0 = Bs[i]
    sub = streams["tune"][:500_001]
    with Stage(out, f"decoders_{tag}", device):
        for name, cls, grid in [("ratio", RatioDecoder, args.delta_grid),
                                ("scaled", ScaledDecoder, args.beta_grid)]:
            g = {x: ce_window(feats, cls(B, c0, u, logp, x).to(device), sub, device=device) for x in grid}
            x = min(g, key=g.get)
            dec = cls(B, c0, u, logp, x).to(device)
            r = {"param": x, "tune_sub_grid": {str(k): v for k, v in g.items()},
                 **score(ce_window(feats, dec, streams["tune"], device=device),
                         ce_window(feats, dec, streams["val"], device=device), meta)}
            if name == "ratio":
                r["val_clipped_unigram_mass"] = clipped_mass(feats, dec, streams["val"], device)
            res[name] = r
            print(tag, name, r, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fit-tokens", type=int, default=0, help="truncate fit stream (0 = all)")
    ap.add_argument("--k-e", type=int, default=16)
    ap.add_argument("--embed", default="spectral", choices=["spectral", "random"])
    ap.add_argument("--context", type=int, default=3)
    ap.add_argument("--d-grid", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--eps-check", type=float, default=1e-2, help="extra eps, B-cca at d=128 only (0 = skip)")
    ap.add_argument("--stat-points", type=int, default=50_000_000)
    ap.add_argument("--stat-batch", type=int, default=32768)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--skip-rand", action="store_true")
    ap.add_argument("--skip-jepa", action="store_true")
    ap.add_argument("--k-t", type=int, default=256, help="width of the JEPA target embedding")
    ap.add_argument("--lambda-grid", type=float, nargs="+", default=[0.0, 1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--delta-grid", type=float, nargs="+", default=[1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--beta-grid", type=float, nargs="+",
                    default=[0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    dev = args.device
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta = data.load_meta(V)
    streams = {s: data.load_tokens(s, V) for s in ["fit", "tune", "val"]}
    if args.fit_tokens:
        streams["fit"] = streams["fit"][: args.fit_tokens]
    out = {"env": env_info(dev), "args": vars(args), "data": meta,
           "fit_tokens_used": int(len(streams["fit"])), "results": {}}
    t0 = time.perf_counter()
    path = RUN_DIR / (f"layer_{args.embed}_k{args.k_e}" + (f"_{args.tag}" if args.tag else "") + ".json")

    def save(final=False):
        # rewritten after every head, so an interrupted run keeps what it finished
        out["complete"] = final
        out["total_s"] = round(time.perf_counter() - t0, 1)
        out["proc_peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2**30, 2)
        path.write_text(json.dumps(out, indent=2, default=float))

    e = token_code(args)
    raw = PairFeatures(e, args.context).to(dev)
    P = raw.raw_dim
    out["phi_dim"] = P
    with Stage(out, "stats", dev):
        stats = accumulate_stats(raw, streams["fit"], V, min(args.stat_points, len(streams["fit"]) - 1),
                                 args.stat_batch, args.seed, dev)
    m, C, Cy, py = stats
    with Stage(out, "cca_solve", "cpu"):
        R, U, S, Vt, info = cca_basis(C, Cy, py, args.eps)
    out["cca"] = {**info, "canonical_corr_top": S[:300].round(5).tolist()}
    print("cca", info, "S[:8]", S[:8].round(4), flush=True)
    res = out["results"]

    if not args.skip_full:
        sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
        res["full"] = supervised(args, out, meta, streams, PairFeatures(e, args.context, m, 1.0 / sd).to(dev),
                                 "full", dev)
        save()
    if not args.skip_jepa:
        Et = np.load(RUN_DIR / f"E_w1_r10_k{args.k_t}.npy")
        uni = np.bincount(streams["fit"][1:].astype(np.int64), minlength=V) + 1.0
        uni /= uni.sum()
        u = whiten_target(Et, uni)
        logp = np.log(uni)
    for d in args.d_grid:
        W = R @ U[:, :d]
        feats = PairFeatures(e, args.context, m, W=W).to(dev)
        hh = W.T @ C @ W
        out.setdefault("layer", {})[f"cca_d{d}"] = {"whiten_err_max": float(np.abs(hh - np.eye(d)).max())}
        res[f"cca_d{d}"] = supervised(args, out, meta, streams, feats, f"cca_d{d}", dev)
        save()
        if not args.skip_jepa:
            # two fixed targets: the symmetric window embedding, and the token side of this CCA
            res[f"jepa_d{d}"] = jepa(args, out, meta, streams, feats, W, stats, u, logp, f"jepa_d{d}", dev)
            save()
            res[f"jepa_cca_d{d}"] = jepa(args, out, meta, streams, feats, W, stats, cca_target(Vt, py, d), logp,
                                         f"jepa_cca_d{d}", dev)
            res[f"jepa_cca_d{d}"]["ridge"]["B_minus_diagS_max_lam0"] = float(
                np.abs(ridge_from_stats(W, C, Cy, py, cca_target(Vt, py, d), 0.0)[0] - np.diag(S[:d])).max())
            save()
        if not args.skip_rand:
            Wr = R @ random_basis(P, d, args.seed)
            res[f"rand_d{d}"] = supervised(args, out, meta, streams, PairFeatures(e, args.context, m, W=Wr).to(dev),
                                           f"rand_d{d}", dev)
            save()
    if args.eps_check and 128 in args.d_grid:
        R2, U2, S2, _, info2 = cca_basis(C, Cy, py, args.eps_check)
        out["cca_eps_check"] = {**info2, "canonical_corr_top": S2[:300].round(5).tolist()}
        feats = PairFeatures(e, args.context, m, W=R2 @ U2[:, :128]).to(dev)
        res["cca_d128_eps_check"] = supervised(args, out, meta, streams, feats, "cca_d128_eps_check", dev)

    save(final=True)
    print("wrote", path, "total_s", out["total_s"])


if __name__ == "__main__":
    main()
