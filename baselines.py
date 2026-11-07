"""Baseline set B (report 004). One stage per process so peak RSS is per stage.

  python baselines.py --stage ngram      # B1: add-k and interpolated Kneser-Ney
  python baselines.py --stage spectral   # B2a: spectral E(current token) -> softmax
  python baselines.py --stage window     # B2b: [E(s_t-1..t-c)] -> softmax
  python baselines.py --stage mixture    # B3: one diag-GMM block on x_t, [x_t, r(x_t)] -> softmax

All selection is on `tune`; `val` (official validation) is scored once per
selected configuration. Results: runs/<run-dir>/<stage>[_tag].json (default run-dir 004).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import psutil
import torch

import data
from model import DiagGaussianMixture, em_pass, kmeans_pp, m_step, reference_responsibilities
from ngram import NGram
from readout import (AdditiveHead, SlotIds, WindowFeatures, bigram_counts, ce_bigram, ce_window,
                     context_ids, fit_bigram_softmax, fit_window_readout, pad_stream)
from spectral import spectral_embedding, window_cooccurrence

RUN_DIR = Path(__file__).resolve().parent / "runs" / "004"
V = 4096


def env_info(device):
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=Path(__file__).parent).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                           cwd=Path(__file__).parent).stdout.strip() != ""
    return {"commit": commit, "dirty": dirty, "argv": sys.argv, "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32}


class Stage:
    """Wall time and peak memory for a named sub-stage."""

    def __init__(self, out, name, device):
        self.out, self.name, self.device = out, name, device

    def __enter__(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.device == "cuda":
            torch.cuda.synchronize()
        rec = {"s": round(time.perf_counter() - self.t0, 2),
               "proc_peak_rss_gb_so_far": round(psutil.Process().memory_info().peak_wset / 2**30, 2)}
        if self.device == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        self.out.setdefault("timing", {})[self.name] = rec
        print(f"[{self.name}] {rec}", flush=True)


def per_byte(ce, split, meta):
    s = meta["splits"][split]
    return ce * s["targets"] / s["text_bytes"]


def score(ce_tune, ce_val, meta):
    return {"tune_nats_tok": ce_tune, "val_nats_tok": ce_val,
            "val_nats_byte": per_byte(ce_val, "val", meta)}


# ------------------------------------------------------------------- B1

def stage_ngram(args, out, meta, streams):
    fit, tune, val = streams["fit"], streams["tune"], streams["val"]
    with Stage(out, "count", "cpu"):
        lm = NGram(fit, V, args.max_order)
    out["kn_discounts"] = {"raw": lm.D_raw, "cont": lm.D_cont}
    res = {}
    with Stage(out, "score", "cpu"):
        for n in range(1, args.max_order + 1):
            grid = {k: -lm.logprob_addk(tune, n, k).mean() for k in args.addk_grid}
            k = min(grid, key=grid.get)
            res[f"addk_{n}"] = {"k": k, "tune_grid": grid,
                                **score(grid[k], -lm.logprob_addk(val, n, k).mean(), meta)}
            print(f"addk n={n}", res[f"addk_{n}"], flush=True)
        for n in range(2, args.max_order + 1):
            res[f"kn_{n}"] = score(-lm.logprob_kn(tune, n).mean(), -lm.logprob_kn(val, n).mean(), meta)
            print(f"kn n={n}", res[f"kn_{n}"], flush=True)
    out["results"] = res


# ------------------------------------------------------------------- B2a

def family(w, reg):
    return f"spectral_w{w}" + (f"_r{reg:g}" if reg else "")


def embedding_path(fam, k):
    return RUN_DIR / f"E_{fam[len('spectral_'):]}_k{k}.npy"


def stage_spectral(args, out, meta, streams, device):
    fit, tune, val = streams["fit"], streams["tune"], streams["val"]
    C = {s: bigram_counts(streams[s], V) for s in ["fit", "tune", "val"]}
    res, infos, fitted = {}, {}, {}  # fitted: candidate -> (E, W, b), kept out of the results

    def readouts(tag, E):
        for wd in args.wd_grid:
            W, b, fi = fit_bigram_softmax(E, C["fit"], wd=wd, device=device)
            r = {"wd": wd, **fi, "tune_nats_tok": ce_bigram(E, W, b, C["tune"], device)}
            res[f"{tag}_wd{wd}"] = r
            fitted[f"{tag}_wd{wd}"] = (E, W, b)
            print(tag, r, flush=True)

    fams = []
    for w in args.windows:
        with Stage(out, f"kernel_w{w}", "cpu"):
            A = window_cooccurrence(fit, V, w)
        for reg in args.reg_grid:
            fam = family(w, reg)
            fams.append(fam)
            with Stage(out, f"eigh_{fam}", "cpu"):
                E, p, idx, info = spectral_embedding(A, args.k, reg)
            info["row_norm_max"] = float(np.linalg.norm(E, axis=1).max())
            infos[fam] = info
            print(fam, info, flush=True)
            np.save(embedding_path(fam, args.k), E)
            with Stage(out, f"readout_{fam}", device):
                readouts(fam, E)
    if not args.skip_random:
        # control: iid Gaussian token features of the same width (no statistics at all)
        g = np.random.default_rng(args.seed)
        readouts("random", g.standard_normal((V, args.k)))
        fams.append("random")
    # select on tune within each family, then score val once, for the selected candidate only
    # (runs/004 spectral*.json predate this and hold a val score for every candidate)
    for fam in fams:
        cand = {k: v for k, v in res.items() if k.startswith(fam + "_wd")}
        best = min(cand, key=lambda k: cand[k]["tune_nats_tok"])
        res[fam] = {"selected": best, **score(cand[best]["tune_nats_tok"], ce_bigram(*fitted[best], C["val"], device), meta)}
    out["results"] = res
    out["spectral_info"] = infos


# ------------------------------------------------------------------- B2b / B3

def load_best_E(args):
    """The spectral family with the best B2a tune CE across all spectral*.json runs."""
    if args.spectral_family == "random":
        # same draw as the B2a random control
        return np.random.default_rng(args.seed).standard_normal((V, args.k)), "random"
    if args.spectral_family:
        fam = args.spectral_family
    else:
        fams = {}
        for f in sorted(RUN_DIR.glob("spectral*.json")):
            for k, v in json.loads(f.read_text())["results"].items():
                if k.startswith("spectral_w") and "_wd" not in k:
                    fams[k] = v["tune_nats_tok"]
        fam = min(fams, key=fams.get)
    return np.load(embedding_path(fam, args.k)), fam


def tune_eval_fn(feats, tune, n_tokens, device):
    sub = tune[: n_tokens + 1]
    return lambda head: ce_window(feats, head, sub, device=device)


def train_and_score(args, out, meta, streams, feats, tag, device, head=None):
    with Stage(out, f"readout_{tag}", device):
        head, info = fit_window_readout(
            feats, streams["fit"], V, args.steps, args.batch, args.lr, args.wd, args.seed, device,
            eval_fn=tune_eval_fn(feats, streams["tune"], 500_000, device), eval_every=args.eval_every,
            head=head)
    with Stage(out, f"score_{tag}", device):
        r = {**info, **score(ce_window(feats, head, streams["tune"], device=device),
                             ce_window(feats, head, streams["val"], device=device), meta)}
    print(tag, {k: v for k, v in r.items() if k != "log"}, flush=True)
    return r


def stage_window(args, out, meta, streams, device):
    if args.spectral_family == "onehot":
        # k = V: the actual ceiling of a linear head on the c-token window (report 005)
        out["spectral_family"] = "onehot"
        out["results"] = {f"window_c{args.context}": train_and_score(
            args, out, meta, streams, SlotIds(args.context), f"c{args.context}", device,
            head=AdditiveHead(args.context, V).to(device))}
        return
    E, fam = load_best_E(args)
    out["spectral_family"] = fam
    feats = WindowFeatures(E, args.context).to(device)
    out["results"] = {f"window_c{args.context}": train_and_score(
        args, out, meta, streams, feats, f"c{args.context}", device)}


@torch.no_grad()
def slot_purity(args, gmm, ids, x_of, k):
    """Report 005: are floored variances the slots where a cluster's points all share one token?

    Hard-assigns the EM points, and for each (cluster, slot) takes the share of the most
    common token. A slot is 'pure' at share >= 0.99. Compares the fraction of floored
    coordinates in pure vs. impure slots of live clusters.
    """
    c = args.context
    assign = torch.cat([gmm(x_of(b)).argmax(1) for b in ids.split(args.em_batch)]).cpu().numpy()
    ids_np = ids.cpu().numpy()
    Nk = np.bincount(assign, minlength=args.K)
    purity = np.zeros((args.K, c))
    for j in range(c):
        cnt = np.bincount(assign * V + ids_np[:, j], minlength=args.K * V).reshape(args.K, V)
        purity[:, j] = cnt.max(1) / np.maximum(Nk, 1)
    floored = (gmm.var <= args.var_floor * (1 + 1e-9)).reshape(args.K, c, k).cpu().numpy()
    live = np.repeat((Nk > 0)[:, None], c, axis=1)
    pure = (purity >= 0.99) & live
    impure = ~pure & live
    slot_floor = floored.mean(2)
    return {"pure_threshold": 0.99, "live_clusters": int((Nk > 0).sum()),
            "frac_live_slots_pure": float(pure.sum() / live.sum()),
            "frac_live_slots_pure_by_slot": (pure.sum(0) / live.sum(0)).tolist(),
            "floored_frac_in_pure_slots": float(slot_floor[pure].mean()) if pure.any() else None,
            "floored_frac_in_impure_slots": float(slot_floor[impure].mean()) if impure.any() else None,
            "share_of_floored_coords_in_pure_slots":
                float(floored[pure].sum() / max(floored[live].sum(), 1))}


def fit_mixture(args, out, E, streams, device, em_iters):
    c = args.context
    fit = streams["fit"]
    g = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    padded = pad_stream(fit, c)
    pos = rng.integers(0, len(fit) - 1, size=args.em_points) + 1 + c
    ids = torch.from_numpy(context_ids(padded, pos, c)).to(device)
    Et = torch.as_tensor(E, dtype=torch.float32, device=device)
    x_of = lambda i: Et[i].flatten(1)
    batches = lambda: (x_of(b) for b in ids.split(args.em_batch))
    tpad = pad_stream(streams["tune"], c)
    tpos = np.arange(min(200_000, len(streams["tune"]) - 1)) + 1 + c
    tids = torch.from_numpy(context_ids(tpad, tpos, c)).to(device)
    tune_batches = lambda: (x_of(b) for b in tids.split(args.em_batch))

    D = c * E.shape[1]
    gmm = DiagGaussianMixture(args.K, D).to(device)
    gmm.lin.float()
    seed_pts = x_of(ids[: args.kmeans_points])
    with Stage(out, f"kmeans_pp_it{em_iters}", device):
        gmm.mu.copy_(kmeans_pp(seed_pts, args.K, g).double())
        gmm.var.fill_(1.0)
        gmm.sync()
    hist = []
    with Stage(out, f"em_it{em_iters}", device):
        for it in range(em_iters):
            Nk, Sz, Szz, ll, n = em_pass(gmm, batches)
            min_count = args.min_count if it < em_iters - 3 else 0.0
            reseeded = m_step(gmm, Nk, Sz, Szz, n, args.var_floor, min_count, seed_pts, g)
            floored = float((gmm.var <= args.var_floor * (1 + 1e-9)).double().mean())
            hist.append({"iter": it, "fit_ll_before_mstep": ll, "reseeded": reseeded,
                         "frac_var_at_floor": floored})
            print(hist[-1], flush=True)
    # diagnostics on held-out tune positions
    Nk, _, _, tune_ll, _ = em_pass(gmm, tune_batches)
    rmax = torch.cat([gmm(z).max(1).values for z in tune_batches()])
    pi = gmm.log_pi.exp()
    mu = gmm.mu.float()
    d2 = torch.cdist(mu, mu).pow(2) / D
    d2.fill_diagonal_(float("inf"))
    z = x_of(tids[:200])  # oracle materializes (n, K, D) in float64: keep n small
    gate = (gmm(z).double() - reference_responsibilities(z, gmm.mu, gmm.var, gmm.log_pi)).abs().max()
    diag = {"em_iters": em_iters, "history": hist, "tune_ll_per_point": tune_ll,
            "tune_dead_Nk_lt_1": int((Nk < 1).sum()),
            "pi_effective_K": float(torch.exp(-torch.special.xlogy(pi, pi).sum())),
            "slot_purity": slot_purity(args, gmm, ids, x_of, E.shape[1]),
            "tune_mean_max_resp": float(rmax.mean()),
            "near_duplicate_centers": int((d2.min(1).values < 1e-3).sum()),
            "gate_fp32_vs_fp64_max_abs_dr": float(gate),
            "frac_var_at_floor": hist[-1]["frac_var_at_floor"] if hist else None}
    print(diag | {"history": "..."}, flush=True)
    return gmm, diag


def stage_mixture(args, out, meta, streams, device):
    E, fam = load_best_E(args)
    out["spectral_family"] = fam
    out["results"], out["mixture"] = {}, {}
    for tag, iters in [("em", args.em_iters), ("kmeanspp_only", 0)]:
        gmm, diag = fit_mixture(args, out, E, streams, device, iters)
        out["mixture"][tag] = diag
        if args.skip_readout:
            continue
        feats = WindowFeatures(E, args.context, gmm).to(device)
        out["results"][f"mixture_{tag}"] = train_and_score(args, out, meta, streams, feats, tag, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["ngram", "spectral", "window", "mixture"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--run-dir", default="004", help="results go to runs/<run-dir>/")
    ap.add_argument("--fit-tokens", type=int, default=0, help="truncate fit stream (0 = all)")
    # B1
    ap.add_argument("--max-order", type=int, default=5)
    ap.add_argument("--addk-grid", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0])
    # B2a
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--windows", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--wd-grid", type=float, nargs="+", default=[0.0, 1e-6, 1e-5, 1e-4])
    ap.add_argument("--reg-grid", type=float, nargs="+", default=[0.0])
    ap.add_argument("--skip-random", action="store_true")
    # B2b / B3
    ap.add_argument("--spectral-family", default="")
    ap.add_argument("--context", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--em-points", type=int, default=2_000_000)
    ap.add_argument("--em-batch", type=int, default=32768)
    ap.add_argument("--em-iters", type=int, default=20)
    ap.add_argument("--kmeans-points", type=int, default=50_000)
    ap.add_argument("--var-floor", type=float, default=0.1)
    ap.add_argument("--min-count", type=float, default=10.0)
    ap.add_argument("--skip-readout", action="store_true", help="mixture: diagnostics only")
    args = ap.parse_args()

    global RUN_DIR
    RUN_DIR = RUN_DIR.parent / args.run_dir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta = data.load_meta(V)
    streams = {s: data.load_tokens(s, V) for s in ["fit", "tune", "val"]}
    if args.fit_tokens:
        streams["fit"] = streams["fit"][: args.fit_tokens]
    out = {"env": env_info(args.device), "args": vars(args), "data": meta,
           "fit_tokens_used": int(len(streams["fit"]))}
    t0 = time.perf_counter()
    if args.stage == "ngram":
        stage_ngram(args, out, meta, streams)
    elif args.stage == "spectral":
        stage_spectral(args, out, meta, streams, args.device)
    elif args.stage == "window":
        stage_window(args, out, meta, streams, args.device)
    else:
        stage_mixture(args, out, meta, streams, args.device)
    out["total_s"] = round(time.perf_counter() - t0, 1)
    out["proc_peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2**30, 2)
    name = args.stage + (f"_{args.tag}" if args.tag else "")
    (RUN_DIR / f"{name}.json").write_text(json.dumps(out, indent=2, default=float))
    print("wrote", RUN_DIR / f"{name}.json", "total_s", out["total_s"])


if __name__ == "__main__":
    main()
