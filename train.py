"""Train the small GPT (report 007, E0). Resumable: checkpoints by wall time, `--resume` continues.

  python train.py --name s384x6                         # one epoch of fit at the defaults
  python train.py --name pilot --max-steps 300 --no-final-eval   # throughput pilot

Batches are random (block_size + 1)-token windows of the fit stream (they may span story
boundaries; EOT separates stories). `tune` is used for monitoring and selection. `val` is
scored once, at the end, with `gpt.stream_ce`. Results: runs/<run-dir>/<name>.json (default 007).

E1 (report 008): `--aux nextlat` adds the NextLat latent-prediction loss (`nextlat.py`):

  python train.py --name nextlat_l1_s0 --aux nextlat --lam 1 --run-dir 010

The latent dynamics model is created after the GPT and draws no batches, so an E1 run with seed k
has the same initial weights and the same batches as E0 seed k. `--aux mtp` is the
multi-token-prediction control: the same MLP predicts token t + k (`--mtp-k`, default 2) from h_t.

Report 010: `--data paired` trains on the paired fit stream (each story followed by
"
Summary: <summary>", `instruct.py --prepare`), one epoch of it; `--aux llmjepa` adds the
LLM-JEPA term (`llmjepa.py`) on story -> summary pairs, drawn by a separate RNG so the CE batches
are the same as the `--data paired` CE-only run with the same seed. Its weights are saved under "aux"
in the checkpoint; "model" holds a plain GPT that loads like any E0 checkpoint.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import psutil
import torch
import torch.nn.functional as F

import data
from baselines import env_info, per_byte
from distjepa import FutureJEPA, sample_future_pairs
from gpt import GPT, GPTConfig, stream_ce
from llmjepa import PredTokens, batch_views, eligible_pairs, llmjepa_loss, volume_terms
from nextlat import LatentDynamics, mtp_loss, nextlat_losses

V = 4096
AUX_TERMS = {"nextlat": ("next_h", "kl"), "mtp": ("mtp_ce",), "llmjepa": ("jepa",), "distjepa": ("dj_align", "dj_var", "dj_tc")}


def lr_at(step, args, total):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    frac = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))


def make_optimizer(model, args, dyn=None):
    named = list(model.named_parameters()) + (list(dyn.named_parameters(prefix="dyn")) if dyn is not None else [])
    decay = [p for n, p in named if p.dim() >= 2 and not n.startswith("pos")]
    rest = [p for n, p in named if p.dim() < 2 or n.startswith("pos")]
    return torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                              {"params": rest, "weight_decay": 0.0}],
                             lr=args.lr, betas=(0.9, 0.95), fused=args.device == "cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=1.0, help="tokens seen / fit tokens (sets total steps)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (pilot); the schedule still uses total steps")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-tokens", type=int, default=1_000_000, help="tune prefix for monitoring")
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--save-at", type=int, nargs="*", default=[],
                    help="also keep model snapshots <name>@<step>.pt at these steps, with a tune-prefix eval")
    ap.add_argument("--fit-tokens", type=int, default=0, help="truncate fit stream (0 = all)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--run-dir", default="007", help="output folder under runs/")
    ap.add_argument("--aux", choices=["none", "nextlat", "mtp", "llmjepa", "distjepa"], default="none")
    ap.add_argument("--data", choices=["stories", "paired"], default="stories", help="fit stream (paired: report 010)")
    ap.add_argument("--jepa-k", type=int, default=2, help="llmjepa: number of [PRED] tokens")
    ap.add_argument("--jepa-batch", type=int, default=64, help="llmjepa: story-summary pairs per step")
    ap.add_argument("--jepa-sg", action="store_true", help="llmjepa: stop-gradient on the summary embedding")
    ap.add_argument("--jepa-read", choices=["end", "last"], default="end",
                    help="llmjepa: read at a closing EOT after each view (authors' code) or at the last [PRED] / summary token")
    ap.add_argument("--vol-var", type=float, default=0.0, help="volume control: weight of variance / marginal-entropy term")
    ap.add_argument("--vol-tc", type=float, default=0.0, help="volume control: weight of decorrelation / sharpness term")
    ap.add_argument("--dj-head", choices=["dist_bern", "dist_cat", "cosine"], default="dist_bern", help="distjepa: head type")
    ap.add_argument("--dj-proto", type=int, default=128, help="distjepa: number of prototypes / projection dims")
    ap.add_argument("--dj-horizon", type=int, default=8, help="distjepa: future token offset W")
    ap.add_argument("--dj-per-seq", type=int, default=16, help="distjepa: sampled same-story pairs per sequence")
    ap.add_argument("--dj-tau", type=float, default=0.05, help="distjepa: distance temperature")
    ap.add_argument("--dj-beta", type=float, default=1.9, help="distjepa: initial squared-distance radius (dist_bern)")
    ap.add_argument("--dj-norm", choices=["none", "rms_z", "rms"], default="none",
                    help="distjepa: RMS normalization inside DistHead (report 013)")
    ap.add_argument("--mtp-k", type=int, default=2, help="mtp control: predict token t + k from h_t")
    ap.add_argument("--lam", type=float, default=1.0, help="NextLat: weight of both aux terms (paper: 1 and 1); mtp: weight of its CE")
    ap.add_argument("--lam-kl", type=float, default=None, help="NextLat: KL weight, if different from --lam")
    ap.add_argument("--horizon", type=int, default=1, help="NextLat: rollout steps d")
    ap.add_argument("--dyn-hidden", type=int, default=0, help="NextLat: MLP width (0 = 8/3 d_model, the paper's 2048/768)")
    args = ap.parse_args()
    lam_kl = args.lam if args.lam_kl is None else args.lam_kl
    use_vol = bool(args.vol_var or args.vol_tc)
    assert args.aux in ("llmjepa", "distjepa") or not use_vol, "volume control applies to llmjepa or distjepa"
    aux_terms = AUX_TERMS.get(args.aux, ()) + (("vol_var", "vol_tc") if (args.aux == "llmjepa" and use_vol) else ())

    dev = args.device
    run_dir = Path(__file__).resolve().parent / "runs" / args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, out_path = run_dir / f"{args.name}.pt", run_dir / f"{args.name}.json"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    meta = data.load_meta(V)
    fit = data.load_tokens("fit", V) if args.data == "stories" else np.load(data.tok_dir(V) / "fit_paired.npy")
    if args.aux == "llmjepa":
        assert args.data == "paired", "llmjepa trains on the paired stream"
        pairs = dict(np.load(data.tok_dir(V) / "fit_pairs.npz"))
    if args.fit_tokens:
        fit = fit[: args.fit_tokens]
    if args.aux == "llmjepa":  # after truncation, so every pair lies inside the retained stream
        jepa_end = args.jepa_read == "end"
        jepa_rows = eligible_pairs(pairs, len(fit), args.jepa_k, args.block_size, jepa_end)
    tune, val = data.load_tokens("tune", V), data.load_tokens("val", V)
    T, B = args.block_size, args.batch
    total = max(1, int(args.epochs * len(fit) / (B * T)))
    cfg = GPTConfig(V, T, args.n_layer, args.n_head, args.d_model)
    model = GPT(cfg).to(dev)
    dyn = None
    if args.aux == "nextlat":
        dyn = LatentDynamics(args.d_model, args.dyn_hidden or round(8 * args.d_model / 3)).to(dev)
    elif args.aux == "mtp":
        dyn = LatentDynamics(args.d_model, args.dyn_hidden or round(8 * args.d_model / 3), with_token=False).to(dev)
    elif args.aux == "llmjepa":
        dyn = PredTokens(args.d_model, args.jepa_k).to(dev)
    elif args.aux == "distjepa":
        dyn = FutureJEPA(args.d_model, args.dyn_hidden or round(8 * args.d_model / 3),
                         head_type=args.dj_head, n_proto=args.dj_proto, tau=args.dj_tau,
                         init_beta=args.dj_beta, norm_mode=args.dj_norm).to(dev)
    opt = make_optimizer(model, args, dyn)
    rng = np.random.default_rng(args.seed)
    jrng = np.random.default_rng(args.seed + 10_000)  # llmjepa pairs; separate so CE batches match --data paired
    dj_gen = torch.Generator(device=dev).manual_seed(args.seed + 20_000)  # distjepa pair positions; separate from CE RNG
    step, train_s, wall_prev, hist = 0, 0.0, 0.0, []
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        if dyn is not None:
            dyn.load_state_dict(ck["aux"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["np_rng"]
        if "jrng" in ck:
            jrng.bit_generator.state = ck["jrng"]
        torch.set_rng_state(ck["torch_rng"].cpu())  # map_location moved it to dev
        step, train_s, hist = ck["step"], ck["train_s"], ck["hist"]
        wall_prev = ck.get("wall_s", float("nan"))  # older checkpoints didn't record it
        print(f"resumed at step {step}", flush=True)

    def save_ckpt():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": vars(cfg),
                    "np_rng": rng.bit_generator.state, "jrng": jrng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "step": step, "train_s": train_s, "wall_s": wall_prev + time.perf_counter() - loop_t0,
                    "hist": hist, "args": vars(args)} | ({"aux": dyn.state_dict()} if dyn is not None else {}), ckpt_path)

    def save_snapshot():  # weights only, loadable by probes.py and llmjepa_diag.py
        torch.save({"model": model.state_dict(), "cfg": vars(cfg), "step": step, "args": vars(args)}
                   | ({"aux": dyn.state_dict()} if dyn is not None else {}), run_dir / f"{args.name}@{step}.pt")

    out = {"env": env_info(dev) | {"tf32_matmul": True}, "args": vars(args), "cfg": vars(cfg),
           "n_params": model.n_params(False), "n_params_non_embedding": model.n_params(True),
           "fit_tokens_used": int(len(fit)), "total_steps": total, "tokens_per_step": B * T,
           "n_params_aux": sum(p.numel() for p in dyn.parameters()) if dyn is not None else 0}
    if args.aux == "llmjepa":
        out["jepa_pairs"] = {"paired_stories": int(len(pairs["story_lo"])), "used": int(len(jepa_rows))}
    print({k: out[k] for k in ["n_params", "n_params_non_embedding", "n_params_aux", "total_steps"]}, flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    offs = np.arange(T + 1)
    last_ckpt, run_loss, run_aux = time.perf_counter(), None, None
    loop_t0 = time.perf_counter()
    end = min(total, args.max_steps) if args.max_steps else total
    start_step = step
    while step < end:
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args, total)
        starts = rng.integers(0, len(fit) - T - 1, size=B)
        tok = torch.from_numpy(fit[starts[:, None] + offs].astype(np.int64)).to(dev, non_blocking=True)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            if dyn is None:
                logits = model(tok[:, :-1])
            else:
                logits, h = model(tok[:, :-1], return_hidden=True)
                if args.aux == "nextlat":
                    l_h, l_kl = nextlat_losses(model, dyn, tok[:, :-1], logits, h, args.horizon)
                elif args.aux == "mtp":
                    l_h, l_kl = mtp_loss(model, dyn, tok, h, args.mtp_k), torch.zeros((), device=dev)
                elif args.aux == "distjepa":
                    hc, ht = sample_future_pairs(tok[:, :-1], h, args.dj_horizon, args.dj_per_seq, generator=dj_gen)
                    l_h, l_var, l_tc = dyn.losses(hc, ht)
                    l_kl = torch.zeros((), device=dev)
                else:  # llmjepa
                    S, ls, M, lm = batch_views(fit, pairs, jepa_rows[jrng.integers(len(jepa_rows), size=args.jepa_batch)], args.jepa_k, jepa_end)
                    S, M = (torch.from_numpy(x).to(dev) for x in (S, M))
                    ls, lm = (torch.from_numpy(x).to(dev) for x in (ls, lm))
                    l_h, p, t = llmjepa_loss(model, dyn, S, ls, M, lm, args.jepa_sg, jepa_end, views=True)
                    l_kl = torch.zeros((), device=dev)
                    if use_vol:
                        l_var, l_tc = ((a + b) / 2 for a, b in zip(volume_terms(p), volume_terms(t)))
        ce = F.cross_entropy(logits.float().view(-1, V), tok[:, 1:].reshape(-1))
        loss = ce if dyn is None else ce + args.lam * l_h + lam_kl * l_kl
        if use_vol:
            loss = loss + args.vol_var * l_var + args.vol_tc * l_tc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        train_s += time.perf_counter() - t0
        step += 1
        li = ce.item()  # train_ema tracks CE only, comparable with E0
        run_loss = li if run_loss is None else 0.98 * run_loss + 0.02 * li
        if dyn is not None:
            if args.aux == "distjepa":
                ai = (l_h.item(), l_var.item(), l_tc.item())
            else:
                ai = (l_h.item(), l_kl.item())[:len(AUX_TERMS[args.aux])] + ((l_var.item(), l_tc.item()) if use_vol else ())
            run_aux = ai if run_aux is None else tuple(0.98 * a + 0.02 * b for a, b in zip(run_aux, ai))
        if step % 50 == 0:
            aux_s = "".join(f"{n} {v:.4f} " for n, v in zip(aux_terms, run_aux)) if run_aux else ""
            print(f"step {step}/{total} ce {run_loss:.4f} {aux_s}gnorm {gnorm:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} tok/s {B * T * step / train_s:,.0f}", flush=True)
        if step % args.eval_every == 0 or step == end or step in args.save_at:
            te0 = time.perf_counter()
            tce = stream_ce(model, tune, dev, n_targets=args.eval_tokens)
            hist.append({"step": step, "tokens": step * B * T, "train_ema": run_loss, "tune_prefix_ce": tce,
                         "train_s": train_s, "eval_s": time.perf_counter() - te0}
                        | ({f"{n}_ema": v for n, v in zip(aux_terms, run_aux)} if run_aux else {}))
            print(hist[-1], flush=True)
        if step in args.save_at:
            save_snapshot()
        if time.perf_counter() - last_ckpt > 60 * args.ckpt_minutes or step == end:
            save_ckpt()
            last_ckpt = time.perf_counter()

    # train_s: optimizer steps only. wall_s: the whole loop, incl. monitoring evals and checkpoints
    out |= {"steps_done": step, "train_s": round(train_s, 1),
            "wall_s": round(wall_prev + time.perf_counter() - loop_t0, 1),
            "monitor_s": round(sum(h["eval_s"] for h in hist), 1),
            "train_tok_per_s": B * T * step / max(train_s, 1e-9), "hist": hist}
    if dev == "cuda":
        out["gpu_peak_gb_train"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    if not args.no_final_eval:
        t0 = time.perf_counter()
        ce_t, ce_v = stream_ce(model, tune, dev), stream_ce(model, val, dev)
        (tu, _), (vu, vu_meta) = data.load_unseen("tune", V), data.load_unseen("val", V)
        ce_tu, ce_vu = stream_ce(model, tu, dev), stream_ce(model, vu, dev)
        out["results"] = {"tune_nats_tok": ce_t, "val_nats_tok": ce_v,
                          "val_nats_byte": per_byte(ce_v, "val", meta),
                          # stories with no exact copy in fit (about 70% of each split; report 008)
                          "tune_unseen_nats_tok": ce_tu, "val_unseen_nats_tok": ce_vu,
                          "val_unseen_nats_byte": ce_vu * vu_meta["targets"] / vu_meta["text_bytes"],
                          "eval": f"every target, windows of {T} with stride {T // 2}", "eval_s": time.perf_counter() - t0}
        print(out["results"], flush=True)
    if start_step == end and out_path.exists():  # rescoring a finished run: keep its training record
        out = json.loads(out_path.read_text()) | {"results": out.get("results"), "rescored_env": out["env"]}
        out_path.write_text(json.dumps(out, indent=2, default=float))
        print("rescored", out_path)
        return
    out["proc_peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2**30, 2)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
