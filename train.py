"""Train the small GPT (report 007, E0). Resumable: checkpoints by wall time, `--resume` continues.

  python train.py --name s384x6                         # one epoch of fit at the defaults
  python train.py --name pilot --max-steps 300 --no-final-eval   # throughput pilot

Batches are random (block_size + 1)-token windows of the fit stream (they may span story
boundaries; EOT separates stories). `tune` is used for monitoring and selection. `val` is
scored once, at the end, with `gpt.stream_ce`. Results: runs/007/<name>.json.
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
from gpt import GPT, GPTConfig, stream_ce

V = 4096


def lr_at(step, args, total):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    frac = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))


def make_optimizer(model, args):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith("pos")]
    rest = [p for n, p in model.named_parameters() if p.dim() < 2 or n.startswith("pos")]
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
    ap.add_argument("--fit-tokens", type=int, default=0, help="truncate fit stream (0 = all)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    dev = args.device
    run_dir = Path(__file__).resolve().parent / "runs" / "007"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, out_path = run_dir / f"{args.name}.pt", run_dir / f"{args.name}.json"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    meta = data.load_meta(V)
    fit = data.load_tokens("fit", V)
    if args.fit_tokens:
        fit = fit[: args.fit_tokens]
    tune, val = data.load_tokens("tune", V), data.load_tokens("val", V)
    T, B = args.block_size, args.batch
    total = max(1, int(args.epochs * len(fit) / (B * T)))
    cfg = GPTConfig(V, T, args.n_layer, args.n_head, args.d_model)
    model = GPT(cfg).to(dev)
    opt = make_optimizer(model, args)
    rng = np.random.default_rng(args.seed)
    step, train_s, wall_prev, hist = 0, 0.0, 0.0, []
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())  # map_location moved it to dev
        step, train_s, hist = ck["step"], ck["train_s"], ck["hist"]
        wall_prev = ck.get("wall_s", float("nan"))  # older checkpoints didn't record it
        print(f"resumed at step {step}", flush=True)

    def save_ckpt():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": vars(cfg),
                    "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "step": step, "train_s": train_s, "wall_s": wall_prev + time.perf_counter() - loop_t0,
                    "hist": hist, "args": vars(args)}, ckpt_path)

    out = {"env": env_info(dev) | {"tf32_matmul": True}, "args": vars(args), "cfg": vars(cfg),
           "n_params": model.n_params(False), "n_params_non_embedding": model.n_params(True),
           "fit_tokens_used": int(len(fit)), "total_steps": total, "tokens_per_step": B * T}
    print({k: out[k] for k in ["n_params", "n_params_non_embedding", "total_steps"]}, flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    offs = np.arange(T + 1)
    last_ckpt, run_loss = time.perf_counter(), None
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
            logits = model(tok[:, :-1])
        loss = F.cross_entropy(logits.float().view(-1, V), tok[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        train_s += time.perf_counter() - t0
        step += 1
        li = loss.item()
        run_loss = li if run_loss is None else 0.98 * run_loss + 0.02 * li
        if step % 50 == 0:
            print(f"step {step}/{total} loss {run_loss:.4f} gnorm {gnorm:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} tok/s {B * T * step / train_s:,.0f}", flush=True)
        if step % args.eval_every == 0 or step == end:
            te0 = time.perf_counter()
            tce = stream_ce(model, tune, dev, n_targets=args.eval_tokens)
            hist.append({"step": step, "tokens": step * B * T, "train_ema": run_loss, "tune_prefix_ce": tce,
                         "train_s": train_s, "eval_s": time.perf_counter() - te0})
            print(hist[-1], flush=True)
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
