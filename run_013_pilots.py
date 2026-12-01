"""300-step scale-decoupling & calibration pilots for Report 013.

  python -m run_013_pilots

Tests RMS-normalized DistHead variants (`--dj-norm rms` and `rms_z`, with no L_tc
sharpness juicing on dist_cat) against 300-step E0 and Cosine-JEPA references,
recording tune_prefix_ce, held-out head diagnostics, lnf_rms, and aux/ce grad ratios.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import data
from diag_012 import load_gpt
from diag_scale_012 import measure_model_scales
from eval_012 import future_head_diag

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "013"

PILOTS = [
    ("pilot_e0_ref", []),
    ("pilot_cos_ref", [
        "--aux", "distjepa", "--dj-head", "cosine", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16",
        "--lam", "0.5", "--vol-var", "0.02", "--vol-tc", "0.02",
    ]),
    ("pilot_bern_rms_l1", [
        "--aux", "distjepa", "--dj-head", "dist_bern", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05", "--dj-beta", "1.9",
        "--lam", "1.0", "--vol-var", "0.02", "--vol-tc", "0.02",
    ]),
    ("pilot_bern_rms_l3", [
        "--aux", "distjepa", "--dj-head", "dist_bern", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05", "--dj-beta", "1.9",
        "--lam", "3.0", "--vol-var", "0.02", "--vol-tc", "0.02",
    ]),
    ("pilot_bern_rmsz_l2", [
        "--aux", "distjepa", "--dj-head", "dist_bern", "--dj-norm", "rms_z", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05", "--dj-beta", "1.9",
        "--lam", "2.0", "--vol-var", "0.02", "--vol-tc", "0.02",
    ]),
    ("pilot_cat_rms_t05", [
        "--aux", "distjepa", "--dj-head", "dist_cat", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05",
        "--lam", "0.5", "--vol-var", "0.5", "--vol-tc", "0.0",
    ]),
    ("pilot_cat_rms_t08", [
        "--aux", "distjepa", "--dj-head", "dist_cat", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.08",
        "--lam", "0.5", "--vol-var", "0.5", "--vol-tc", "0.0",
    ]),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Phase 1: run all training subprocesses before initializing CUDA in this process
    for name, extra in PILOTS:
        cmd = [sys.executable, "-m", "train", "--name", name, "--run-dir", "013",
               "--seed", "0", "--max-steps", "300", "--eval-every", "300", "--no-final-eval"] + extra
        print("\n=== RUNNING", name, "===", flush=True)
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines()[-5:]:
            print(" ", line, flush=True)

    # Phase 2: evaluate head diagnostics & scales sequentially in this process
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vu, _ = data.load_unseen("val", 4096)
    seqs = [vu[i * 512:(i + 1) * 512].astype(np.int64) for i in range(64)]
    x_val = torch.tensor(np.stack(seqs), dtype=torch.long, device=dev)

    summary = {}
    for name, _ in PILOTS:
        meta = json.loads((OUT_DIR / f"{name}.json").read_text())
        m, ck = load_gpt(OUT_DIR / f"{name}.pt", dev)
        hd = future_head_diag(m, ck, vu, dev)
        del m
        sc = measure_model_scales(f"013:{name}", dev, x_val)
        if dev == "cuda":
            torch.cuda.empty_cache()
        summary[name] = {
            "train_s": meta["train_s"],
            "gpu_peak_gb": meta.get("gpu_peak_gb_train"),
            "n_params_aux": meta["n_params_aux"],
            "step_300": meta["hist"][-1],
            "head_diag": hd,
            "scale": sc,
        }
        ce300 = meta["hist"][-1]["tune_prefix_ce"]
        ratio = sc.get("aux_to_ce_grad_ratio", 0.0)
        aratio = sc.get("align_to_ce_grad_ratio", 0.0)
        ret1 = hd["retrieval_centered_top1"] if hd else 0.0
        erank = hd["eff_rank_tgt_fp64"] if hd else 0.0
        print(
            f"  [SUMMARY] {name:20s} tune_ce={ce300:.4f} lnf_rms={sc['lnf_weight_rms']:.3f} "
            f"h_pre={sc['h_pre_norm_mean']:.1f} aux/ce={ratio:.3f} (align/ce={aratio:.3f}) "
            f"ret1={ret1:.3f} erank={erank:.1f}",
            flush=True,
        )
    out_path = OUT_DIR / "pilots_013_summary.json"
    out_path.write_text(json.dumps(summary, indent=1, default=float))
    print("\nwrote", out_path, flush=True)


if __name__ == "__main__":
    main()
