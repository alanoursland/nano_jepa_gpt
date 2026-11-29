"""300-step scaling & stability pilots for Future-Span Distance-JEPA (report 012).

  python -m run_012_pilots

Runs 300 steps (using full 1-epoch LR schedule) for:
  - pilot_dj_bern: dist_bern (radius-shifted energy logistic, K=128, W=8, lam=0.5, vol_var=0.02, vol_tc=0.02)
  - pilot_dj_cat:  dist_cat  (categorical responsibilities + InfoMax, K=128, W=8, lam=0.5, vol_var=0.5, vol_tc=0.1)
  - pilot_dj_cos:  cosine    (parameter-matched cosine control, K=128, W=8, lam=0.5, vol_var=0.02, vol_tc=0.02)
Then inspects held-out val_unseen head diagnostics (pred vs identity vs shuffled, dead protos, rank).
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

import data
from diag_012 import load_gpt
from eval_012 import future_head_diag

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "012"

PILOTS = [
    ("pilot_dj_bern", ["--aux", "distjepa", "--dj-head", "dist_bern", "--dj-proto", "128",
                       "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05", "--dj-beta", "1.9",
                       "--lam", "0.5", "--vol-var", "0.02", "--vol-tc", "0.02"]),
    ("pilot_dj_cat",  ["--aux", "distjepa", "--dj-head", "dist_cat", "--dj-proto", "128",
                       "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05",
                       "--lam", "0.5", "--vol-var", "0.5", "--vol-tc", "0.1"]),
    ("pilot_dj_cos",  ["--aux", "distjepa", "--dj-head", "cosine", "--dj-proto", "128",
                       "--dj-horizon", "8", "--dj-per-seq", "16",
                       "--lam", "0.5", "--vol-var", "0.02", "--vol-tc", "0.02"]),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vu, _ = data.load_unseen("val", 4096)
    summary = {}
    for name, extra in PILOTS:
        cmd = [sys.executable, "-m", "train", "--name", name, "--run-dir", "012",
               "--seed", "0", "--max-steps", "300", "--eval-every", "300", "--no-final-eval"] + extra
        print("\n=== RUNNING", name, "===", flush=True)
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines()[-8:]:
            print(" ", line, flush=True)
        meta = json.loads((OUT_DIR / f"{name}.json").read_text())
        m, ck = load_gpt(OUT_DIR / f"{name}.pt", dev)
        hd = future_head_diag(m, ck, vu, dev)
        del m
        summary[name] = {
            "train_s": meta["train_s"],
            "gpu_peak_gb": meta.get("gpu_peak_gb_train"),
            "n_params_aux": meta["n_params_aux"],
            "step_300": meta["hist"][-1],
            "head_diag": hd,
        }
        print("  HEAD_DIAG:", json.dumps(hd), flush=True)
    (OUT_DIR / "pilots_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\nwrote", OUT_DIR / "pilots_summary.json", flush=True)


if __name__ == "__main__":
    main()
