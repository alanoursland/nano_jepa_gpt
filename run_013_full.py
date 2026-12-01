"""Report 013 full-epoch training, seed-0 gating, and 3-seed replication driver.

  python -m run_013_full

Runs every training, eval, and scale-diagnostic job in its own clean subprocess so
the parent process never initializes CUDA and GPU memory stays under ~4.7 GB.

Stage 1 (Seed-0 Gate):
  - dj_cat_rms_s0  (dist_cat, --dj-norm rms, tau=0.05, lam=0.5, vol_var=0.5, vol_tc=0.0)
  - dj_bern_rms_s0 (dist_bern, --dj-norm rms, tau=0.05, beta=1.9, lam=2.0, vol_var=0.02, vol_tc=0.02)
  - Evaluates [012:dj_cos_s0, 013:dj_cat_rms_s0, 013:dj_bern_rms_s0] and gates each
    new arm on val_unseen CE <= 1.4056 (within +0.02 of E0=1.3856) and eff_rank >= 50.

Stage 2 (3-Seed Replication):
  - dj_cos_s1, dj_cos_s2 (reusing runs/012/dj_cos_s0.pt)
  - seeds 1, 2 for each new arm that passes the Stage 1 gate.

Stage 3 (Unified Eval & Scale Diagnostics):
  - eval_012 --out-dir 013 --out eval_013_all
  - diag_scale_012 --out-dir 013 --out scale_diag_013_all --no-existing
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "013"

E0_S0_VU_CE = 1.3856
CE_BUDGET_DELTA = 0.0200
MAX_GATE_CE = E0_S0_VU_CE + CE_BUDGET_DELTA  # 1.4056
MIN_GATE_ERANK = 50.0

ARMS = {
    "dj_cos": [
        "--aux", "distjepa", "--dj-head", "cosine", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16",
        "--lam", "0.5", "--vol-var", "0.02", "--vol-tc", "0.02",
    ],
    "dj_cat_rms": [
        "--aux", "distjepa", "--dj-head", "dist_cat", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05",
        "--lam", "0.5", "--vol-var", "0.5", "--vol-tc", "0.0",
    ],
    "dj_bern_rms": [
        "--aux", "distjepa", "--dj-head", "dist_bern", "--dj-norm", "rms", "--dj-proto", "128",
        "--dj-horizon", "8", "--dj-per-seq", "16", "--dj-tau", "0.05", "--dj-beta", "1.9",
        "--lam", "2.0", "--vol-var", "0.02", "--vol-tc", "0.02",
    ],
}


def is_finished(name: str) -> bool:
    p_json = OUT_DIR / f"{name}.json"
    p_pt = OUT_DIR / f"{name}.pt"
    if not (p_json.exists() and p_pt.exists()):
        return False
    try:
        meta = json.loads(p_json.read_text())
        last_step = int(meta.get("hist", [{}])[-1].get("step", 0))
        return bool(meta.get("results")) and last_step >= 14678
    except Exception:
        return False


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"\n=== [{time.strftime('%H:%M:%S')}] {label} ===", flush=True)
    print("  cmd:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"=== [{time.strftime('%H:%M:%S')}] DONE {label} in {time.perf_counter() - t0:.1f}s ===", flush=True)


def run_train(arm: str, seed: int) -> str:
    name = f"{arm}_s{seed}"
    if is_finished(name):
        print(f"  [SKIP] {name} already finished in {OUT_DIR}", flush=True)
        return name
    cmd = [
        sys.executable, "-m", "train",
        "--name", name, "--run-dir", "013", "--seed", str(seed),
    ] + ARMS[arm]
    run_cmd(cmd, f"train {name}")
    return name


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Stage 1: Seed-0 gate for the two new scale-decoupled DistHead arms
    run_train("dj_cat_rms", 0)
    run_train("dj_bern_rms", 0)

    s0_specs = ["012:dj_cos_s0", "013:dj_cat_rms_s0", "013:dj_bern_rms_s0"]
    run_cmd(
        [sys.executable, "-m", "eval_012", "--out-dir", "013", "--out", "eval_013_s0", "--models"] + s0_specs,
        "eval_013_s0",
    )
    run_cmd(
        [sys.executable, "-m", "diag_scale_012", "--out-dir", "013", "--out", "scale_diag_013_s0",
         "--no-existing", "--models"] + s0_specs,
        "scale_diag_013_s0",
    )

    ev_s0 = json.loads((OUT_DIR / "eval_013_s0.json").read_text())
    sc_s0 = json.loads((OUT_DIR / "scale_diag_013_s0.json").read_text())

    gate = {}
    print("\n=== STAGE 1 SEED-0 GATE SUMMARY ===", flush=True)
    for arm in ["dj_cat_rms", "dj_bern_rms"]:
        name = f"{arm}_s0"
        vu = float(ev_s0["models"][name]["ce"]["all_ce"])
        hd = ev_s0["models"][name]["head_diag"]
        erank = float(hd["eff_rank_tgt_fp64"])
        lnf = float(sc_s0[name]["lnf_weight_rms"])
        ratio = float(sc_s0[name]["aux_to_ce_grad_ratio"])
        passed = (vu <= MAX_GATE_CE) and (erank >= MIN_GATE_ERANK)
        gate[arm] = {
            "passed": passed,
            "val_unseen_ce": vu,
            "delta_vs_e0": vu - E0_S0_VU_CE,
            "eff_rank_tgt_fp64": erank,
            "lnf_weight_rms": lnf,
            "aux_to_ce_grad_ratio": ratio,
        }
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] {name:16s} vu={vu:.4f} (dE0={vu - E0_S0_VU_CE:+.4f}, max={MAX_GATE_CE:.4f}) "
            f"erank={erank:.1f} lnf_rms={lnf:.3f} aux/ce={ratio:.3f}",
            flush=True,
        )
    (OUT_DIR / "gate_013_s0.json").write_text(json.dumps(gate, indent=1))

    # Stage 2: 3-seed replication (seeds 1 and 2)
    active_arms = ["dj_cos"] + [a for a in ["dj_cat_rms", "dj_bern_rms"] if gate[a]["passed"]]
    for arm in active_arms:
        for seed in (1, 2):
            run_train(arm, seed)

    # Stage 3: Unified full eval + scale diagnostics across all completed checkpoints
    all_specs = ["012:dj_cos_s0", "013:dj_cos_s1", "013:dj_cos_s2"]
    for arm in ["dj_cat_rms", "dj_bern_rms"]:
        all_specs.append(f"013:{arm}_s0")
        if gate[arm]["passed"]:
            all_specs.extend([f"013:{arm}_s1", f"013:{arm}_s2"])

    run_cmd(
        [sys.executable, "-m", "eval_012", "--out-dir", "013", "--out", "eval_013_all", "--models"] + all_specs,
        "eval_013_all",
    )
    run_cmd(
        [sys.executable, "-m", "diag_scale_012", "--out-dir", "013", "--out", "scale_diag_013_all",
         "--no-existing", "--models"] + all_specs,
        "scale_diag_013_all",
    )
    print(f"\nALL REPORT 013 RUNS & EVALS COMPLETE in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
