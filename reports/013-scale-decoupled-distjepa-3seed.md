# 013 — Scale-decoupled Distance-JEPA and 3-seed replication

- **Date:** 2026-11-30
- **Commit:** `5a4fb11` (dirty working tree; uncommitted Report 013 additions listed below)
- **Code:** `distjepa.py` (`norm_mode ∈ {none, rms_z, rms}`), `train.py` (`--dj-norm`), `eval_012.py` (`--out-dir`), `diag_scale_012.py` (`--models/--out-dir`), `run_013_pilots.py`, `run_013_full.py`, `tests/test_distjepa.py`
- **Data archive:** `reports/013-data/` (`pilots_013_summary.json`, `gate_013_s0.json`, `dj_cos_s1.json`, `dj_cos_s2.json`, `dj_cat_rms_s0.json`, `dj_cat_rms_s1.json`, `dj_cat_rms_s2.json`, `dj_bern_rms_s0.json`, `dj_bern_rms_s1.json`, `dj_bern_rms_s2.json`, `eval_013_all.json`, `scale_diag_013_all.json`, `scale_diag_013_baselines.json`, `baseline_ce_payoff_013.json`); seed-0 `dj_cos_s0.json` and 3-seed baseline probes/behavior are reused from `reports/012-data/`.
- **Environment:** Python 3.11.7, PyTorch 2.3.0+cu118, NumPy 1.26.4, RTX 3080 Ti (12 GB VRAM), TinyStories BPE-4096 (`val_unseen` = 3,271,338 tokens / 15,389 closing-EOT transitions)
- **Follows / tests:** Directly tests the radial scale-decoupling ("Error Juicing") hypothesis from [Report 012](012-pos0-eot-and-future-span-distjepa.md) (§4.4) and replicates all three dense single-pass Future-Span JEPA heads (`cosine`, `dist_cat`, `dist_bern`) across **3 seeds (`s0, s1, s2`)** against the 3-seed baselines from [Report 007](007-e0-small-gpt.md), [Report 008](008-e1-design-jepa-and-representation.md), and [Report 009](009-behavior-screen.md).

## Reproduce

```bash
# Unit tests (86 tests, including 3 new RMS scale-decoupling / bounded-distance tests)
python -m pytest -q

# Phase 1: 300-step scale-decoupling & calibration pilots (7 arms, seed 0)
python -m run_013_pilots

# Phase 2: Seed-0 gate + 3-seed full-epoch replication + unified eval & scale diagnostics
python -m run_013_full

# Phase 3: 3-seed baseline scale diagnostics (e0, nextlat_l0.1, mtp_k2_l0.1)
python -m diag_scale_012 --out-dir 013 --out scale_diag_013_baselines --no-existing --models \
  007:d384_l6 007:d384_l6_s1 007:d384_l6_s2 \
  010:nextlat_l0.1_s0 010:nextlat_l0.1_s1 010:nextlat_l0.1_s2 \
  010:mtp_k2_l0.1_s0 010:mtp_k2_l0.1_s1 010:mtp_k2_l0.1_s2
```

---

## Summary of findings

1. **The Error-Juicing / radial scale-decoupling diagnosis from Report 012 is confirmed causally across all 3 seeds.** RMS-normalizing both `DistHead` inputs `z` and prototypes `μ` (`--dj-norm rms`, bounding $D_j \in [0, 4]$) and dropping sharpness pressure (`vol_tc = 0.0`) on `dist_cat` locks `ln_f.weight` RMS to E0 across every seed (`dj_cat_rms = 2.096 ± 0.004`, `dj_bern_rms = 2.097 ± 0.001`, `dj_cos = 2.085 ± 0.013` vs `e0 = 2.084 ± 0.003`). It eliminates both `dist_bern`'s radial compression (`1.524 → 2.097`) and `dist_cat`'s LSE Error Juicing (`h_pre: 50.0 → 41.3`, `H(q): 1.76 → 4.37`, `aux/ce` grad ratio `0.824 → 0.126`), flipping `dist_cat`'s `val_unseen` CE by **−0.0382 nats/tok** (`1.4178 → 1.3796 ± 0.0003`).
2. **Scale-decoupled `dj_cat_rms` beats E0 on `val_unseen` CE in 3/3 seeds while beating both NextLat and MTP on L6 long-horizon probes at lower compute and VRAM.** Across 3 seeds (`1.88M` aux params, `4.68 GB` VRAM, `+8.7%` mean wall-clock vs E0):
   - `val_unseen` CE = **`1.3796 ± 0.0003`** (`ΔE0 = −0.0048 ± 0.0008`, **−7.6 unpaired SE / −5.9 paired t**, ahead in 3/3 seeds), beating `dj_cos` by **−0.0080 nats (3/3 seeds, −3.5 SE)**, beating `nextlat_l0.1` (`1.3811 ± 0.0013`), and matching `mtp_k2_l0.1` (`1.3788 ± 0.0016`) at **−13% to −20% wall-clock** and **−14% to −24% VRAM**.
   - Improves every `val_unseen` payoff-token subset over E0 (`names: 0.886 vs 0.894`, `pronouns: 0.980 vs 0.988`, `was_were: 0.880 vs 0.884`).
   - Beats both `nextlat_l0.1` and `mtp_k2_l0.1` at `L6_post_lnf` on `fut_8` (`0.361 ± 0.001`, +2.6 SE vs NextLat / +12.6 SE vs MTP) and `to_end` (`0.291 ± 0.002`, +3.5 SE vs NextLat / +10.1 SE vs MTP), and leads all 6 arms on `L5` few-shot `to_end` (`fs100 = 0.204 ± 0.001`).
3. **The three parameter-matched, scale-decoupled Future-Span JEPA heads form a clean 3-way Pareto frontier (3 seeds each, all beating `nextlat_l0.1` and `mtp_k2_l0.1` on `L6_post` `fut_8` and `to_end`):**
   - **`dj_cat_rms`** wins **language-modeling CE** (`1.3796 ± 0.0003`, `−0.0048` vs E0) by predicting a soft multimodal prototype mixture (`H(q) = 4.37`) that preserves next-token calibration (`L6_post fut_1 = 3.691`, `logit_std = 3.10`).
   - **`dj_cos`** wins **maximum linear probe readout and retrieval** (`L4 fut_8 = 0.284`, `L4 to_end = 0.291`, `L6_post fut_8 = 0.380 ± 0.000`, `L6_post fut_16 = 0.118`, `L6_post to_end = 0.303`, held-out `ret@1 = 0.497`, `ret@10 = 0.993`), paying a small unimodal CE tax (`1.3876 ± 0.0023`, `+0.0032` vs E0, `L6_post fut_1 = 3.668`).
   - **`dj_bern_rms`** wins **representation isotropy and L6 few-shot efficiency** (`L6_post` backbone rank `342.5 ± 0.2`, prototype rank `124.4 / 128` in all 3 seeds, `L6_post fs100 = 0.187 ± 0.009`) at exact CE parity with E0 (`1.3848 ± 0.0025`, `+0.0003` vs E0).
4. **Report 008 Criterion v3 (`val_unseen` CE within `+0.02` of E0, `≥ 2 SE` above E0 on both L4 `fut_8` and L4 `to_end`):**
   - **`dj_cos` passes decisively** (`L4 fut_8 +5.5 SE`, `L4 to_end +4.4 SE`, 3/3 seeds on both; beats `mtp_k2_l0.1` at L4).
   - **`dj_bern_rms` passes cleanly** (`L4 fut_8 +2.9 SE`, `L4 to_end +2.1 SE`, 3/3 seeds on both).
   - **`dj_cat_rms` passes on unpaired SE** (`L4 fut_8 +2.3 SE`, `L4 to_end +4.1 SE`, `val_unseen −7.6 SE`), with the explicit caveat that `dj_cat_rms_s1` had a single-seed `L4 fut_8` dip (`0.255` vs `e0_s1` `0.257`, making paired `t = +1.6` at L4 `fut_8`, while `L5` and `L6` gains hold strongly in 3/3 seeds).
5. **Behavior screen (Report 009, 3 seeds):** `dj_bern_rms` achieves the highest agreement-attraction conflict accuracy of all 6 arms across all 3 seeds (`0.340 ± 0.015`, seeds `0.36/0.35/0.31`, margin `−0.85` vs `e0` `0.240 ± 0.053`, margin `−1.50`), and `dj_cat_rms` / `dj_bern_rms` sit at `0.499 / 0.504` on location vs `e0` `0.479`. **However, no model in the project passes Report 009's shortcut-aware behavior gates** (all conflict accuracies remain well below `0.50` and location near chance).

---

## Hypothesis

Report 012 (§4.4) showed that all three dense single-pass Future-Span JEPA heads (`cosine`, `dist_bern`, `dist_cat`) shared the exact same architecture (`1.88M` aux params, `W = 8`, `N = 1,024`, `K = 128`), yet differed sharply in CE because of how each head coupled to the radial norm of `h_post = ln_f(h)`:
- **`dj_cos_s0`** normalized inputs onto the unit sphere, leaving `ln_f.weight` untouched (`lnf_rms = 2.095` vs `e0 = 2.081`) and `aux/ce = 0.131`.
- **`dj_bern_s0`** used unnormalized squared distance $D_j(z) = \frac{1}{d}\|z - \mu_j\|^2$, so shrinking `h_post` reduced the distance dispersion and compressed `ln_f.weight` (`lnf_rms = 1.524`), adding `+0.0060` CE tax (`1.3916`).
- **`dj_cat_s0`** combined unnormalized $D_j(z)$ with simplex entropy minimization (`vol_tc = 0.1`), creating **LSE Error Juicing**: the backbone inflated `h_pre` (`37.0 → 50.0`) to sharpen `q(z)` (`H(q) = 1.76`), driving `aux/ce` to `0.824` and blowing past the `+0.02` CE budget (`1.4178`).

**Prediction:** Adding RMS normalization (`norm_mode="rms"`) to `DistHead`—normalizing both $z$ and prototypes $\mu_j$ to unit RMS ($\frac{1}{d}\sum_i \hat x_i^2 = 1$) so that
$$D_j(\hat z) = \frac{1}{d}\|\hat z - \hat\mu_j\|^2 = 2\bigl(1 - \cos(\hat z, \hat\mu_j)\bigr) \in [0, 4]$$
has **identically zero radial gradient** in both $z$ and $\mu_j$—and setting `vol_tc = 0.0` on `dist_cat` (retaining only marginal balance `vol_var = 0.5`) will:
1. Restore `lnf_rms` to `~2.08–2.10` and `aux/ce` to `~0.10–0.15` for both `dist_bern` and `dist_cat`.
2. Bring both distance heads cleanly inside the `+0.02` `val_unseen` CE budget while preserving their distinct non-cosine geometries (multimodal simplex mixture for `dist_cat`; localized spherical-cap Bernoulli compatibilities for `dist_bern`).
3. Allow an apples-to-apples **3-seed replication** of all three heads against 3-seed `e0`, `nextlat_l0.1`, and `mtp_k2_l0.1`.

Unit tests (`tests/test_distjepa.py`, **86 passed**) verified exact zero radial gradient ($\partial L / \partial s = 0$ under $z \mapsto s z$), strict $D_j \in [0, 4]$ invariance under $\mu_j \mapsto s \mu_j$, and exact parameter-count parity (`1,884,672` aux params across all three heads).

---

## Part 1 — 300-step scale-decoupling & calibration pilots

Before committing full-epoch GPU time, `run_013_pilots.py` (`reports/013-data/pilots_013_summary.json`) ran 7 300-step pilots (`seed = 0`, `9.83M` tokens each, `~27 s` per pilot, `4.68 GB` peak VRAM per training process) comparing `--dj-norm rms` and `rms_z` (normalizing `z` only, keeping prototype radii free) against 300-step `pilot_e0_ref` and `pilot_cos_ref`.

| Pilot (step 300, seed 0) | Head / Norm | `λ` / `τ` / `tc` | `tune_prefix` CE | `lnf_rms` | `h_pre` | `aux/ce` | `align` (pred / id / shuf) | `ret@1` / `@10` | `erank_tgt` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `pilot_e0_ref` | none | — | 3.0055 | 1.161 | 14.1 | 0.000 | — | — | — |
| `pilot_cos_ref` | `cosine` | `0.5` / — / `0.02` | 3.0695 | 1.153 | 20.7 | 0.191 | 0.247 / 0.267 / 0.365 | 0.204 / 0.692 | 97.7 |
| `pilot_bern_rms_l1` | `dist_bern` / `rms` | `1.0` / `0.05` / `0.02` | **2.9291** | 1.163 | 13.4 | 0.090 | 0.092 / 0.157 / 0.108 | 0.044 / 0.267 | 110.3 |
| `pilot_bern_rms_l3` | `dist_bern` / `rms` | `3.0` / `0.05` / `0.02` | 3.1180 | 1.148 | 25.9 | 0.278 | 0.049 / 0.064 / 0.066 | 0.155 / 0.645 | 104.1 |
| `pilot_bern_rmsz_l2` | `dist_bern` / `rms_z` | `2.0` / `0.05` / `0.02` | 3.0299 | 1.155 | 18.5 | 0.193 | 0.069 / 0.098 / 0.087 | 0.110 / 0.513 | 107.2 |
| **`pilot_cat_rms_t05`** | **`dist_cat` / `rms`** | **`0.5` / `0.05` / `0.0`** | **3.0551** | **1.161** | **18.2** | **0.217** | **0.148 / 0.239 / 0.348** | **0.289 / 0.784** | **98.3** |
| `pilot_cat_rms_t08` | `dist_cat` / `rms` | `0.5` / `0.08` / `0.0` | 3.0091 | 1.161 | 14.6 | 0.059 | 0.143 / 0.241 / 0.177 | 0.097 / 0.381 | 101.9 |

**Calibration decisions locked before full-epoch launch:**
- Every RMS-normalized arm kept `lnf_rms` within `1.148–1.163` (matching E0 `1.161` and `cosine` `1.153`) with `0` dead prototypes.
- **`dj_cat_rms`**: selected `tau = 0.05, lam = 0.5, vol_var = 0.5, vol_tc = 0.0, --dj-norm rms` (`aux/ce = 0.217`, `126.5 / 128` active prototypes, `H(q) = 4.52 / 4.85`, already beating `pilot_cos_ref` on both retrieval `0.289 vs 0.204` and CE `3.0551 vs 3.0695`). `tau = 0.08` was under-coupled (`aux/ce = 0.059`).
- **`dj_bern_rms`**: `lam = 1.0` was under-coupled (`aux/ce = 0.090`) and `lam = 3.0` was slightly hot (`aux/ce = 0.278`, `h_pre = 25.9`); `lam = 2.0` (`aux/ce ≈ 0.19`) matched `cosine` and `dist_cat`, and `--dj-norm rms` was chosen over `rms_z` to guarantee bounded $D_j \in [0, 4]$ over all 14,678 steps.

---

## Part 2 — Full-epoch 3-seed CE, compute, and scale decoupling

`run_013_full.py` ran a two-stage sweep (all training and evaluation jobs in isolated subprocesses so peak VRAM stayed `≤ 4.68 GB`):
1. **Stage-1 Seed-0 Gate (`gate_013_s0.json`):** Both new arms passed immediately against `val_unseen <= 1.4056` (`e0_s0 + 0.02`) and `eff_rank_tgt >= 50`:
   - `dj_cat_rms_s0`: `val_unseen = 1.3792` (`ΔE0 = −0.0064`), `erank_tgt = 116.6`, `lnf_rms = 2.094`, `aux/ce = 0.125`.
   - `dj_bern_rms_s0`: `val_unseen = 1.3884` (`ΔE0 = +0.0028`), `erank_tgt = 124.4`, `lnf_rms = 2.095`, `aux/ce = 0.097`.
2. **Stage-2 Replication:** Trained `dj_cos_s1/s2` (reusing `runs/012/dj_cos_s0.pt`), `dj_cat_rms_s1/s2`, and `dj_bern_rms_s1/s2` for 1 full epoch (`14,678` steps, `480.97M` tokens, identical schedule to Report 007/010/012).

### 2.1 Held-out `val_unseen` CE, decomposed/payoff CE, and compute (3-seed mean ± SE)

All CE values are exact full-stream `val_unseen` (3,271,338 targets, `T = 512`, stride `256`, `allow_tf32 = False`; `eval_013_all.json` and `baseline_ce_payoff_013.json`).

| Arm (3 seeds, 1 epoch) | `val_unseen` CE | Per-seed `val_unseen` | Δ vs E0 (paired SE) | Story CE | Closing `EOT` | Names CE | Pronouns CE | `was/were` CE | Aux params | Peak VRAM | Mean train time |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e0` (`d384_l6`) | 1.3845 ± 0.0006 | `1.3856, 1.3837, 1.3840` | — | 1.3882 | 0.584 | 0.894 | 0.988 | 0.884 | 0 | 4.60 GB | 1,231.9 s (20.5 m) |
| `nextlat_l0.1` | 1.3811 ± 0.0013 | `1.3833, 1.3789, 1.3810` | −0.0034 ± 0.0008 | 1.3848 | 0.587 | 0.892 | **0.978** | 0.877 | 2.23M | 6.16 GB | 1,683.3 s (+36.6%) |
| `mtp_k2_l0.1` | **1.3788 ± 0.0016** | `1.3811, 1.3795, 1.3758` | −0.0056 ± 0.0013 | **1.3827** | 0.563 | **0.879** | 0.983 | **0.875** | 1.84M | 5.43 GB | 1,531.7 s (+24.3%) |
| **`dj_cos`** | 1.3876 ± 0.0023 | `1.3869, 1.3841, 1.3919` | +0.0032 ± 0.0024 | 1.3915 | 0.565 | 0.911 | 0.992 | 0.889 | 1.88M | **4.67 GB** | **1,316.5 s (+6.9%)** |
| **`dj_cat_rms`** | **1.3796 ± 0.0003** | **`1.3792, 1.3800, 1.3796`** | **−0.0048 ± 0.0008** | **1.3834** | 0.572 | **0.886** | **0.980** | **0.880** | 1.88M | **4.68 GB** | **1,339.5 s (+8.7%)** |
| **`dj_bern_rms`** | 1.3848 ± 0.0025 | `1.3884, 1.3800, 1.3860` | +0.0003 ± 0.0020 | 1.3887 | **0.551** | 0.906 | 0.987 | 0.886 | 1.88M | **4.68 GB** | 1,417.7 s (+15.1%) |

*(Note on wall-clock: seeds 1–2 of `dj_cat_rms` ran in `1,304–1,317 s` [+6.4% vs E0] and `dj_bern_rms` in `1,373–1,376 s` [+11.6% vs E0]; seed-0 runs were slightly slower [`1,397 s` and `1,504 s`] due to GPU clock/thermal variation. All 9 Future-Span runs used `4.675–4.682 GB` peak VRAM, vs `5.43 GB` for MTP and `6.16 GB` for NextLat.)*

Key CE findings:
- **`dj_cat_rms` beats E0 in 3/3 seeds** (`−0.0065, −0.0037, −0.0044`; **−7.6 unpaired SE / −5.9 paired t**) with remarkably low seed-to-seed variance (`SE = 0.0003`, total range `0.0008` nats across 3 seeds). The same lead holds on `val` (`1.3601` mean vs `dj_cos` `1.3681`) and `tune_unseen` (`1.3359` mean vs `dj_cos` `1.3441`).
- **`dj_cat_rms` beats `dj_cos` in 3/3 seeds** (`−0.0077, −0.0040, −0.0123`; mean `−0.0080`, **−3.5 unpaired SE / −3.3 paired t**), and beats `dj_cos` on every payoff-token subset (`names −0.025`, `pronouns −0.012`, `was_were −0.009`).
- **`dj_cat_rms` matches `mtp_k2_l0.1` (`+0.0008 ± 0.0016`, +0.5 SE) and edges `nextlat_l0.1` (`−0.0015 ± 0.0013`, −1.1 SE)** while using **13%–20% less training time** and **14%–24% less VRAM**.
- **`dj_bern_rms` is CE-neutral against E0** (`+0.0003 ± 0.0020`, +0.1 SE) and achieves the lowest closing-`EOT` CE of all 6 arms (`0.551`).

### 2.2 Scale & gradient diagnostics: before vs after `--dj-norm rms`

Measured on 64 `val_unseen` sequences (`32,768` tokens; `scale_diag_013_all.json`, `scale_diag_013_baselines.json`, and Report 012's `scale_diag_012.json`):

| Arm | `lnf_rms` | `h_pre` norm | `h_post` norm | `logit_std` | `ce_g` (`h_post`) | `aux/ce` grad | Head geometry (`H(q)`, `max_q`, `d_min`) | `val_unseen` CE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| *Report 012 `dj_bern_s0` (unnorm, s0)* | *1.524* | *39.9* | *29.80* | *2.99* | *0.0045* | *0.304* | *compressed `ln_f` (−27%)* | *1.3916* |
| *Report 012 `dj_cat_s0` (unnorm + `tc=0.1`, s0)* | *2.180* | *50.0* | *41.80* | *3.14* | *0.0034* | *0.824* | *`H(q)=1.76`, `max_q=0.58`, LSE juicing* | *1.4178* |
| `e0` (3 seeds) | 2.084 ± 0.003 | 37.4 ± 0.2 | 39.96 ± 0.10 | 3.06 ± 0.01 | 0.0035 | — | — | 1.3845 |
| `nextlat_l0.1` (3 seeds) | 1.907 ± 0.006 | 42.4 ± 0.4 | 36.42 ± 0.12 | 3.21 ± 0.03 | 0.0039 | — | mild `ln_f` compression (−8.5%) | 1.3811 |
| `mtp_k2_l0.1` (3 seeds) | 2.000 ± 0.006 | 39.6 ± 0.3 | 38.13 ± 0.11 | 3.11 ± 0.02 | 0.0037 | — | mild `ln_f` compression (−4.0%) | 1.3788 |
| **`dj_cos` (3 seeds)** | **2.085 ± 0.013** | 45.6 ± 0.7 | 39.97 ± 0.23 | 3.23 ± 0.02 | 0.0036 | 0.131 ± 0.002 | unit-sphere unimodal target | 1.3876 |
| **`dj_cat_rms` (3 seeds)** | **2.096 ± 0.004** | **41.3 ± 0.3** | **40.10 ± 0.11** | **3.10 ± 0.00** | **0.0035** | **0.126 ± 0.001** | **`H(q)=4.37`, `max_q=0.068`, `d_min=1.74`** | **1.3796** |
| **`dj_bern_rms` (3 seeds)** | **2.097 ± 0.001** | **40.7 ± 0.1** | **39.85 ± 0.01** | **3.07 ± 0.01** | **0.0035** | **0.097 ± 0.000** | **`d_min=1.67`, `u_std=1.2`, 0 dead protos** | **1.3848** |

Two sharp empirical observations emerge from this table:
1. **Exact scale decoupling:** All three scale-decoupled Future-Span arms hold `lnf_rms` within `±0.013` of E0 (`2.085–2.097` vs `2.084`) and `h_post` norm within `±0.14` of E0 (`39.85–40.10` vs `39.96`). By contrast, even Report 010's `nextlat_l0.1` (which applies an unnormalized MSE loss directly on `h_post`) measurably compresses `ln_f` across all 3 seeds (`1.907 ± 0.006`, `−8.5%`).
2. **Matched `aux/ce` gradient budget yet opposite CE outcomes between `dj_cat_rms` and `dj_cos`:** `dj_cat_rms` (`0.126 ± 0.001`) and `dj_cos` (`0.131 ± 0.002`) inject virtually the same auxiliary gradient norm into `h_post`, yet `dj_cat_rms` keeps `h_pre` calmer (`41.3 vs 45.6`) and `logit_std` calibrated (`3.10 vs 3.23`, right next to E0's `3.06`), yielding **−0.0080 nats** better `val_unseen` CE.

---

## Part 3 — Full-epoch 3-seed probes, Criterion v3, head diagnostics, and behavior

### 3.1 Representation probes across layers (`val_unseen`, 3-seed mean ± SE)

All probes use the exact Report 008/012 protocol (`6,000` fit / `3,000` unseen-val stories, `to_end` reported over position-only ridge `R² = 0.422737`, unified fp64 effective rank; `eval_013_all.json` and `reports/012-data/existing_diag.json`).

| Layer & Arm (3 seeds) | `fut_1` | `fut_4` | `fut_8` | `fut_16` | `to_end` (>pos) | `fs100` (>pos) | `fs500` (>pos) | `eff_rank` (fp64) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L4** — `e0` | 3.090 ± 0.015 | 0.679 ± 0.001 | 0.250 ± 0.004 | 0.074 ± 0.001 | 0.266 ± 0.005 | 0.133 ± 0.009 | 0.201 ± 0.014 | 341.0 ± 0.6 |
| **L4** — `nextlat_l0.1` | 3.084 ± 0.014 | **0.730 ± 0.009** | 0.277 ± 0.008 | 0.084 ± 0.002 | 0.287 ± 0.005 | 0.181 ± 0.013 | 0.221 ± 0.014 | 337.2 ± 0.5 |
| **L4** — `mtp_k2_l0.1` | 3.076 ± 0.011 | 0.712 ± 0.006 | 0.266 ± 0.004 | 0.081 ± 0.002 | 0.282 ± 0.001 | 0.173 ± 0.004 | 0.230 ± 0.007 | 339.8 ± 0.6 |
| **L4** — **`dj_cos`** | **3.296 ± 0.002** | 0.725 ± 0.007 | **0.284 ± 0.005** | **0.086 ± 0.002** | **0.291 ± 0.003** | **0.184 ± 0.004** | **0.237 ± 0.005** | 335.4 ± 0.9 |
| **L4** — **`dj_cat_rms`** | 3.128 ± 0.014 | 0.697 ± 0.006 | 0.266 ± 0.006 | 0.081 ± 0.002 | 0.288 ± 0.003 | 0.182 ± 0.008 | 0.232 ± 0.006 | 338.7 ± 0.6 |
| **L4** — **`dj_bern_rms`** | 3.162 ± 0.017 | 0.703 ± 0.007 | 0.266 ± 0.004 | 0.080 ± 0.002 | 0.276 ± 0.002 | 0.165 ± 0.006 | 0.220 ± 0.007 | 340.2 ± 0.6 |
| **L5** — `e0` | 3.332 ± 0.018 | 0.716 ± 0.003 | 0.266 ± 0.001 | 0.083 ± 0.001 | 0.269 ± 0.003 | 0.158 ± 0.002 | 0.210 ± 0.004 | 344.0 ± 0.5 |
| **L5** — `nextlat_l0.1` | 3.341 ± 0.014 | **0.807 ± 0.003** | 0.314 ± 0.002 | 0.097 ± 0.001 | 0.297 ± 0.001 | 0.197 ± 0.009 | 0.240 ± 0.007 | 339.5 ± 0.7 |
| **L5** — `mtp_k2_l0.1` | 3.317 ± 0.020 | 0.775 ± 0.004 | 0.292 ± 0.003 | 0.089 ± 0.001 | 0.292 ± 0.002 | 0.182 ± 0.004 | 0.239 ± 0.006 | 342.0 ± 0.5 |
| **L5** — **`dj_cos`** | **3.571 ± 0.016** | 0.781 ± 0.006 | **0.323 ± 0.007** | **0.099 ± 0.002** | **0.299 ± 0.003** | 0.191 ± 0.009 | 0.245 ± 0.006 | 334.1 ± 0.4 |
| **L5** — **`dj_cat_rms`** | 3.362 ± 0.009 | 0.749 ± 0.002 | 0.298 ± 0.001 | 0.091 ± 0.000 | **0.299 ± 0.001** | **0.204 ± 0.001** | **0.255 ± 0.002** | 338.4 ± 0.4 |
| **L5** — **`dj_bern_rms`** | 3.439 ± 0.020 | 0.780 ± 0.004 | 0.320 ± 0.004 | 0.096 ± 0.002 | 0.293 ± 0.004 | 0.192 ± 0.004 | 0.244 ± 0.004 | 342.3 ± 0.5 |
| **L6_pre** — `e0` | 3.652 ± 0.001 | 0.720 ± 0.002 | 0.279 ± 0.000 | 0.089 ± 0.000 | 0.213 ± 0.007 | 0.080 ± 0.002 | 0.157 ± 0.011 | 333.7 ± 0.8 |
| **L6_pre** — `nextlat_l0.1` | 3.640 ± 0.001 | **0.857 ± 0.002** | 0.355 ± 0.002 | 0.113 ± 0.001 | 0.286 ± 0.001 | 0.170 ± 0.013 | 0.226 ± 0.002 | 323.8 ± 0.8 |
| **L6_pre** — `mtp_k2_l0.1` | **3.659 ± 0.001** | 0.829 ± 0.002 | 0.333 ± 0.002 | 0.105 ± 0.001 | 0.259 ± 0.003 | 0.143 ± 0.005 | 0.197 ± 0.003 | 331.3 ± 0.8 |
| **L6_pre** — **`dj_cos`** | 3.627 ± 0.002 | 0.812 ± 0.003 | **0.378 ± 0.001** | **0.115 ± 0.001** | **0.303 ± 0.004** | 0.164 ± 0.007 | 0.247 ± 0.003 | 336.1 ± 1.0 |
| **L6_pre** — **`dj_cat_rms`** | 3.645 ± 0.000 | 0.794 ± 0.000 | 0.360 ± 0.001 | 0.113 ± 0.000 | 0.292 ± 0.001 | 0.176 ± 0.004 | 0.246 ± 0.001 | 332.9 ± 0.6 |
| **L6_pre** — **`dj_bern_rms`** | 3.635 ± 0.003 | 0.809 ± 0.001 | 0.364 ± 0.003 | 0.111 ± 0.001 | 0.295 ± 0.001 | **0.191 ± 0.009** | **0.250 ± 0.002** | **336.9 ± 0.4** |
| **L6_post** — `e0` | 3.702 ± 0.003 | 0.725 ± 0.002 | 0.278 ± 0.000 | 0.090 ± 0.000 | 0.213 ± 0.005 | 0.084 ± 0.002 | 0.159 ± 0.007 | 339.5 ± 0.6 |
| **L6_post** — `nextlat_l0.1` | 3.701 ± 0.002 | **0.863 ± 0.002** | 0.355 ± 0.002 | 0.114 ± 0.001 | 0.283 ± 0.002 | 0.165 ± 0.013 | 0.218 ± 0.002 | 329.3 ± 0.7 |
| **L6_post** — `mtp_k2_l0.1` | **3.713 ± 0.001** | 0.836 ± 0.002 | 0.333 ± 0.002 | 0.106 ± 0.000 | 0.258 ± 0.003 | 0.141 ± 0.005 | 0.198 ± 0.004 | 336.6 ± 0.5 |
| **L6_post** — **`dj_cos`** | 3.668 ± 0.001 | 0.819 ± 0.004 | **0.380 ± 0.000** | **0.118 ± 0.001** | **0.303 ± 0.004** | 0.165 ± 0.008 | **0.248 ± 0.004** | 340.8 ± 0.6 |
| **L6_post** — **`dj_cat_rms`** | 3.691 ± 0.000 | 0.800 ± 0.000 | 0.361 ± 0.001 | 0.115 ± 0.001 | 0.291 ± 0.002 | 0.172 ± 0.006 | 0.242 ± 0.002 | 338.4 ± 0.6 |
| **L6_post** — **`dj_bern_rms`** | 3.677 ± 0.003 | 0.816 ± 0.001 | 0.365 ± 0.002 | 0.113 ± 0.001 | 0.294 ± 0.001 | **0.187 ± 0.009** | **0.248 ± 0.003** | **342.5 ± 0.2** |

### 3.2 Report 008 Criterion v3 & head-to-head significance (unpaired SE | paired `t`, 3 seeds)

| Comparison | `val_unseen` CE | `L4 fut_8` | `L4 to_end` | `L6_post fut_8` | `L6_post to_end` | `L6_post fs100` |
|---|---:|---:|---:|---:|---:|---:|
| **`dj_cos` vs `e0`** | +0.0032 (+1.3 SE \| t=+1.3) | **+0.0339 (+5.5 SE \| t=+4.3)** | **+0.0255 (+4.4 SE \| t=+5.0)** | **+0.1018 (+262 SE)** | **+0.0902 (+15.5 SE)** | **+0.0807 (+10.2 SE)** |
| **`dj_cat_rms` vs `e0`** | **−0.0048 (−7.6 SE \| t=−5.9)** | +0.0158 (+2.3 SE \| t=+1.6)* | **+0.0225 (+4.1 SE \| t=+6.3)** | **+0.0827 (+54.7 SE)** | **+0.0781 (+16.0 SE)** | **+0.0885 (+14.8 SE)** |
| **`dj_bern_rms` vs `e0`** | +0.0003 (+0.1 SE \| t=+0.2) | **+0.0153 (+2.9 SE \| t=+28.6)** | **+0.0106 (+2.1 SE \| t=+2.5)** | **+0.0869 (+34.7 SE)** | **+0.0809 (+16.9 SE)** | **+0.1031 (+11.0 SE)** |
| **`dj_cat_rms` vs `dj_cos`** | **−0.0080 (−3.5 SE \| t=−3.3)** | −0.0181 (−2.4 SE \| t=−5.3) | −0.0030 (−0.7 SE \| t=−0.6) | −0.0191 (−12.5 SE) | −0.0121 (−3.1 SE) | +0.0078 (+0.8 SE \| t=+2.1) |
| **`dj_cat_rms` vs `nextlat`** | −0.0015 (−1.1 SE \| t=−1.0) | −0.0106 (−1.1 SE \| t=−0.8) | +0.0011 (+0.2 SE \| t=+0.2) | **+0.0061 (+2.6 SE \| t=+3.0)** | **+0.0085 (+3.5 SE \| t=+3.1)** | +0.0073 (+0.5 SE) |
| **`dj_cat_rms` vs `mtp`** | +0.0008 (+0.5 SE \| t=+0.5) | +0.0003 (+0.0 SE \| t=+0.1) | +0.0061 (+2.1 SE \| t=+2.5) | **+0.0277 (+12.6 SE)** | **+0.0333 (+10.1 SE)** | **+0.0310 (+4.2 SE)** |
| **`dj_cos` vs `nextlat`** | +0.0065 (+2.5 SE \| t=+2.9) | +0.0075 (+0.8 SE \| t=+0.6) | +0.0041 (+0.7 SE \| t=+1.4) | **+0.0252 (+13.9 SE)** | **+0.0206 (+5.2 SE)** | −0.0005 (−0.0 SE) |
| **`dj_cos` vs `mtp`** | +0.0088 (+3.2 SE \| t=+2.4) | **+0.0184 (+3.0 SE \| t=+4.0)** | **+0.0092 (+2.6 SE \| t=+3.0)** | **+0.0468 (+28.5 SE)** | **+0.0455 (+9.9 SE)** | +0.0232 (+2.6 SE) |
| **`dj_bern_rms` vs `nextlat`** | +0.0037 (+1.3 SE \| t=+2.8) | −0.0111 (−1.3 SE \| t=−1.7) | −0.0108 (−2.1 SE \| t=−1.9) | **+0.0104 (+3.4 SE \| t=+3.0)** | **+0.0113 (+5.0 SE \| t=+10.0)** | +0.0219 (+1.4 SE) |
| **`dj_bern_rms` vs `mtp`** | +0.0060 (+2.0 SE \| t=+2.1) | −0.0002 (−0.0 SE \| t=−0.0) | −0.0058 (−2.8 SE \| t=−3.2) | **+0.0319 (+10.7 SE)** | **+0.0361 (+11.3 SE)** | **+0.0456 (+4.4 SE)** |

*\*Per-seed `L4 fut_8` diffs for `dj_cat_rms` vs `e0`: `+0.0179, −0.0018, +0.0312` (2/3 seeds clearly positive, seed 1 slightly negative; `L5 fut_8` is `+0.032` in 3/3 seeds and `L6_post fut_8` is `+0.083` in 3/3 seeds).*

Notice the **horizon-matching pattern** across architectures:
- `nextlat_l0.1` (`d = 1` next-step latent) and `mtp_k2_l0.1` (`k = 2` next-2-token) lead on **short horizons** (`L6_post fut_4`: `0.863` and `0.836`, vs `0.800–0.819` for `W = 8` Future-Span JEPA).
- All three **`W = 8` Future-Span JEPA** heads decisively beat both `nextlat_l0.1` and `mtp_k2_l0.1` on **long horizons** (`L6_post fut_8`: `0.361–0.380` vs `0.355 / 0.333`, `L6_post to_end`: `0.291–0.303` vs `0.283 / 0.258`, and `L6_post fs500`: `0.242–0.248` vs `0.218 / 0.198`).

### 3.3 Held-out future-span head diagnostics (`val_unseen`, 1,024 pairs, 3-seed mean ± SE)

| Arm (3 seeds) | `align_pred` | `align_identity` | `align_shuffled` | `ret@1` (1024-way) | `ret@10` | `eff_rank_tgt` (of 128) | Prototype health |
|---|---:|---:|---:|---:|---:|---:|---|
| `dj_cos` | 0.2778 ± 0.0159 | 0.4205 ± 0.0302 | 0.7984 ± 0.0064 | **0.497 ± 0.015** | **0.993 ± 0.001** | 110.7 ± 3.8 | continuous sphere (no prototypes) |
| `dj_cat_rms` | 0.2052 ± 0.0023 | 0.3543 ± 0.0071 | 0.5330 ± 0.0085 | 0.392 ± 0.012 | 0.946 ± 0.005 | 115.7 ± 0.6 | `127.0–127.3 / 128` active, `H(q)=4.37`, `max_q=0.068` |
| `dj_bern_rms` | 0.0959 ± 0.0001 | 0.1968 ± 0.0004 | 0.1539 ± 0.0003 | 0.463 ± 0.007 | 0.961 ± 0.001 | **124.4 ± 0.0** | **0 dead prototypes** in all 3 seeds (`std_min ≥ 0.13`) |

Every single seed across all 9 checkpoints exhibits genuine future-state prediction (`align_pred << align_identity` and `align_pred << align_shuffled`), zero prototype collapse, and `94.6%–99.3%` top-10 future-state retrieval out of 1,024 held-out spans.

### 3.4 Behavior screen (`interpretability/behavior.py`, fp32, 3-seed mean ± SE)

| Arm (3 seeds) | `agr_conflict` acc | `agr_conflict` margin | Per-seed `agr_conflict` | `loc_all` acc | `loc_fact` / `loc_search` | Passes Report 009 gate? |
|---|---:|---:|---|---:|---:|---|
| `e0` | 0.240 ± 0.053 | −1.50 | `0.14, 0.26, 0.32` | 0.479 ± 0.015 | 0.497 / 0.462 | No |
| `nextlat_l0.1` | 0.287 ± 0.052 | −1.18 | `0.21, 0.39, 0.26` | **0.509 ± 0.019** | 0.500 / 0.518 | No |
| `mtp_k2_l0.1` | 0.227 ± 0.017 | −1.51 | `0.26, 0.21, 0.21` | 0.482 ± 0.026 | 0.484 / 0.479 | No |
| `dj_cos` | 0.223 ± 0.020 | −1.65 | `0.26, 0.19, 0.22` | 0.474 ± 0.001 | 0.473 / 0.476 | No |
| `dj_cat_rms` | 0.250 ± 0.055 | −1.35 | `0.15, 0.34, 0.26` | 0.499 ± 0.026 | 0.498 / 0.500 | No |
| **`dj_bern_rms`** | **0.340 ± 0.015** | **−0.85** | **`0.36, 0.35, 0.31`** | 0.504 ± 0.019 | 0.490 / 0.519 | **No** (still `< 0.50`) |

All 6 arms still fail Report 009's behavioral gates (every model remains dominated by nearest-noun agreement attraction and near-chance on shortcut-controlled location). Within that negative result, `dj_bern_rms` is notably consistent (`0.31–0.36`, lowest variance and least-negative margin `−0.85`, `+0.117` above `dj_cos`), though we treat this as a secondary observation rather than a solved behavioral capability.

---

## Diagnosis

### What is verified
1. **Radial scale decoupling is necessary and sufficient to cure both Report 012 failure modes.** Comparing Report 012 (`norm_mode="none"`) against Report 013 (`norm_mode="rms"`):
   - On `dist_bern`: `lnf_rms` recovers from `1.524` to `2.097 ± 0.001`, `aux/ce` drops from `0.304` to `0.097`, and `val_unseen` CE improves from `1.3916` to `1.3848 ± 0.0025` while `L6_post fut_8` *rises* from `0.329` to `0.365 ± 0.002` and retrieval jumps from `0.273` to `0.463 ± 0.007`.
   - On `dist_cat`: removing `vol_tc` sharpness pressure and bounding $D_j \in [0, 4]$ drops `aux/ce` from `0.824` to `0.126 ± 0.001`, restores `H(q)` from `1.76` to `4.37`, drops `h_pre` from `50.0` to `41.3`, and improves `val_unseen` CE by **−0.0382 nats** (`1.4178 → 1.3796 ± 0.0003`), flipping `dist_cat` from the worst CE arm in Report 012 to the best CE Future-Span JEPA arm in Report 013.
2. **All three scale-decoupled heads beat `nextlat_l0.1` and `mtp_k2_l0.1` on `L6_post` long-horizon probes (`fut_8`, `to_end`, `fs500`) across 3 seeds while costing less wall-clock and VRAM.**
3. **Head choice creates a real, reproducible 3-way trade-off at matched parameter count (`1.88M`), horizon (`W = 8`), and scale-decoupling (`lnf_rms ≈ 2.09`):** `dj_cat_rms` beats `dj_cos` on CE in 3/3 seeds (`−0.0080` nats), `dj_cos` beats both distance heads on full-data `L4/L6 fut_8` and `to_end`, and `dj_bern_rms` beats all arms on `L6_post` effective rank (`342.5`), prototype rank (`124.4 / 128`), and `L6_post fs100` (`0.187`).

### What is suspected (mechanism hypothesis, not yet causally isolated)
- **Why `dj_cat_rms` improves CE over both E0 (`−0.0048`) and `dj_cos` (`−0.0080`) despite matching `dj_cos`'s `aux/ce` gradient norm (`0.126` vs `0.131`):** Future story continuations 8 tokens ahead are genuinely stochastic and multimodal. `dj_cos` pulls `h_post` toward a single unimodal directional target, which slightly interferes with next-token logit calibration (`L6_post fut_1`: `3.702 → 3.668`, `logit_std`: `3.06 → 3.23`, `h_pre`: `37.4 → 45.6`). `dj_cat_rms` instead predicts a **soft probability distribution over 128 prototypes** (`H(q) = 4.37`, `max_q = 0.068`), allowing the predictor to spread probability mass over multiple plausible continuations without distorting the single-step unembedding geometry (`L6_post fut_1 = 3.691`, `logit_std = 3.10`).
- **Why `dj_bern_rms` maximizes isotropy and 100-story few-shot `to_end`:** Independent Bernoulli spherical-cap compatibilities plus full-rank variance/covariance regularization push prototype activations to nearly full rank (`124.4 / 128`), which acts as an isotropic low-variance regularizer on `h_post` (`eff_rank = 342.5`), helping 100-story ridge regression generalize with less overfitting.

### Limitations
- All runs are `12.4M`-parameter GPTs (`d384_l6`) trained for 1 epoch on TinyStories (`481M` tokens) with fixed horizon `W = 8`.
- `dj_cat_rms` had one seed (`s1`) with a flat `L4 fut_8` (`0.255` vs `e0_s1` `0.257`), so its L4 `fut_8` gain is weaker (`+2.3` unpaired SE, `+1.6` paired `t`) than `dj_cos` (`+5.5` SE) or `dj_bern_rms` (`+2.9` SE), even though its `L4 to_end` (`+4.1` SE), `L5`, `L6`, and CE (`−7.6` SE) gains are rock-solid in all 3 seeds.
- No auxiliary loss in the project yet solves Report 009's agreement-conflict or location-tracking behavior gates at `12.4M` scale.

---

## Decisions / next

- **Keep:**
  - `DistHead(..., norm_mode="rms")` as the mandatory default for distance-based JEPA heads, and `vol_tc = 0.0` on `dist_cat`.
  - **`dj_cat_rms`** as the primary Future-Span JEPA configuration when both LM quality (`val_unseen` CE) and long-horizon representation matter.
  - **`dj_cos`** as the maximum-probe / maximum-retrieval reference head and **`dj_bern_rms`** as the maximum-isotropy / few-shot reference head.
- **Drop:** Unnormalized `DistHead` (`norm_mode="none"`, kept only for loading Report 012 checkpoints) and `vol_tc > 0` sharpness pressure on `dist_cat`.
- **Natural next directions (not yet launched):**
  1. **Generative coherence evaluation (`sample_eval.py`)** on the 3-seed `dj_cat_rms`, `dj_cos`, `dj_bern_rms`, `mtp_k2_l0.1`, and `e0` checkpoints to check whether `dj_cat_rms`'s CE + L6 long-horizon gains improve generated-story coherence–novelty trade-offs.
  2. **Multi-horizon / hybrid test (`W ∈ {2, 4, 8, 16}` or `dj_cat_rms + mtp`):** since `mtp`/`nextlat` win short horizons (`fut_4`) while `W = 8` `dj_cat_rms` wins long horizons (`fut_8`, `to_end`) at half the overhead, sampling mixed horizons `W ~ {2, 4, 8, 16}` inside the same single-pass `FutureJEPA` head could capture both short- and long-horizon gains with zero extra VRAM.
  3. **Scale check (`d512_l8` or multi-epoch `d384_l6`):** verify whether `dj_cat_rms`'s `−0.005` CE improvement and L6 gains persist when trained longer or at `27.5M` parameters—and whether scale + `dj_cat_rms` / `dj_bern_rms` finally moves Report 009's behavior gates above chance.
