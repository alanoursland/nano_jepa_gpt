# 012 — Position-0 EOT diagnosis and dense future-span Distance-JEPA

- **Date:** 2026-11-28
- **Commit:** `f0d2892` (dirty working tree; uncommitted scripts and tests listed below)
- **Code:** `diag_012.py`, `check_pos0_eot.py`, `distjepa.py`, `train.py` (`--aux distjepa`), `run_012_pilots.py`, `eval_012.py`, `diag_scale_012.py`, `tests/test_distjepa.py`
- **Data archive:** `reports/012-data/` (`existing_diag.json`, `pos0_eot_check.json`, `pilots_summary.json`, `e0plus_s0.json`, `dj_bern_s0.json`, `dj_cos_s0.json`, `dj_cat_s0.json`, `eval_full_s0.json`, `scale_diag_012.json`)
- **Environment:** Python 3.11.7, PyTorch 2.3.0+cu118, NumPy 1.26.4, RTX 3080 Ti (12 GB VRAM), TinyStories BPE-4096 (`val_unseen` = 3,271,338 tokens / 15,389 closing-EOT transitions)
- **Supersedes / updates:**
  - **Overturns [report 010](010-llm-jepa-summary-story-data.md)'s interpretation of combined-VC probe cost and paired-arm CE.**
  - **Supersedes [report 011](011-vc-strength-and-stopping-plan.md) before launch** (011's VC strength/hinge sweep was designed to diagnose a probe drop that is actually a `tok[0] == EOT` mode-switch confound).
  - **Closes open controls from [report 008](008-e1-design-jepa-and-representation.md) and [report 009](009-behavior-screen.md)** (compute-matched E0+, post-`ln_f` L6 verification, few-shot probes, and 3-seed behavior screen).

## Reproduce

```bash
# Phase 1: zero-training diagnostics on existing 007/010 checkpoints
python -m diag_012
python -m check_pos0_eot

# Unit tests (existing 75 + 8 new Distance-JEPA tests)
python -m pytest -q

# Phase 2: compute-matched E0+ (1.37 epochs) and 300-step Future-Span JEPA pilots
python -m train --name e0plus_s0 --epochs 1.37 --seed 0 --run-dir 012
python -m run_012_pilots

# Phase 3: full-epoch seed-0 Future-Span JEPA runs (distance Bernoulli, cosine control, distance categorical)
python -m train --name dj_bern_s0 --aux distjepa --dj-head dist_bern --dj-proto 128 --dj-horizon 8 --dj-per-seq 16 --dj-tau 0.05 --dj-beta 1.9 --lam 1.0 --vol-var 0.02 --vol-tc 0.02 --seed 0 --run-dir 012
python -m train --name dj_cos_s0  --aux distjepa --dj-head cosine    --dj-proto 128 --dj-horizon 8 --dj-per-seq 16 --lam 0.5 --vol-var 0.02 --vol-tc 0.02 --seed 0 --run-dir 012
python -m train --name dj_cat_s0  --aux distjepa --dj-head dist_cat  --dj-proto 128 --dj-horizon 8 --dj-per-seq 16 --dj-tau 0.05 --lam 0.5 --vol-var 0.5 --vol-tc 0.1 --seed 0 --run-dir 012

# Phase 4: unified evaluation and scale/gradient diagnostic
python -m eval_012 --models 007:d384_l6 e0plus_s0 010:nextlat_l0.1_s0 010:mtp_k2_l0.1_s0 dj_bern_s0 dj_cos_s0 dj_cat_s0 --out eval_full_s0
python -m diag_scale_012
```

---

## Summary of findings

1. **Report 010's combined-VC probe cost is a `tok[0] == EOT` mode-switch bug (established causally, 3 seeds).** `llmjepa.py` always places `EOT` at token position 0 in JEPA views, whereas packed 512-token CE windows almost never do (~0.5%). Combined VC (`vol_w0.01`) learned to switch regimes whenever `tok[0] == EOT`, degrading unpacked-story `val_unseen` CE by **+0.139 nats/tok in every seed** (`1.5187` vs `e0paired` `1.3759`). Prepending **one** non-EOT token before `EOT` instantly restores story CE in all 3 seeds (`1.5187 -> 1.3824`), and placing `EOT` at position 16 restores `vol_w0.01_s0_full`'s L4 and L6 probes (`L4 fut_8`: `0.222 -> 0.247`; `L6 to_end`: `0.185 -> 0.196`). Report 011 is therefore superseded before launch.
2. **Report 010's paired-arm `+0.035` CE gap is 100% closing-`EOT` CE (established, 3 seeds).** On actual story tokens of `val_unseen`, `e0paired` (`1.3877` mean) equals `e0` (`1.3882`), and `llmjepa_l1` (`1.3822` mean) is lower than `e0paired` by `0.0055` nats (ahead on 2 of 3 seeds). The entire `+0.035` all-token gap comes from the 0.47% closing-`EOT` tokens (`8.10` vs `0.58` nats).
3. **Report 008's NextLat representation gains are not a compute artifact and survive post-`ln_f` (established).** Compute-matched `e0plus_s0` (`1.37` epochs, `1,676.3 s` vs NextLat's `1,666.9 s`) lowers `val_unseen` CE to `1.3573` (`-0.028` vs E0), yet gives **zero gain** on L4/L5/L6 probes, few-shot `to_end`, or behavior. Across all 3 seeds, NextLat's `-0.012` L6 `fut_1` dip disappears post-`ln_f` (`3.701` vs E0 `3.702`), while L6-post `fut_8` (`0.355` vs `0.278`), `to_end` (`0.283` vs `0.213`), and 100-story few-shot `to_end` (`0.165` vs `0.084` E0 / `0.141` MTP) hold cleanly.
4. **Dense single-pass Future-Span JEPA gives larger probe gains than NextLat and MTP at a fraction of the compute (exploratory, 1 seed).** Predicting same-story `(h_t, h_{t+8})` post-`ln_f` with $N = 1,024 \gg K = 128$ full-rank VC adds only **+2.7%–4.0% wall-clock** (`1,294–1,310 s` vs `d384_l6` `1,259.7 s`; `+0.04 GB` VRAM), versus `+21.8%` for MTP, `+32.3%` for NextLat, and `+129%` for LLM-JEPA:
   - **`dj_cos_s0`** (parameter-matched cosine control): `val_unseen` CE `1.3869` (`+0.0013` vs E0), `L4 fut_8 = 0.291` (`+0.041` vs E0, `+0.026` vs NextLat), `L6_post fut_8 = 0.380` (`+0.102` vs E0, `+0.024` vs NextLat), `L6_post to_end = 0.297`, `fs100 = 0.159`, held-out future retrieval `0.511` (`top-10 = 0.992`).
   - **`dj_bern_s0`** (singularity-free Bernoulli distance head): `val_unseen` CE `1.3916` (`+0.0060`), `L4 fut_8 = 0.279`, `L6_post fut_8 = 0.329`, `L6_post to_end = 0.279`, `fs100 = 0.175` (highest few-shot `to_end` of every CE-preserving model), highest backbone effective rank (`343.0`), and `123.4 / 128` active prototype rank with zero dead prototypes.
   - **`dj_cat_s0`** (categorical distance head + simplex InfoMax): highest probes of all models (`L6_post fut_8 = 0.451`, `fut_16 = 0.177`, `to_end = 0.339`, `fs100 = 0.196`), but exceeded the `0.02` CE budget (`val_unseen = 1.4178`, `+0.0322`).
5. **Scale and gradient diagnostics explain all three heads via radial-scale coupling ("Error Juicing").** `dj_cat_s0` shrank target entropy (`H(q) = 1.76`) by inflating backbone norm (`h_pre: 37.0 -> 50.0`), driving its `aux/ce` gradient ratio to `0.824` (6.3× `dj_cos_s0`'s `0.131`). Conversely, `dj_bern_s0` *compressed* `ln_f` scale (`lnf_rms: 2.081 -> 1.524`, `h_post: 39.9 -> 29.8`, `logit_std: 3.06 -> 2.99`), anti-juicing CE while fighting its optimal logit scale. Unit-sphere normalization kept `dj_cos_s0` scale-invariant (`lnf_rms = 2.095`, `aux/ce = 0.131`), motivating RMS-normalized distance inputs for the next distance-head test.

---

## Part 1 — Causal resolution of Report 010 anomalies

### 1.1 Decomposed `val_unseen` CE: paired-arm CE gap and unpacked-story anomaly

Every checkpoint from Reports 007 and 010 was evaluated on two `val_unseen` protocols (`diag_012.py`, saved in `reports/012-data/existing_diag.json`):
1. **Packed `val_unseen`** (`T = 512`, stride `256`, 3,271,338 targets): exact `train.py` eval protocol, decomposed into **story tokens** (3,255,949), **closing `EOT` targets** (15,389 = 0.47%), and **first story token after `EOT`** (15,389).
2. **Unpacked single stories** (first 2,000 unseen val stories formatted as `[EOT] + story + [EOT]`, 393,739 story tokens): the exact input protocol used by `probes.py`, `sample_eval.py`, `interpretability/behavior.py`, and `llmjepa_contrast.py`.

| Arm (3-seed mean unless noted) | Packed all CE | Packed story CE | Packed closing-`EOT` CE | Unpacked `[EOT]+story` story CE | Per-seed unpacked story CE |
|---|---:|---:|---:|---:|---|
| `e0` (s0–2) | 1.3845 | 1.3882 | 0.584 | 1.3773 | `1.3799, 1.3768, 1.3753` |
| `e0paired` (s0–2) | 1.4193 | 1.3877 | 8.101 | 1.3759 | `1.3795, 1.3683, 1.3800` |
| `llmjepa_l1` (s0–2) | 1.4146 | **1.3822** | 8.275 | **1.3708** | `1.3679, 1.3715, 1.3730` |
| `llmjepa_sg` (s0–2) | 1.4160 | 1.3848 | 8.008 | 1.3867 | `1.3817, 1.4026, 1.3758` |
| **`vol_w0.01` (s0–2)** | 1.4268 | 1.3945 | 8.260 | **1.5187** | **`1.5184, 1.5172, 1.5204`** |
| `vol_tc0.01` (s0–2) | 1.4228 | 1.3912 | 8.112 | 1.3837 | `1.3831, 1.3879, 1.3799` |
| `vol_var0.01` (s0) | 1.4291 | 1.3968 | 8.246 | 1.3862 | `1.3862` |

Two conclusions follow immediately:
- **The `+0.035` paired-arm CE jump is 100% closing-`EOT`.** In `paired.py`, summaries and stories are joined by newline and `EOT` appears at the end of the summary–story pair rather than between stories, so paired models assign `8.0–8.5` nats to a standalone story-ending `EOT` (`0.0047 × (8.10 - 0.58) = +0.0353` nats). On actual story tokens, `e0paired` (`1.3877` mean) matches `e0` (`1.3882`), and `llmjepa_l1` (`1.3822` mean; per-seed `1.3808 / 1.3826 / 1.3831` vs `e0paired` `1.3906 / 1.3799 / 1.3927`) averages `−0.0055` nats below `e0paired` (lower on 2 of 3 seeds on both packed and unpacked story tokens).
- **Combined VC (`vol_w0.01`) suffers a massive `+0.139` nats/tok story-CE degradation in all 3 seeds whenever stories are fed unpacked (`[EOT] + story`), even though on packed windows its story CE is only `+0.007` above `e0paired`.** Neither `vol_tc0.01` nor `vol_var0.01` shows this jump (`1.3837`, `1.3862`).

### 1.2 Causal proof of the `tok[0] == EOT` mode-switch

In `llmjepa.py`, every JEPA view is constructed as `[EOT] + text + [EOT]` (so position 0 is `EOT` on 100% of JEPA forward passes), whereas random 512-token packed CE windows start with `EOT` only ~0.5% of the time. Because `vol_w0.01` applies strong variance+decorrelation pressure on the JEPA pass while CE does not, we hypothesized that `vol_w0.01` learned to use **`tok[0] == EOT`** as a binary switch into a JEPA+VC representation regime — which `probes.py` inadvertently triggered on 100% of probe stories.

`check_pos0_eot.py` (`reports/012-data/pos0_eot_check.json`) tested this causally on 2,000 unseen val stories (393,371 story tokens) by prepending either **0**, **1**, or **16** non-EOT tokens (a fixed short sentence prefix from `tune`) immediately before `[EOT] + story`, and re-running the L4 and L6 `fut_8` and `to_end` probes (same `probes.py` protocol, shifting the story by 16 tokens so `EOT` sits at position 16 instead of position 0):

| Checkpoint | `pos0_eot` story CE | `pos1_eot` story CE | `pos16_eot` story CE | Δ (`pos1 - pos0`) |
|---|---:|---:|---:|---:|
| `e0_s0` | 1.3801 | 1.3794 | 1.3835 | −0.0007 |
| `e0paired_s0` | 1.3796 | 1.3786 | 1.3796 | −0.0010 |
| `e0paired_s1` | 1.3685 | 1.3682 | 1.3656 | −0.0003 |
| `e0paired_s2` | 1.3802 | 1.3795 | 1.3793 | −0.0007 |
| `llmjepa_l1_s0` | 1.3681 | 1.3667 | 1.3671 | −0.0014 |
| **`vol_w0.01_s0_full`** | **1.5187** | **1.3798** | **1.3801** | **−0.1389** |
| **`vol_w0.01_s1_full`** | **1.5175** | **1.3847** | **1.3831** | **−0.1328** |
| **`vol_w0.01_s2_full`** | **1.5207** | **1.3826** | **1.3799** | **−0.1381** |
| `vol_tc0.01_s0_full` | 1.3833 | 1.3767 | 1.3762 | −0.0066 |
| `vol_var0.01_s0_full` | 1.3864 | 1.3848 | 1.3835 | −0.0016 |

Prepending a **single non-EOT token** eliminates the entire `+0.139` nats/tok CE penalty in all 3 seeds of `vol_w0.01` (and does so across all story positions: `pos 11–50` drops `1.545 -> 1.380`; `pos 51+` drops `1.544 -> 1.408`), while leaving every control model unchanged within `0.001` nats.

Moving `EOT` from position 0 to position 16 simultaneously restores `vol_w0.01_s0_full`'s probes (position-only `to_end` $R^2 = 0.4238$):

| Checkpoint (seed 0) | Protocol | L4 `fut_8` | L4 `to_end` − pos | L6 `fut_8` | L6 `to_end` − pos |
|---|---|---:|---:|---:|---:|
| `e0paired_s0` | `pos0_eot` | 0.245 | 0.270 | 0.286 | 0.201 |
| `e0paired_s0` | `pos16_eot` | 0.244 | 0.273 | 0.284 | 0.201 |
| `llmjepa_l1_s0` | `pos0_eot` | 0.251 | 0.274 | 0.284 | 0.195 |
| `llmjepa_l1_s0` | `pos16_eot` | 0.250 | 0.274 | 0.282 | 0.197 |
| **`vol_w0.01_s0_full`** | **`pos0_eot`** | **0.222** | **0.250** | **0.257** | **0.185** |
| **`vol_w0.01_s0_full`** | **`pos16_eot`** | **0.247** | **0.265** | **0.275** | **0.196** |

In `pos16_eot`, `vol_w0.01_s0_full` recovers `+0.025` on L4 `fut_8` (matching `e0paired` `0.244` and within `0.003` of `llmjepa_l1` `0.250`), `+0.015` on L4 `to_end`, `+0.018` on L6 `fut_8`, and `+0.011` on L6 `to_end` (matching `llmjepa_l1` `0.197`).

**Why Report 011 is superseded:** Report 011 proposed sweeping combined-VC weights (`0.001`, `0.0001`) and stopping hinges while keeping `llmjepa.py`'s exact view format (`EOT` at position 0) and closing-`EOT` readout. Because the probe drop Report 011 was designed to diagnose is primarily a `tok[0] == EOT` input-format mode-switch (and not a clean test of VC strength on representations), Report 011 was not launched.

### 1.3 Decorrelation-only (`vol_tc`) L4 `to_end` drop is a depth shift

Checking `reports/010-data/probes_v2_vol_tc_full_s{0,1,2}.json` against `probes_v2_paired_s{0,1,2}.json` (`to_end` over position, $R^2_{\text{pos}} = 0.4227$):

| Arm (3 seeds: s0 / s1 / s2) | L4 `to_end` − pos | L5 `to_end` − pos | L6 `to_end` − pos |
|---|---:|---:|---:|
| `llmjepa_l1` | 0.277 (`0.275 / 0.280 / 0.277`) | 0.271 (`0.268 / 0.271 / 0.273`) | 0.198 (`0.196 / 0.191 / 0.207`) |
| `vol_tc0.01` | 0.260 (`0.259 / 0.254 / 0.266`) | 0.266 (`0.271 / 0.264 / 0.264`) | 0.204 (`0.206 / 0.202 / 0.203`) |
| Δ (`vol_tc − llmjepa_l1`) | −0.017 | −0.005 | +0.006 |

Decorrelation-only shifted story-progress information slightly later in the stack (from L4 toward L6) rather than destroying it.

---

## Part 2 — Open controls on Reports 008 and 009

### 2.1 Compute-matched E0+ (`e0plus_s0`)

NextLat (`runs/010/nextlat_l0.1_s0.json`) took `1,666.9 s` (`6.16 GB` peak VRAM) for 1 epoch vs `1,259.7 s` (`4.63 GB`) for `d384_l6`. To test whether NextLat's probe gains are simply extra compute, we trained `e0plus_s0` (`--epochs 1.37 --seed 0`, 20,109 steps, `658.9M` tokens): `train_s = 1,676.3 s` (within 0.6% of NextLat), `peak_gb = 4.588 GB`, `val_unseen` CE = **`1.3573`** (`-0.0283` vs `d384_l6`, `-0.0260` vs NextLat).

Despite the large CE improvement, `e0plus_s0` produced **no representation or behavior gain** (`eval_full_s0.json`):
- `L4 fut_8`: `0.241` (vs `d384_l6` `0.251`, NextLat `0.265`)
- `L4 to_end` − pos: `0.271` (vs `d384_l6` `0.273`, NextLat `0.289`)
- `L6_post fut_8`: `0.274` (vs `d384_l6` `0.278`, NextLat `0.356`)
- `L6_post to_end` − pos: `0.212` (vs `d384_l6` `0.206`, NextLat `0.283`)
- `L6_post fs100`: `0.089` (vs `d384_l6` `0.085`, NextLat `0.142`)
- `agr_conflict`: `0.110` (vs `d384_l6` `0.140`, NextLat `0.240`)

Extra CE compute improves next-token likelihood (`L6_post fut_1`: `3.698 -> 3.715`; `val_unseen` CE `1.3856 -> 1.3573`) without adding longer-horizon linear structure to the residual stream.

### 2.2 Post-`ln_f` verification and few-shot frozen probes (3 seeds)

Report 008 noted a small `L6 fut_1` decrease (`−0.012`) for NextLat pre-`ln_f`. Evaluating all 3 seeds of `e0`, `nextlat_l0.1`, and `mtp_k2_l0.1` at `L4`, `L5`, `L6_pre_lnf`, and `L6_post_lnf` (`existing_diag.json`, $R^2_{\text{pos}} = 0.4227$):

| Arm (3-seed mean) | Layer | `fut_1` | `fut_4` | `fut_8` | `fut_16` | `to_end` − pos | `fs100` (`to_end` 100 stories) | `fs500` (`to_end` 500 stories) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `e0` (s0–2) | L4 | 3.090 | 0.679 | 0.250 | 0.074 | 0.266 | 0.133 | 0.201 |
| `nextlat_l0.1` (s0–2) | L4 | 3.084 | 0.730 | 0.277 | 0.084 | 0.287 | 0.181 | 0.221 |
| `mtp_k2_l0.1` (s0–2) | L4 | 3.076 | 0.712 | 0.266 | 0.081 | 0.282 | 0.173 | 0.230 |
| `e0` (s0–2) | `L6_pre_lnf` | 3.652 | 0.720 | 0.279 | 0.089 | 0.213 | 0.080 | 0.157 |
| `nextlat_l0.1` (s0–2) | `L6_pre_lnf` | 3.640 | 0.857 | 0.355 | 0.113 | 0.286 | 0.170 | 0.226 |
| `mtp_k2_l0.1` (s0–2) | `L6_pre_lnf` | 3.659 | 0.829 | 0.333 | 0.105 | 0.259 | 0.143 | 0.197 |
| `e0` (s0–2) | `L6_post_lnf` | **3.702** | 0.725 | 0.278 | 0.090 | 0.213 | 0.084 | 0.159 |
| `nextlat_l0.1` (s0–2) | `L6_post_lnf` | **3.701** | **0.863** | **0.355** | **0.114** | **0.283** | **0.165** | **0.218** |
| `mtp_k2_l0.1` (s0–2) | `L6_post_lnf` | 3.713 | 0.836 | 0.333 | 0.106 | 0.258 | 0.141 | 0.198 |

- **NextLat's `L6 fut_1` dip was a pre-`ln_f` norm artifact:** post-`ln_f`, NextLat (`3.701`) ties E0 (`3.702`).
- **Few-shot readout efficiency doubles at `L6_post_lnf`:** with only 100 labeled stories (`fs100`), NextLat (`0.165`, per-seed `0.142 / 0.187 / 0.166`) nearly doubles E0 (`0.084`, per-seed `0.085 / 0.080 / 0.087`) and exceeds MTP (`0.141`, per-seed `0.137 / 0.151 / 0.136`).

### 2.3 Behavior screen across 15 existing checkpoints

Running `interpretability/behavior.py` (fp32, `allow_tf32=False`) across all 3 seeds of `e0`, `nextlat_l0.1`, and `mtp_k2_l0.1`, plus `d512_l8` and seed-0 Report-010 models (`existing_diag.json`):

| Arm | `agr_conflict` acc (per-seed) | `loc_all` acc (per-seed) | Passes shortcut gate? |
|---|---|---|---|
| `d512_l8` (s0) | 0.300 | 0.572 | No (`agr` < 0.50, `loc` < 0.833) |
| `e0` (s0–2) | 0.240 (`0.140, 0.260, 0.320`) | 0.479 (`0.450, 0.490, 0.498`) | No |
| `nextlat_l0.1` (s0–2) | 0.287 (`0.240, 0.230, 0.390`) | 0.509 (`0.473, 0.513, 0.540`) | No |
| `mtp_k2_l0.1` (s0–2) | 0.227 (`0.210, 0.210, 0.260`) | 0.482 (`0.442, 0.532, 0.472`) | No |
| `nextlat_l1` (s0) | 0.290 | 0.482 | No |
| `e0paired_s0` / `llmjepa_l1_s0` | 0.240 / 0.180 | 0.473 / 0.482 | No |
| `vol_w0.01_s0` / `vol_tc0.01_s0` | 0.220 / 0.200 | 0.458 / 0.522 | No |

**Important caveat for Report 009:** `e0_s0` (`0.140`) was a low-seed outlier (`e0_s2` reaches `0.320`, above `d512_l8`'s `0.300`), so single-seed agreement differences below ~0.15 are within seed noise. Across 3 seeds, NextLat averages slightly higher than E0 on both `agr_conflict` (`0.287` vs `0.240`) and `loc_all` (`0.509` vs `0.479`, ahead on every matched seed), but **no 12.4M or 27.5M model passes either shortcut-aware behavior gate**.

---

## Part 3 — First-principles Dense Future-Span Distance-JEPA vs. Matched Cosine-JEPA

### 3.1 Design (`distjepa.py`)

Part 1 and our audit of Report 010 identified four structural flaws in the closing-EOT summary–story LLM-JEPA setup:
1. **Input-format confound:** `[EOT]` at position 0 created a mode-switch under VC.
2. **Closing-EOT readout collision:** CE resets document context at closing `EOT`, directly conflicting with a whole-story semantic summary readout.
3. **Underdetermined VC covariance:** $n = 64$ views in $d = 384$ dimensions gives rank $\le 63$ covariance matrices, where $L_{\text{tc}}$ has a trivial minimum at zero variance.
4. **2.3× training cost:** separate forward passes for paired views more than doubled wall-clock time (`2,890–2,930 s`).

We replaced all four in a single clean architecture (`distjepa.py`, `--aux distjepa`):
- **Single-pass dense sampling:** reuse the CE forward pass's post-`ln_f` hidden states $h \in \mathbb{R}^{B \times T \times d}$ ($B = 64, T = 512, d = 384$). On each step, sample $n_{\text{per\_seq}} = 16$ valid pairs $(h_t, h_{t+W})$ per sequence ($W = 8$, total $N = 1,024$ pairs/step) using a dedicated RNG (`dj_gen`) so CE batches match E0 identically. Any $t$ with `EOT` in $[t+1, t+W]$ is masked out, guaranteeing context and target always come from the same story without ever crossing a boundary or introducing a special prefix.
- **Predictor:** shared SwiGLU MLP `LatentDynamics` ($d \to 1024 \to d$, identical to `nextlat.py`), mapping $h_t \mapsto z_s = P_\psi(h_t)$, predicting $z_t = h_{t+W}$ with stop-gradient on the alignment target (`sg[head(z_t)]`) while volume control acts on `head(z_t)` (flowing gradients into both backbone and prototypes).
- **Exact parameter-matched heads ($K = 128$ prototypes/dims; `1,884,672` total aux parameters in every arm):**
  1. **`dist_bern`** (Oursland Mahalanobis distance, singularity-free radius-shifted energy logistic): $D_j(z) = \|z - \mu_j\|^2 / d$, $u_j(z) = (\beta_j - D_j(z)) / (2\tau)$, $a_j(z) = \sigma(u_j(z)) \in (0,1)$, Bernoulli KL alignment $\operatorname{KL}(\operatorname{sg}[a(z_t)] \,\|\, a(z_s))$ (exact bounded gradient $(q_j - a_j)/(2\tau)$ wrt $D_j(z_s)$, zero singularity at $D_j = 0$), plus compatibility VC (`-mean log Var(a_j)` and off-diagonal squared correlation) on naturally bounded $a \in (0, 1)^{1024 \times 128}$ ($N = 1,024 \gg K = 128$, full-rank).
  2. **`dist_cat`** (categorical mixture responsibilities + simplex InfoMax): $r(z) = \operatorname{softmax}(-D(z)/(2\tau))$, categorical KL alignment, normalized marginal entropy $L_{\text{var}} = (\log K - H(\bar r)) / \log K$ and conditional entropy $L_{\text{tc}} = \frac{1}{N}\sum_i H(r_i) / \log K$.
  3. **`cosine`** (parameter-matched control): `Linear(384, 128, bias=True)` with exact same $K(d+1) = 49,280$ head parameters, alignment $1 - \cos(p_s, \operatorname{sg}[p_t])$, plus unit-sphere variance and decorrelation (`sphere_volume_terms`).
- All head distances, KLs, and volume-control statistics run explicitly in float32 under bf16 autocast. Verified by 8 unit tests in `tests/test_distjepa.py` (all 83 repo tests pass).

### 3.2 300-step pilots (`pilots_summary.json`)

| Pilot (300 steps, seed 0) | `train_s` | Peak VRAM | `tune_prefix_ce` | Held-out `align` (pred / id / shuf) | Target `eff_rank` (/128) | Top-1 / Top-10 ret (/1024) |
|---|---:|---:|---:|---|---:|---:|
| `pilot_dj_bern` (`lam=1, v=0.02, tc=0.02`) | 26.6 s | 4.68 GB | 2.929 | `0.096 / 0.122 / 0.115` | 113.7 (0 dead) | `0.036 / 0.219` |
| `pilot_dj_cat` (`lam=0.5, v=0.5, tc=0.1`) | 26.3 s | 4.68 GB | 3.052 | `0.257 / 0.440 / 0.407` | 88.0 (`eff_K=125.7`) | `0.131 / 0.444` |
| `pilot_dj_cos` (`lam=0.5, v=0.02, tc=0.02`) | 26.6 s | 4.68 GB | 3.082 | `0.204 / 0.234 / 0.289` | 99.2 | `0.161 / 0.605` |

All three pilots beat both identity and shuffled baselines cleanly with zero collapse and ~4.68 GB VRAM (+0.04 GB over E0), so all three advanced to full 1-epoch seed-0 runs.

### 3.3 Full-epoch seed-0 results (`eval_full_s0.json`)

**Caution:** `e0plus_s0`, `dj_bern_s0`, `dj_cos_s0`, and `dj_cat_s0` are **single-seed (seed 0) exploratory runs**; multi-seed replication is required before claiming statistical significance. All CE and probe numbers below are on `val_unseen` (position-only `to_end` $R^2 = 0.4227$).

#### Table 1: Compute, held-out CE, payoff-token CE, and behavior (seed 0)

| Model (seed 0) | `train_s` (vs `d384_l6`) | Peak VRAM | `val_unseen` CE | Story CE | `names` CE | `pronouns` CE | `was/were` CE | `agr_conflict` | `loc_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d384_l6` (E0, 1 ep) | 1,259.7 s (1.00×) | 4.63 GB | 1.3856 | 1.3894 | 0.864 | 1.020 | 0.883 | 0.140 | 0.450 |
| `e0plus_s0` (E0, 1.37 ep) | 1,676.3 s (1.33×) | 4.59 GB | **1.3573** | **1.3608** | **0.861** | **0.960** | 0.903 | 0.110 | 0.495 |
| `nextlat_l0.1_s0` | 1,666.9 s (1.32×) | 6.16 GB | 1.3833 | 1.3871 | 0.871 | 0.996 | 0.882 | 0.240 | 0.473 |
| `mtp_k2_l0.1_s0` | 1,533.8 s (1.22×) | 5.43 GB | 1.3811 | 1.3849 | 0.867 | 1.016 | **0.874** | 0.210 | 0.442 |
| **`dj_bern_s0`** | **1,300.4 s (1.03×)** | **4.68 GB** | 1.3916 | 1.3954 | 0.872 | 1.019 | 0.879 | 0.160 | 0.477 |
| **`dj_cos_s0`** | **1,294.2 s (1.03×)** | **4.68 GB** | **1.3869** | 1.3908 | 0.889 | 1.016 | 0.875 | 0.260 | 0.477 |
| **`dj_cat_s0`** | **1,309.8 s (1.04×)** | **4.68 GB** | 1.4178† | 1.4217 | 0.914 | 1.042 | 0.887 | 0.200 | 0.515 |

*†`dj_cat_s0` exceeds Report 008's `0.02` CE allowance (`+0.0322` over `d384_l6`); `dj_cos_s0` (`+0.0013`) and `dj_bern_s0` (`+0.0060`) stay well within it. Note none of the auxiliary models improved payoff-token CE on `names`, whereas `e0plus_s0` improved `pronouns` (`0.960`) and `dj_cos_s0`/`mtp` slightly edged `was/were` (`0.875`/`0.874` vs `0.883`).*

#### Table 2: Representation probes across layers (seed 0, `val_unseen`)

| Model (seed 0) | L4 `fut_1` | L4 `fut_8` | L4 `to_end`−pos | L5 `fut_8` | L5 `to_end`−pos | L6-post `fut_1` | L6-post `fut_4` | L6-post `fut_8` | L6-post `fut_16` | L6-post `to_end`−pos | L6-post `fs100` | L6-post `fs500` | L6-post `eff_rank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d384_l6` | 3.067 | 0.251 | 0.273 | 0.264 | 0.266 | 3.698 | 0.728 | 0.278 | 0.090 | 0.206 | 0.085 | 0.152 | 340.3 |
| `e0plus_s0` | 3.076 | 0.241 | 0.271 | 0.265 | 0.269 | **3.715** | 0.726 | 0.274 | 0.088 | 0.212 | 0.089 | 0.159 | 340.5 |
| `nextlat_l0.1_s0` | 3.062 | 0.265 | 0.289 | 0.312 | 0.295 | 3.700 | 0.865 | 0.356 | 0.114 | 0.283 | 0.142 | 0.222 | 330.3 |
| `mtp_k2_l0.1_s0` | 3.064 | 0.264 | 0.283 | 0.298 | 0.289 | 3.712 | 0.837 | 0.333 | 0.106 | 0.254 | 0.137 | 0.191 | 337.5 |
| **`dj_bern_s0`** | 3.141 | 0.279 | 0.276 | 0.296 | 0.278 | 3.700 | 0.765 | 0.329 | 0.105 | 0.279 | **0.175** | 0.236 | **343.0** |
| **`dj_cos_s0`** | **3.292** | **0.291** | 0.288 | 0.309 | 0.294 | 3.665 | 0.826 | **0.380** | **0.119** | **0.297** | 0.159 | **0.242** | 341.0 |
| `dj_cat_s0`† | 3.092 | 0.290 | **0.301** | **0.366** | **0.322** | 3.586 | **0.892** | **0.451** | **0.177** | **0.339** | **0.196** | **0.278** | 312.0 |

*(Bold in `dj_cos_s0`/`dj_bern_s0` highlights best among CE-preserving models; `dj_cat_s0`† is shown separately because it exceeded the `0.02` CE budget.)*

#### Table 3: Held-out Future-Span head diagnostics (`val_unseen`, $N = 1,024$ pairs, $K = 128$)

| Head (seed 0) | `align_pred` | `align_identity` | `align_shuffled` | `eff_rank` (pred / tgt) | Centered retrieval top-1 / top-10 | Occupancy / health |
|---|---:|---:|---:|---:|---:|---|
| `dj_bern_s0` | 0.0700 | 0.1200 | 0.1050 | `121.2 / 123.4` | `0.371 / 0.906` | 0 dead protos (`min_std = 0.181`, `mean_compat = 0.459`, `beta = 2.57–2.63`) |
| `dj_cos_s0` | 0.2966 | 0.4544 | 0.8031 | `102.7 / 114.8` | **`0.511 / 0.992`** | Full-rank sphere (`vol_var = 4.89`, `vol_tc = 0.648`) |
| `dj_cat_s0` | 1.3180 | 3.0070 | 3.6726 | `101.8 / 114.6` | `0.188 / 0.522` | `eff_active_protos = 123.0`, `max_share = 0.0144` |

Notice how cleanly the dense future-span architecture avoided collapse: **all three heads maintained `114.6–123.4` effective rank out of 128** through the full epoch without instability or stop-gradient oscillation, and `dj_cos_s0` reached `0.511` top-1 / `0.992` top-10 retrieval on 1,024 held-out future states 8 tokens ahead.

---

## Part 4 — Diagnosis: radial scale, gradient ratios, and "Error Juicing"

Why did `dj_cat_s0` blow through the CE budget while yielding huge L6 probes, `dj_bern_s0` give milder `fut_8` gains yet the best CE-preserving `fs100` (`0.175`) and highest backbone rank (`343.0`), and `dj_cos_s0` hit the best CE/probe Pareto point?

`diag_scale_012.py` (`reports/012-data/scale_diag_012.json`) measured backbone hidden-state norms, `ln_f.weight` RMS, logit dispersion, prototype distances, and single-batch gradient norms wrt `h_post` on 64 contiguous `val_unseen` windows:

| Model (seed 0) | `lnf_rms` | `h_pre` norm | `h_post` norm | `logit_std` | `ce_grad` norm | `aux/ce` grad ratio | `align/ce` grad ratio | Head geometry (`mu` norm, `d_min`, `u_std`, `H(q)`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `d384_l6` | 2.081 | 37.0 | 39.91 | 3.06 | 0.0035 | — | — | — |
| `e0plus_s0` | 2.205 | 37.3 | 42.35 | 3.12 | 0.0033 | — | — | — |
| `nextlat_l0.1_s0` | 1.895 | 41.7 | 36.19 | 3.24 | 0.0040 | — | — | — |
| `mtp_k2_l0.1_s0` | 1.993 | 39.1 | 37.93 | 3.11 | 0.0037 | — | — | — |
| **`dj_bern_s0`** | **1.524** | 38.0 | **29.81** | **2.99** | 0.0041 | 0.304 | 0.256 | `mu = 11.5`, `d_min = 2.38`, `u_std = 0.9` |
| **`dj_cos_s0`** | **2.095** | 44.8 | **40.09** | 3.21 | 0.0036 | **0.131** | **0.130** | Unit-sphere scale-invariant |
| **`dj_cat_s0`** | **2.180** | **50.0** | **42.47** | **3.31** | 0.0038 | **0.824** | **0.822** | `mu = 8.9`, `d_min = 4.19`, `u_std = 2.3`, `H(q) = 1.76`, `max_q = 0.539` |

Every anomaly in Part 3 is explained directly by how each head interacts with the **radial scale of `h_post`** (connecting directly to the LSE Error-Juicing mechanism):

1. **`dj_cat_s0` exhibited classic LSE sharpness/scale juicing.** Under `L_tc = 0.1 * mean H(r)` on $\operatorname{softmax}(-D_j/(2\tau))$, minimizing assignment entropy rewards inflating the spread of $D_j(h_{\text{post}})$. Because $h_{\text{post}}$ was not normalized before `DistHead`, the optimizer inflated `h_pre` from `37.0` to `50.0` (+35%) and `lnf_rms` to `2.180` (`h_post = 42.47`), while `mu` stayed near norm `8.9`. This drove target entropy down from `4.85` (`log 128`) to `1.76` (`max_q = 0.539`, `u_std = 2.3`), causing training `dj_align` KL to climb monotonically from `0.24` (step 300) to `1.30` (step 14,678) and pushing the **`aux/ce` gradient ratio to `0.824`** — 6.3× stronger than `dj_cos_s0` (`0.131`). That heavy effective weight reshaped L5/L6 strongly toward $W = 8$ prediction (just like NextLat $\lambda = 1.0$ in Report 008), at the cost of `+0.032` CE, lower L6 `fut_1` (`3.586`), and reduced backbone rank (`312.0`).
2. **`dj_bern_s0` did the exact opposite — radial compression ("anti-juicing").** Without a softmax LSE sharpness reward, `DistHead(mode="bernoulli")` had to keep $D_j = \|h_{\text{post}} - \mu_j\|^2 / d$ inside the active sigmoid window near $\beta_j \approx 2.6$. Since E0's natural post-`ln_f` norm is `39.9` ($\|h\|^2/d \approx 4.15$), `dj_bern_s0` pulled `lnf_rms` *down* from `2.081` to `1.524` (`h_post: 39.91 -> 29.81`, `logit_std: 3.06 -> 2.99`, lowest of all 7 models). That slightly penalized CE (`+0.006`) by fighting the LM head's preferred temperature, while also compressing head logit dynamic range (`u_std = 0.9`; `align_pred = 0.070` vs `align_shuf = 0.105`). Yet it preserved the highest backbone effective rank (`343.0`) and achieved the highest `fs100` (`0.175`) of any CE-preserving model.
3. **`dj_cos_s0` stayed scale-decoupled.** Unit normalization inside `CosineHead` decoupled the auxiliary loss from `ln_f`'s radial scale (`lnf_rms = 2.095`, `h_post = 40.09`, matching E0's `2.081 / 39.91`) and kept `aux/ce` at a gentle `0.131`. That let it add strong multi-step linear structure across L4–L6 (`L4 fut_8 = 0.291`, `L6_post fut_8 = 0.380`, `L6_post to_end = 0.297`) with virtually zero CE cost (`+0.0013`) and only `+2.7%` training time.
4. **`e0plus_s0` also shows pure CE radial growth.** Training E0 37% longer raised `lnf_rms` (`2.081 -> 2.205`) and `h_post` (`39.91 -> 42.35`) while lowering CE (`1.3856 -> 1.3573`) and leaving all long-horizon probes flat.

### Additional codebase audit items noted (not yet modified)

During the full repo audit preceding Part 1, we also noted four measurement/implementation discrepancies to track in future cleanups:
- **Two `effective_rank` definitions:** `probes.py` uses normalized singular values $s_i/\sum s_j$ in float64, whereas `llmjepa_diag.py` uses squared singular values $s_i^2/\sum s_j^2$ in float32. All Report 012 tables use `probes.py`'s fp64 formula consistently.
- **`probes.py` name/censoring details:** `name_ids` checks only `"Ġ" + name` (missing story-initial names without a leading space); `returns` has minor right-censoring on stories truncated at 512 tokens; and `fit_softmax` uses un-decayed `Adam(lr=1e-2)` for 300 steps.
- **`llmjepa_contrast.py` centering:** subtracts a 200-token `tune` mean from ~45-token contrast stories despite learned absolute positional embeddings.
- **Root `README.md`:** stops at Report 008 / E0 and does not yet reflect Reports 009–012.

---

## What is established vs. not established

- **Established:**
  - Report 010's combined-VC (`vol_w0.01`) probe drop and `+0.139` unpacked-story CE jump are caused by `tok[0] == EOT` mode-switching (verified causally across all 3 seeds on CE and on seed-0 probes).
  - Report 010's paired-arm `+0.035` CE gap is entirely closing-`EOT` CE (3 seeds).
  - NextLat's L6 representation and few-shot `to_end` gains survive post-`ln_f` (3 seeds), its L6 `fut_1` dip vanishes post-`ln_f`, and compute-matched `e0plus_s0` confirms extra CE steps alone do not produce those probe gains.
  - No tested 12.4M or 27.5M checkpoint passes Report 009's shortcut-aware agreement or location behavior gates.
  - Dense single-pass future-span JEPA (`distjepa.py`) runs at `+3–4%` wall-clock and `+0.04 GB` VRAM with full-rank ($>114/128$) prototype/projection geometry through a full epoch.
- **Exploratory / not yet established (single seed only):**
  - Whether `dj_cos` beats NextLat and MTP reliably across 3 seeds on L4/L6 probes at ~1.03× E0 cost.
  - Whether RMS-normalizing `DistHead`'s inputs and prototypes (decoupling distance scale from `ln_f`) closes the gap between `dist_bern`/`dist_cat` and `cosine`, or lets distance heads outperform cosine at matched `aux/ce` gradient norm and matched CE.
  - Whether dense future-span JEPA improves downstream fine-tuning sample efficiency or behavioral generalization at larger scale (`d512_l8`).

---

## Decisions / next

1. **Drop Report 011 as designed** (marked superseded in [011](011-vc-strength-and-stopping-plan.md) and [reports/README.md](README.md)). Do not run further closing-EOT summary–story VC sweeps without first removing the `pos0 == EOT` format asymmetry.
2. **Keep dense single-pass Future-Span JEPA (`distjepa.py`) as the primary JEPA track.** It eliminates all four structural flaws of Report 010's LLM-JEPA setup and achieves the strongest CE-preserving representation gains observed in the project so far at only `+3%` wall-clock overhead.
3. **Next experiment (013) — Scale-decoupled Distance-JEPA vs. Cosine-JEPA with 3-seed replication:**
   - **Fix the radial-scale coupling in `DistHead`:** apply parameter-free RMS normalization to `z` (and constrain `mu` to unit RMS) *inside* `DistHead` before computing $D_j(z) = \|\hat z - \hat \mu_j\|^2 / d$, so neither `dist_bern` nor `dist_cat` can fight or juice `ln_f.weight` scale; optionally cap or remove `L_tc` sharpness pressure in `dist_cat` (or replace with bounded margin/temperature) to test whether `dist_cat`'s large L6 gains survive inside the `0.02` CE budget.
   - **Replicate across 3 seeds (`s0, s1, s2`):** run `dj_cos` (3 seeds) alongside scale-decoupled `dj_bern_norm` (and `dj_cat_norm` if a 300-step pilot holds CE), comparing directly against the existing 3-seed `e0`, `nextlat_l0.1`, and `mtp_k2_l0.1` baselines on `eval_012` (including multi-seed `e0plus` if needed).
   - **Downstream test:** add a real downstream transfer evaluation (e.g., few-shot fine-tuning on TinyStoriesInstruct summary generation or a held-out story-classification / entity-tracking task) to test whether the doubled `fs100` linear-readout efficiency translates into downstream behavioral improvement.
