# 004 — Baseline set B on TinyStories

- **Date:** 2026-11-05
- **Commit:** working tree on top of `badeb32` (uncommitted when run; `dirty: true` in every result JSON). The code is the commit that adds this report. Between the first spectral/n-gram runs and the later ones, `spectral.py`/`baselines.py` gained the `reg`, `--reg-grid`, `--skip-random` and `--spectral-family` options. The `reg = 0` path is unchanged.
- **Code:** `data.py`, `ngram.py`, `spectral.py`, `model.py`, `readout.py`, `baselines.py`, `tests/`
- **Reproduce:**
  ```
  python data.py
  python -m pytest -q
  python baselines.py --stage ngram --addk-grid 1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 0.1 0.3 1 --tag grid2
  python baselines.py --stage spectral
  python baselines.py --stage spectral --windows 1 2 4 --reg-grid 0.01 0.1 1 --wd-grid 0 --skip-random --tag reg
  python baselines.py --stage spectral --windows 1 --reg-grid 3 10 100 --wd-grid 0 --skip-random --tag reg2
  python baselines.py --stage window  --steps 20000 --eval-every 2000 --tag best2
  python baselines.py --stage window  --steps 20000 --eval-every 2000 --spectral-family random --tag random
  python baselines.py --stage mixture --steps 20000 --eval-every 2000 --tag best2
  python baselines.py --stage mixture --steps 20000 --eval-every 2000 --spectral-family random --tag random
  ```
  The `window`/`mixture` stages without `--spectral-family` use the spectral family with the best B2a **tune** CE across all `runs/004/spectral*.json`, which is `spectral_w1_r10`. The earlier runs on `spectral_w1` and `spectral_w1_r1` are `--tag` (none) and `--tag best`; their numbers are in the tables below.
- **Environment:** Windows 11, Python 3.11.7 (Anaconda base), torch 2.3.0 + CUDA 11.8, numpy 1.26.4, scipy 1.10.1, datasets 2.16.1, tokenizers 0.15.2. RTX 3080 Ti 12 GB, Ryzen 9 5900X, 96 GB RAM. Seed 0 everywhere. `torch.use_deterministic_algorithms(True)`, TF32 off. Two identical CPU runs gave bit-identical results. GPU runs were not repeated.
- **Data:** `roneneldan/TinyStories` (HF). Byte-level BPE, vocab 4096 (sha `814f491f9c30a5a7`), trained on fit.

## Hypothesis

None. Set B is the bar the compiler has to clear (report 003, plan change 1). The questions were:
- How strong is a count model?
- Does the spectral embedding (Stage 1) carry predictive information beyond arbitrary token features?
- Does one internally consistent mixture block (Stage 3) add anything on top of a linear readout?

## Setup

**Splits.** Fixed and deterministic; see `data.py`.

| split | source | stories | targets | text bytes |
|---|---|---|---|---|
| fit | HF train[0 : N−20000] | 2,099,719 | 480,977,720 | 1,884,142,420 |
| tune | HF train[N−20000 : N] | 20,000 | 4,817,779 | 18,799,187 |
| val | HF validation (official) | 21,990 | 4,883,712 | 19,218,350 |

- Each split is one token stream, `EOT s1 EOT s2 … EOT`, and every token after the first is a target (EOT included).
- Every hyperparameter is chosen on **tune**. **val** is scored once per chosen configuration.
- nats/byte = (nats/token × targets) / UTF-8 bytes of the stripped story text. That is the tokenizer-independent number.

**Models:**
- **B1, n-grams:**
  - add-k for orders 1–5, with k chosen on tune from 1e-5 to 1.
  - interpolated Kneser-Ney for orders 2–5, with one discount per order, D = n1/(n1+2n2), and continuation counts for the lower orders.
  - Fit on all of fit.
- **B2a, spectral embedding → softmax on the current token:**
  - Kernel: A[u,v] counts pairs (s_t, s_{t+d}) with 1 ≤ d ≤ w inside one story, symmetrized. This is the same-document (bad-view) kind; see report 003.
  - Embedding: top 256 non-trivial eigenvectors of D^{-1/2}AD^{-1/2}, scaled by 1/√p, with p the degree measure of the decomposed graph. Eigensolve in float64 on the CPU.
  - Tokens outside the giant component get E = 0. There are 109 of them, all zero-degree BPE intermediates.
  - Variant `r` (degree regularization): A + r·(mean degree/V)·11ᵀ, then degrees and p are recomputed. This is the README's background term, applied explicitly because V² is small.
  - Readout: softmax regression on E(s_{t−1}), fit by full-batch float64 L-BFGS (500 iterations) on the exact fit bigram count matrix. CE is exact on tune and val.
  - Control: iid N(0,1) token features of the same width.
- **B2b, window readout:** x_t = [E(s_{t−1}), E(s_{t−2}), E(s_{t−3})] (768 dims) → softmax regression. AdamW, lr 3e-3 with cosine decay, weight decay 0, 20k steps × 8192 positions sampled uniformly from fit (164M tokens seen). Exact CE over every tune/val target.
- **B3, one mixture block:**
  - Mixture: diagonal-Gaussian GMM, K = 1024, fit on x_t by explicit EM. 2M fit positions, 20 iterations, k-means++ seeding on 50k points.
  - Variance floor 0.1 (the features have unit variance). Components with N_k < 10 are reseeded, except in the last 3 iterations.
  - Readout: softmax on [x_t, r(x_t)], same recipe as B2b.
  - Control: identical, but with 0 EM iterations (k-means++ means, unit variance, uniform π).

**Gate (README Stage 3).** The deployed forward is `softmax(Linear([z², z]))`, with weights written from (π, μ, σ²): log-det included, no temperature. `em_pass` calls that forward. `tests/test_mixture.py` asserts three things:
- forward = textbook GMM posterior: |Δr| < 1e-10 in float64 and < 1e-4 in float32;
- E-step sufficient statistics = sums over the forward's r;
- EM log-likelihood never decreases.

All 6 tests pass. On real data, each run also compares the deployed fp32 forward with the float64 oracle on 200 tune points: max |Δr| ≤ 1.8e-5 in every run.

## Results

All numbers are **val** (official validation) unless marked tune; selection was on tune.

**B1, n-grams:**

| model | selected | val nats/tok | val nats/byte |
|---|---|---|---|
| unigram | (k irrelevant) | 6.006 | 1.526 |
| add-k 2 | k = 0.03 | 3.608 | 0.917 |
| add-k 3 | k = 0.003 | 2.867 | 0.729 |
| add-k 4 | k = 0.001 | 2.724 | 0.692 |
| add-k 5 | k = 3e-4 | 2.958 | 0.752 |
| KN 2 | | 3.607 | 0.917 |
| KN 3 | | 2.818 | 0.716 |
| KN 4 | | 2.457 | 0.624 |
| **KN 5** | | **2.246** | **0.571** |

A first add-k grid stopped at 1e-3, which was the edge pick for orders 4 and 5. The table uses the extended grid, where every pick for orders 2–5 is inside the grid.

**B2a, current token only, rank-256 features → softmax:**

| features | val nats/tok | tune nats/tok |
|---|---|---|
| spectral w=1 (unregularized, as in the README) | 4.226 | 4.221 |
| spectral w=2 / 4 / 8 | 4.358 / 4.501 / 4.587 | |
| spectral w=1, r = 0.01 / 0.1 / 1 | 4.179 / 4.088 / 3.969 | |
| spectral w=1, r = 3 / **10** / 100 | 3.940 / **3.929** / 3.945 | 3.932 / 3.920 / 3.935 |
| spectral w=2, r = 1; w=4, r = 1 | 4.065; 4.126 | |
| **random N(0,1) features** | **3.958** | 3.950 |
| (reference) KN 2, full-rank bigram | 3.607 | |

- Weight decay {0, 1e-6, 1e-5, 1e-4} was searched in the first run. 0 was best for every family, so later runs used 0 only.
- Fit CE ≈ tune CE everywhere, so nothing overfits.
- Going from 500 to 2,000 L-BFGS iterations changed fit CE by 0.03 (checked on a 2M-token slice).

**B2b / B3, 3-token window:**

| embedding | B2b linear | B3 EM block | B3 k-means++ only | EM gain | block gain |
|---|---|---|---|---|---|
| spectral w=1 (unreg.) | 3.805 | 3.673 | 3.673 | 0.000 | 0.13 |
| spectral w=1, r=1 | 3.412 | 3.310 | 3.323 | 0.013 | 0.10 |
| spectral w=1, r=10 | 3.346 | 3.261 | 3.271 | 0.010 | 0.085 |
| **random** | **3.336** | **3.242** | 3.296 | 0.053 | 0.094 |

In val nats/byte, the best B2b is 0.848 (random) and the best B3 is 0.824 (random, EM). KN-3, which sees the same 3 tokens of context, is at 0.716.

**Mixture diagnostics** (tune positions, after EM):

| embedding | effective K = exp H(π) | mean max r | var at floor | N_k < 1 | near-duplicate means |
|---|---|---|---|---|---|
| spectral w=1 | 153 | 0.995 | 53% | 41 | 0 |
| spectral w=1, r=10 | 508 | 0.9993 | 51% | 12 | 0 |
| random | n/a* | 0.9996 | 56% | 28 | 14 |

\*NaN: some π_k are exactly 0 after the last unreseeded M-steps, and the diagnostic computes 0·log 0. That's a diagnostic bug, not a model failure.

**Time and peak memory** (`timing` blocks in the JSONs; RSS is the process peak, one stage per process):

| stage | wall | peak RSS | peak GPU |
|---|---|---|---|
| tokenizer train + encode (all splits) | 57 s + 253 s | | |
| n-gram counting, orders 1–5 | 150 s | 14.2 GB | |
| n-gram scoring (11 k × 5 orders + KN 2–5, tune + val) | 575–660 s | | |
| kernel A, w=1 / 8 | 8 s / 49 s | 18.7 GB | |
| eigh 4096², float64, CPU | 6–8 s | | |
| B2a L-BFGS fit (float64 on GPU) | ~24 s each | | 0.97 GB |
| B2b readout, 20k steps | 155–183 s | 5.8 GB | 1.64 GB |
| B3 k-means++ / EM (20 iterations × 2M points) | 2 s / 17 s | 6.3 GB | 0.93 GB |
| B3 readout, 20k steps | 330–358 s | | 1.75 GB |

**Incident.** One `window --spectral-family random` run died at step ~8,000 with `CUDA error: an illegal memory access`. The Windows log shows NVIDIA driver errors (`nvlddmkm` event 14, then six event-153 entries, 22:35:16–22:36:10), and the display driver reset on screen. The GPU was at 82 °C and 349/350 W. The rerun with identical arguments completed, and the table uses it. The failed log is kept as `runs/004/window_random_crash1.log`.

## Diagnosis

Verified by measurement:
- **The count baseline is far ahead.** KN-5 reaches 2.246 val nats/token. Nothing built from the statistical pieces here gets within 1 nat of it. Even with the same 3-token context, the best feature model (B3, random, 3.242) is 0.42 nats behind KN-3 (2.818) and 0.37 behind add-k-3.
- **The unregularized spectral embedding is worse than random features** (B2a 4.226 vs 3.958). Its top eigenvectors are localized:
  - participation ratios of 1–8 tokens among the first 30;
  - they sit on byte-fragment and mojibake tokens (`�`, `€`, `â`, frequency ~1e-6) and on story-boundary tokens (EOT, "Once", " upon");
  - 1/√p gives those rare tokens row norms up to 1.26e4.

  Whitening is still exact (‖E_p[eeᵀ] − I‖_max ≈ 3e-15). It's exact on a coordinate system that wastes most of its 256 dimensions on junk subgraphs.
- **Degree regularization fixes the localization** and lowers row norms to about 60–110. With r = 10, B2a improves to 3.929, which beats random by 0.03. The optimum is interior: r = 100 is worse. Large r also moves p toward uniform, so part of the gain may come simply from weakening the 1/√p reweighting. That hasn't been separated out.
- **Beyond a single token, spectral features carry nothing random features don't.** B2b: 3.346 vs 3.336. B3: 3.261 vs 3.242. A linear readout over a 768-dim window of either is equally capable. Smaller windows w are better for B2a (w=1 is best at every r), which fits a next-token task.
- **One mixture block adds 0.085–0.13 nats over the linear window readout** for every embedding. That's the only sizeable gain from a statistical construction in this report.
- **EM barely matters, and its fixed point is degenerate.** Over k-means++ seeding alone, EM gains 0.000 / 0.013 / 0.010 / 0.053 nats. The EM solutions have:
  - near-hard responsibilities (mean max r ≥ 0.995);
  - about half of all variances pinned at the floor;
  - a third to half of the components effectively unused (spectral r=10: 508 of 1024).

  In 768 dimensions with features drawn from a discrete vocabulary, the diagonal GMM behaves like a hard vector quantizer whose cell variances are set by the floor. That matches the volume-control problem described in 2601.06478 (see the README).

Suspected, not tested:
- The readouts are not fully converged. Tune CE was still falling 0.003–0.004 per 2k steps when the cosine schedule ended. lr, steps, K, the variance floor, the context length c = 3 and the width k = 256 were not tuned. The differences of ≈ 0.01 (EM vs. k-means++ with spectral features; spectral vs. random in B2b) are within what one seed and incomplete convergence could move. Treat them as ties.
- Linear readouts over concatenated embeddings can't represent token interactions. That alone may explain why every feature model trails count trigrams, and why the 1024 prototype indicators help.
- The mojibake tokens come from encoding damage in TinyStories itself. Repairing the text (e.g. `ftfy`) might make regularization unnecessary.

## Decisions / next

- **The bar for the compiler (E1), in val nats/token on this tokenizer:**
  - KN-5 at **2.246** is the number to beat.
  - Anything above **3.24** (one random-feature mixture block plus readout) means the compiled layers add nothing over a single block.
- **Stage 1 as written in the README (unregularized 1/√p) is not used as is.** If the compiler uses spectral embeddings, use the degree-regularized graph (r ≈ 10, w = 1), and always run the random-embedding control next to it. Here the embedding isn't what carries performance. E3 should ablate Stage 1 against random features first.
- **Stage 3's mixture needs a fix before compiler results mean anything:**
  - add the decorrelation term;
  - choose the variance prior properly, not as a floor;
  - consider fewer dimensions per block, e.g. a mixture per token slot or a 1-D-projection model.

  The gate holds, so the problem is the model, not a fit/forward mismatch.
- **Fix the π diagnostic** (use xlogy).
- **Speed:**
  - Cache n-gram lookups per split and order: scoring is about 10 of the 12–13 minutes per n-gram run.
  - Train the readouts with TF32 or bf16: they're fp32 compute-bound, and about 3–5× faster is likely. The statistics and the gate stay fp32/fp64.
  - Neither change touches the definitions of the numbers above.
- **GPU stability:** a driver reset under sustained 350 W load lost one run. Consider a lower power limit before long E0/E2 runs.
- **Next:** E0, the nanoGPT reference on these splits, with this tokenizer and this metric.

> **Protocol note (2026-11-07, from an external review):** the spectral stage computed and saved a val score for every regularization candidate (`_val` in `runs/004/spectral*.json`), although the report says val is scored once after selection. Selection used tune only; no evidence of selection on val was found. `baselines.py` now scores val only for the candidate selected on tune.
