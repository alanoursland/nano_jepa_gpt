# 005 — Spectral first layer + linear head (no GMM)

- **Date:** 2026-11-06
- **Commit:** working tree on top of `230df18` (uncommitted `--run-dir` option; `dirty: true` in every result JSON)
- **Code:** `baselines.py` (new `--run-dir` option; everything else as in [004](004-baseline-set-b.md))
- **Reproduce (Part A):**
  ```
  for k in 8 16 32 64 128 256:
    python baselines.py --stage spectral --windows 1 --reg-grid 0 10 --wd-grid 0 --k $k --run-dir 005 --tag k$k
    python baselines.py --stage window --steps 20000 --eval-every 2000 --spectral-family spectral_w1_r10 --k $k --run-dir 005 --tag r10_k$k
    python baselines.py --stage window --steps 20000 --eval-every 2000 --spectral-family random --k $k --run-dir 005 --tag random_k$k
  ```
  The sweep was stopped overnight after the B2a runs and the k = 8 window runs, then resumed with `runs/005/resume_ksweep.sh` (identical commands for the rest).
- **Environment:** as in 004: Windows 11, Python 3.11.7 (Anaconda base), torch 2.3.0 + CUDA 11.8, RTX 3080 Ti. Seed 0. Deterministic mode on, TF32 off.
- **Data:** the 004 splits and tokenizer (vocab 4096, sha `814f491f9c30a5a7`).

## Hypothesis

Proposed design: drop the GMM. Learn the first layer by spectral analysis, then put a linear layer after it, trained either supervised (next-token CE) or JEPA-style (ridge-predict the embedding of what comes next).

004 already ran the simplest version of this, and it's a warning. Spectral embedding of the last 3 tokens → supervised linear softmax (B2b) gave 3.346 val nats/token; random features gave 3.336. Two possible reasons, each tested by one part below.

1. **Width hides the embedding's quality.** At k = 256, random features are close to an injective code for 4,096 tokens. A linear head can then learn nearly any per-token, per-position effect, so the basis it gets doesn't matter. If the spectral embedding captures real structure, spectral should beat random at small k (8–64), where random features throw information away.
   *Prediction:* spectral − random val CE is clearly negative at small k and shrinks to ≈ 0 by k = 256.
2. **A per-token embedding plus a linear head is additive over positions.** It can't model token interactions. B2b at k = 256 is 3.34 and KN-5 is at 2.246. (This was first written as "B2b's ≈ 3.34 is that additive ceiling". Part A shows it isn't one; see the correction under Part A.) A spectral first layer that supplies interactions has to decompose **contexts**, not tokens: for example the SVD/CCA of a (recent context) × (next token or future window) matrix, as in spectral HMM / predictive-state learning. (Hsu, Kakade & Zhang 2009 is the reference I have in mind; not yet verified here.)
   *Prediction:* a context-spectral first layer plus a linear head beats B2b, and the question is whether it beats B3 (3.242) without a GMM.

## Setup

**Part A: k-sweep (reason 1).**
- k ∈ {8, 16, 32, 64, 128, 256}.
- Spectral: w = 1, degree regularization r = 10 (004's best), plus r = 0 for B2a only.
- Random: iid N(0,1), the same draw rule as 004 (`default_rng(0).standard_normal((V, k))`).
- B2a (current token → softmax, L-BFGS, exact bigram CE) for every k.
- B2b (3-token window → softmax, AdamW 20k steps) for every k, spectral r = 10 vs. random.
- Outputs in `runs/005/`.

**Part B: context-spectral first layer (reason 2).** Designed after Part A; not yet run.

*Why not the plain count-matrix SVD.* The SVD of a (trigram context × next token) count matrix gives an embedding for each *seen* context. It's a low-rank n-gram lookup table: it doesn't generalize to unseen contexts and isn't a layer. It's left out.

*The layer.* Three steps, with one fixed nonlinearity and one spectral solve:

1. **Token code.** e(s) = the spectral r=10 embedding at small width k_e. Part A shows this is where spectral beats random: at k_e = 16, by 0.49 nats in B2b.
2. **Fixed pairwise features.** For context (s_{t−1}, s_{t−2}, s_{t−3}), with e_i = e(s_{t−i}):

   φ_t = [e₁, e₂, e₃, e₁⊗e₂, e₁⊗e₃, e₂⊗e₃]

   That is 3k_e + 3k_e² dims: 816 at k_e = 16, 3,168 at k_e = 32. The products are the only nonlinearity. They're what can represent "the after on", which B2b's sum of per-slot effects can't. They are second-order like the GMM's [z², z], but across slots instead of within a vector.
3. **Spectral projection to d dims (CCA / reduced-rank regression).** Let y_t = one-hot(s_t) be the next token. Accumulate
   - C_φφ = E[φφᵀ],
   - C_φy = E[φ yᵀ] (an index-add of φ by next token),
   - p = the next-token unigram,

   from centered φ on 50M uniformly sampled fit positions. Chunk products run in fp32 on the GPU and are summed into float64 accumulators. Then, in float64 on the CPU:
   - M = (C_φφ + εI)^{-1/2} C_φy diag(p)^{-1/2};
   - truncated SVD M ≈ U_d S_d V_dᵀ;
   - W₁ = (C_φφ + εI)^{-1/2} U_d.

   The layer is h_t = W₁ᵀ(φ_t − mean). It is whitened by construction, E[hhᵀ] ≈ I, and is ordered by canonical correlation with the next token. Default ε = 1e-3 · mean diag(C_φφ); check sensitivity at 1e-2.

*Heads on h (d ∈ {32, 64, 128, 256}).*
- **Supervised:** softmax regression on h, with the B2b recipe (AdamW, 20k steps, bias initialized to log unigram).
- **JEPA-ridge:**
  - Target embedding, two variants (both fixed, both centered and whitened under p, so Σ_v p_v u(v) = 0 and Σ_v p_v u(v)u(v)ᵀ = I):
    - (i) **symmetric:** u(v) = the spectral r=10 window embedding at k_t = 256, re-whitened under the next-token unigram;
    - (ii) **CCA token side:** v_i(y) = V_d[y, i] / √p_y, the right singular vectors of the same SVD that gave W₁, at width d. With this target, ridge returns B = diag(S_d) up to ε, and decoder (a) becomes exactly the truncated CCA reconstruction p(y | ctx) = p_y (1 + Σ_i S_i h_i v_i(y)). (Unit-tested: `tests/test_context_spectral.py`.) The run records max |B − diag(S)| at λ = 0. Suggested in review (see notes below). Expected: (ii) ≤ (i), because (i) is a symmetric same-document embedding being asked to carry an asymmetric next-token map.
  - Predictor: û_t = B h_t + c, with B = ridge from h to u(s_t) in closed form from float64 sufficient statistics. λ is chosen on tune.
  - The objective is MSE in embedding space, with no labels at the head. The target is fixed, so collapse isn't possible.
  - Two decoders from û to tokens:
    - (a) **Ratio decoder, no parameters.** If u were a complete basis, E[u(s_t) | ctx] · u(v) = P(v|ctx)/p_v − 1 exactly. So p̂(v) ∝ p_v · max(1 + û · u(v), δ). Report the clipped mass, and pick δ on tune.
    - (b) **Calibrated softmax.** logit_v = β · û·u(v) + log p_v, with scalar β fit on tune.

  The supervised head minus the JEPA head is the cost of the JEPA objective on an identical layer.

*Controls and bounds.* Every comparison is on the same feature pipeline:

| run | layer | head | answers |
|---|---|---|---|
| B-onehot | none: a free logit vector per (slot, token), i.e. Linear(3V, V) on concatenated one-hots (k = V), run as row lookups | supervised, B2b recipe; 20k and 60k steps as a convergence check | The actual additive ceiling for 3 tokens of context. Everything that claims to "supply interactions" is read against this, not against 3.34. |
| B-full | none: softmax on all of φ (dim 816 / 3,168) | supervised | Do pairwise features break the 3.34 additive ceiling at all? This is the upper bound for the layer. |
| B-cca | CCA W₁, d dims | supervised | How much of B-full survives the spectral projection? |
| B-rand | random orthogonal W₁ on whitened φ, d dims | supervised | Same architecture, random first layer. This is the decisive comparison. |
| B-rand-e | as B-cca, with random token codes e at k_e | supervised | Does the token spectral embedding still matter inside the product features? |
| B-jepa | CCA W₁, d dims | JEPA-ridge, targets (i) and (ii), decoders (a), (b) | What it costs to train the head JEPA-style, and how much the target choice matters. |

*B3 slot-purity diagnostic.* Not a Part B model; it tests one explanation of 004's mixture result.
- Rerun 004's B3 EM fit (spectral r=10, k=256), diagnostics only (`--skip-readout`).
- Hard-assign the EM points, and for each (cluster, slot) take the share of the most common token. A slot is pure at share ≥ 0.99.
- Report the fraction of floored variances in pure vs. impure slots, and the share of all floored coordinates that sit in pure slots.
- *Hypothesis (from review):* the 51–56% floored variances are mostly whole slot blocks of clusters whose points all share one token there. If so, the share in pure slots is high and impure slots are rarely floored.
- Also fixes 004's NaN effective-K diagnostic (xlogy).

- **Main grid:** k_e ∈ {16, 32} × d ∈ {32, 64, 128, 256}.
- **B-full:** both k_e.
- **B-rand-e:** k_e = 16, d = 128 only.
- **Bars** (val nats/token):
  - B-onehot: the actual additive ceiling (new; replaces B2b's 3.336 as the bar for "supplies interactions");
  - B3 3.242: one GMM block;
  - KN-3 2.818: count model, but on 2 preceding tokens. *Corrected 2026-11-07: the matching 3-token-context count model is KN-4, 2.457 val nats/token (`runs/004/ngram.json`).*
  - KN-5 2.246.
- **Measured per stage:** time and peak memory for the covariance accumulation, the solve, each head fit and scoring.

*Rough cost* (to be measured, not claimed):
- Covariance on 50M positions at dim 3,168: about 1e15 fp32 flops, a few minutes.
- SVD of a 3,168 × 4,096 matrix in float64: seconds.
- B-full at k_e = 32 is a 13M-parameter softmax, the most expensive run, roughly 10–15 minutes.
- Everything else costs about as much as B2b or less.

*What would change the plan:*
- **B-full no better than B-onehot:** pairwise features add nothing beyond a full-width additive model, and this route needs a different nonlinearity.
- **B-cca ≈ B-rand:** the spectral projection is no better than random, which would repeat 004's result one level up.
- **B-cca < 3.242:** this replaces the GMM block.
- **B-onehot ≤ 3.242:** B3's gain over B2b in 004 was a width effect. One GMM block didn't beat a full-width additive model.

*Review notes (Gemini, 2026-11-06).* An external review offered "propositions and proofs" that it said explained every number in 004/005. Under rule 9 (external claims are hypotheses), we checked them against the data.
- **Kept as hypotheses or design changes:**
  - additive models have zero interaction contrast (standard);
  - the slot-purity mechanism for floored variances (tested above);
  - the CCA token-side JEPA target (added above);
  - a mixture on small-k embeddings (not scheduled).
- **Rejected:**
  - Basis invariance as an explanation of the k = 256 tie. Spectral and random features span different subspaces, and AdamW isn't basis-invariant.
  - "At least 0.52 nats of interaction information." 3.34 isn't the best additive model, and KN-3 isn't the true conditional distribution.
  - An Eckart–Young argument for spectral > random. It applies to the co-occurrence kernel, not to the prediction target.
  - A phrase count in the fit sample that was off by ~30×.
  - A 1/√D temperature "fix" that would break the GMM-posterior gate.
  - A description of Part B as an SVD over context tuples (the lookup-table design rejected above).
- **Not accepted as validation:** the reviewer then agreed with this assessment in full.
- **Also caught:** the review built on 005's own claim that 3.34 is an additive ceiling, and that claim was wrong (corrected under Part A).

This changes the order planned in 004 (next was E0, the nanoGPT reference). E0 is still needed as context, but this decides what the compiler's first layer is.

## Results

Part A only; Part B has not been run. All numbers are **val** nats/token. There was nothing to select on tune except the fixed family choice carried over from 004.

**B2a, current token → softmax (L-BFGS, exact CE):**

| k | spectral w=1, unreg. | spectral w=1, r=10 | random | r=10 − random |
|---|---|---|---|---|
| 8 | 5.057 | **4.859** | 5.442 | −0.583 |
| 16 | 4.874 | **4.629** | 5.090 | −0.461 |
| 32 | 4.701 | **4.422** | 4.767 | −0.345 |
| 64 | 4.562 | **4.233** | 4.448 | −0.215 |
| 128 | 4.422 | **4.057** | 4.164 | −0.107 |
| 256 | 4.226 | **3.929** | 3.958 | −0.029 |

**B2b, 3-token window → softmax (AdamW, 20k steps):**

| k | spectral r=10 | random | r=10 − random | readout wall time |
|---|---|---|---|---|
| 8 | **4.573** | 5.200 | −0.627 | 64 s |
| 16 | **4.291** | 4.779 | −0.488 | 70 s |
| 32 | **4.007** | 4.385 | −0.378 | 71 s |
| 64 | **3.746** | 3.992 | −0.246 | 85 s |
| 128 | **3.516** | 3.623 | −0.106 | 104 s |
| 256 | 3.346 | **3.336** | +0.010 | 156 s |

- **Reproduction:** the k = 256 rows match 004 to every printed digit: B2a 4.226 / 3.929 / 3.958 and B2b 3.3457 / 3.3362. That makes two independent GPU runs agree, which 004 had not checked.
- **Convergence:** for k ≤ 64, tune CE changed by < 0.002 over the last 2k steps. At k = 256 it was still falling by about 0.004.
- Tune CE is 0.01–0.02 below val for every row; selection didn't use it.

## Diagnosis

Verified:
- **Reason 1 holds: the spectral embedding carries real structure, and width hides it.** At every k ≤ 128, spectral r=10 beats random by 0.1–0.6 nats in both readouts, and the gap shrinks steadily with k. At k = 256 it is gone (B2a −0.03, B2b +0.01, a tie).
- **Spectral is worth roughly a doubling of width at small k.** Spectral at width k beats random at width 2k up to k = 32 in B2a and k = 16 in B2b. One step further it is about even or slightly behind: B2a spectral k=64 4.233 vs. random k=128 4.164; B2b spectral k=32 4.007 vs. random k=64 3.992. The advantage fades as k grows.
- **Regularization helps at every k,** not just at 256: r=10 is 0.20–0.37 better than unregularized in B2a.
- **The basis stops mattering by k = 256, but width doesn't.** The two embeddings tie at k = 256 (3.346 vs. 3.336). B2b still fell 0.17 nats from k = 128 to k = 256, and tune CE was still falling when training ended.
  - So 3.34 is **not** a measured additive ceiling. It's the k = 256, 20k-step point of a curve that is still descending.
  - The true ceiling of a linear head on the 3-token window is the one-hot model (k = V: a free logit vector per slot and token). That hasn't been run. It's added to Part B as B-onehot.

> **Correction (2026-11-06, before Part B ran).** An earlier draft of this section read: "The additive ceiling is unchanged. The best window readout is still ≈ 3.34, whatever the embedding." Its Decisions said "Width isn't the bottleneck; interactions are." The data above don't support either statement, for the reasons in the bullet above. Part B used 3.34 as "the additive ceiling" until this correction. An external review (Gemini) then built a "proof" on that number; see the Part B notes.

Suspected, not tested:
- One seed, and one random draw per k. At small k the random draw itself could matter, though gaps of 0.3–0.6 nats are unlikely to be draw noise.
- The k = 256 crossover (+0.010) is within noise and not converged.

## Decisions / next

- **Keep the spectral first layer with r ≈ 10.** It's a real compression of token identity, worth about 2× width at small k. When per-token dimensions are expensive (many slots, many blocks), it's the right init. At k = 256 a random code does just as well for a linear head, so it isn't what carries performance there.
- **Whether width or interactions limit B2b is open.** B-onehot (Part B) measures the actual additive ceiling. Interactions are needed to beat that number, not 3.34. B3's +0.09 over B2b at k = 256 also has to be re-read against it: if B-onehot ≤ 3.24, one GMM block didn't beat a full-width additive model at all.
- Comparisons of any first layer against random features should use small k (≤ 64), where the difference is visible.
