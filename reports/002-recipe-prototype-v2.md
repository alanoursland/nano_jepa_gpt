# 002 — Recipe prototype v2 ("repaired")

- **Date:** 2026-11-06
- **Commit:** a97f58d
- **Code:** [`reference/recipe_v2.py`](../reference/recipe_v2.py). Gemini's revised `build_good_view_spectral_embeddings` and `RepairedStatisticalLayer`, verbatim except a one-character indent fix. The runner and diagnostics are ours; none was supplied.
- **Reproduce:** `python reference/recipe_v2.py` and `python reference/recipe_v2.py --unit-whiten`. For other seeds, edit `manual_seed`; we ran 42, 1, 2.
- **Environment:** Python 3.13, torch 2.15.0+cpu

## Hypothesis

The revision claims to fix all of 001's bugs:
- cross-view graph + exact whitening
- EM E-step identical to the forward pass, with a log-det term
- attention over all causal lags, with ridge-fit W_V
- guaranteed monotone layer-wise MSE

## Setup

- Same 6 sentences as 001, truncated to 11 tokens. The vocabulary is built *after* truncation (50 tokens). An earlier run built it before truncation; see the note below.
- View pairs: (0,1), (2,3), (4,5). d = 16, 4 layers, 32 prototypes.
- Readouts:
  - nearest-neighbor to an embedding (NN)
  - ridge regression to one-hot next-token targets (ridge→1hot)
- References, all on the **same training data**:
  - bigram and trigram majority tables
  - ridge→1hot on raw [token one-hot, position one-hot] features

## Results (training set, 3 seeds)

| Check | Result |
|---|---|
| Parses as received | ❌ `IndentationError` (stray leading space on the `evecs.flip` line). Fixed. |
| Whitening ‖E_p[eeᵀ] − I‖_max | ✅ 8e-7 (p-weighted) |
| Latent MSE, layers 0→4 (seed 42) | ✅ 1.14 → 0.23 → 0.15 → 0.12 → 0.10, monotone for all seeds |
| Attention entropy | ❌ 1.510 = uniform-causal 1.510 in every layer. Attention is a prefix mean. ‖q‖ ≈ 0.08. |
| Prototype usage | 32/32 used, mean max-responsibility 0.34–0.61 |
| Final NN accuracy | 0.65 / 0.68 / 0.72 |
| Final ridge→1hot accuracy | 0.67 / 0.68 / 0.60 |
| Bigram / trigram table | 0.73 / 0.93 |
| Ridge→1hot on raw token+position | 0.82 |
| With `--unit-whiten` (seed 42) | attention entropy 0.83 (sharp); NN 0.67, ridge→1hot 0.63, no better |

**Note on an invalid first run:** building the vocab before truncation left 4 tokens with no cross-view pairs. Their p ≈ 0 gave 1/√p rows of norm ≈ 17. The global `/std` then shrank every other row to a median norm of 0.05, which made MSE meaningless (0.03 → 0.0001) and left the prototypes uniform (responsibility 1/32). This is our artifact, but it shows a real fragility for rare tokens.

## Diagnosis

Verified by measurement:
- **Uniform attention:** `W_whiten = V diag(1/S) Vᵀ` uses raw singular values, which scale with √N. Whitened q and k are ~1/√N in size, so all squared distances ≈ 0. Rescaling by √N sharpens attention, which confirms this.
- **Sharp attention still doesn't help.** W_Q and W_K are fit by CCA between x_t and the causal mean of its context, which has nothing to do with predicting y_t. The objective is the problem, not only the scale.

From reading the code:
- **Monotone MSE** is real, but it is a property of ridge onto the residual with 0 feasible, on the fit set. It says nothing about generalization.
- **"Exact GMM EM"** is overstated: no mixing weights π_k, an extra 1/√d temperature, and `log_var` clamped in the distance but not in the log-det.
- **Memory:** the M-step materializes an (N, K, D) tensor, ~17 GB at N = 16k, K = 1024, D = 256.
- **The cross-view graph** links tokens at matching *relative positions*, assuming the captions are word-aligned.
- **Disconnected view components** make λ = 1 degenerate (multiplicity 5 here), so "drop index 0" is ambiguous.

## Decisions / next

Keep:
- ridge onto the residual for every sublayer
- p-weighted 1/√p whitening, with a frequency floor or smoothing for rare tokens
- the log-det term in the responsibilities
- a spectral conditional-density readout P(y|x) ∝ p(y)(1 + Σ σ_k f_k(x) g_k(y)), to try alongside ridge→1hot

Drop:
- position-aligned cross-view linking (use bag-of-words cross-caption co-occurrence)
- CCA against the context mean as the attention objective
- (N, K, D) M-step tensors

**Stop evaluating on the 6-sentence toy.** Any closed-form fit memorizes it and a bigram table beats them all. Next: real data (TinyStories; Flickr30k for good views), held-out cross-entropy, and an SGD nanoGPT baseline (E0).
