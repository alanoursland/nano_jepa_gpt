# 001 — Recipe prototype v1

- **Date:** 2026-11-06
- **Commit:** 64f59cf
- **Code:** [`reference/recipe_prototype.py`](../reference/recipe_prototype.py), transcribed from the recipe (written by Gemini). Diagnostics added at the end of `__main__`.
- **Reproduce:** `python reference/recipe_prototype.py` (as written) and `python reference/recipe_prototype.py --patch`
- **Environment:** Python 3.13, torch 2.15.0+cpu

## Hypothesis

The recipe's claims:
1. Spectral token embeddings are whitened (Cov = I) and "Platonic".
2. Each layer compiled with cross-covariance SVD + 5 steps of diagonal-Mahalanobis EM + ridge lowers latent MSE to the next token's embedding monotonically, with zero backprop.
3. The compiled model generates sensible text.

## Setup

- 6 hand-written sentences (3 scenes × 2 paraphrases), repeated 40×. Word-level vocabulary of 54 tokens.
- d_model = 16, 4 layers, 32 prototypes.
- Target: the embedding of the next token. Readout: nearest token embedding.
- All metrics are on the fit data; there is no held-out set.

## Results

| Check | Result |
|---|---|
| Runs as written | ❌ `ValueError`: sentences have 11 and 12 words, so `torch.tensor` gets ragged lists. `--patch` truncates them to 11. |
| Latent MSE, layers 0→4 | 0.73 → 0.38 → 0.42 → 0.48 → 0.65. **Not monotone**; only layer 1 helps. |
| Embedding covariance diagonal | ≈ 0.30 (should be 1). Not whitened. |
| Train next-token NN accuracy | 0.467 |
| Generation | "the black dog dog mat mat mat mat the dog warm" |

## Diagnosis (from reading the code; the numbers above are consistent with it)

- **Embeddings:** the graph is within-sentence window co-occurrence. That is the bad-view kernel 2610.39302 contrasts with good views, even though the recipe's prose describes cross-caption pairs. `F.normalize` on rows destroys both the eigen-structure and the whitening, and the trivial eigenvector is kept.
- **Attention:** an unwhitened SVD of the cross-covariance between x_t and x_{t−1}, so at best a previous-token head. W_V = I, so the attention update isn't fit to anything, and it is added to the residual before the MLP fit.
- **MLP:** the E-step uses full diagonal Mahalanobis distance. The forward pass uses \|w·(z−μ)\| along a single direction with a different temperature. Ridge is fit to features that don't match the EM responsibilities.
- **Readout:** nearest neighbor to a regressed mean embedding suffers from the centroid problem when the next token is ambiguous.

## Decisions / next

- The prototype doesn't test the idea. Don't build on it.
- The README's four-stage design fixes each point. The recipe author was asked for a revision → [002](002-recipe-prototype-v2.md).
