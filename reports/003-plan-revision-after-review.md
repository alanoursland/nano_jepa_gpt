# 003 — Plan revision after external review

- **Date:** 2026-11-06
- **Commit:** see git log (README changes in this commit)
- **Type:** decision record, not an experiment

Reports 001–002 were reviewed by two other models (Gemini, author of the recipe, and ChatGPT). This report records which points we accepted and what changed. Nothing here is measured. It changes the plan and corrects earlier wording.

## Corrections to our own earlier claims

| Earlier claim (README / chat) | Correction | Source |
|---|---|---|
| "The core bet holds up" | Overstated. The ingredients *motivate an experiment*; they don't establish that independently fitted layers compose. | ChatGPT |
| x_t / x_{t−1} CCA "can only produce a previous-token head" | Overstated. Attention still ranges over the whole context at inference. The real problem is that the fitted metric isn't aimed at useful routing. | ChatGPT |
| "In a proper Gaussian likelihood the log-det term does that job [volume control]" | Wrong. Log-det makes density comparisons correct but does not prevent singular covariances or duplicate components. Variance constraints and decorrelation are separate requirements. | ChatGPT |
| Within-sentence co-occurrence is "exactly" the paper's bad-view kernel | Not derived. It's a same-document kernel of the bad-view kind. | ChatGPT |
| Compiling all of TinyStories "should take minutes" | Unsupported. EM needs a pass per iteration; each layer needs fresh activations; HᵀH is O(NK²); eigensolves and attention add more. Measure it. | ChatGPT |
| Plan: good-view kernel on Flickr30k vs. bad-view on TinyStories | Confounded: domain, size and pairing all change at once. Both kernels must be compared on the same caption corpus. | ChatGPT |
| Plan: E2 compares against standard nanoGPT | Confounds architecture with construction. The decisive comparison is statistical vs. random init of the **same** architecture. | ChatGPT |

## Proposed fixes, and what we accepted

| Proposal (Gemini) | Verdict | Why |
|---|---|---|
| Regress W_Q, W_K against the future residual | Goal accepted, mechanism rejected | Attention is nonlinear in W_Q, W_K, so there is no ridge solution. README now lists target-aware alternatives (target responsibilities + metric fitting; residual CCA as a heuristic; gradient steps on Q/K only, labelled as such). |
| Add-α smoothing of p before 1/√p | Rejected as stated | Whitening needs p to be the degree measure of the decomposed graph. Smooth the graph, then recompute degrees. (Also: in 002 the zero-count tokens were our own artifact from building the vocab before truncating. The original prototype didn't have them.) |
| PageRank-style background term for connectivity | Accepted with caveats | It changes the graph's meaning and must be implicit (rank-1 in the matvec) to stay sparse. Explicit component handling is the default; background is an ablation. |
| Log-det prevents prototype collapse | Rejected | See corrections table. |
| Spectral conditional-density readout | Accepted as an option | Truncation can produce negative values. Count them and report the correction used. |
| Ridge-on-residual "guarantees monotonic error" | True only on the fit set | Not evidence of generalization. |

## Plan changes

1. **New baseline set B before anything else:** fixed splits, an n-gram model, spectral embedding → readout with no layers, and one internally consistent mixture block. These are the cheapest tests of whether the construction adds anything.
2. **Gate:** a test asserting that E-step and deployed-forward responsibilities are identical, before any compiled-model number is interpreted.
3. **E1** measures time and memory per stage.
4. **E2** is statistical vs. random init of the same custom architecture. Standard nanoGPT (E0) is context only.
5. **E3** compares kernels on the same caption corpus.

## Not accepted / still open

- Neither reviewer's assessment is evidence. The next report has to be a measured result on real data.
