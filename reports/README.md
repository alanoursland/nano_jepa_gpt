# Development reports

One report per attempt, numbered in order and never rewritten after the fact. If a later attempt overturns an earlier conclusion, the new report says so and links back. The old report stays as it was.

| # | Date | Attempt | Outcome |
|---|---|---|---|
| [000](000-kickoff-literature.md) | 2026-11-06 | Project kickoff and literature review | Framing: JEPA objective + closed-form "statistical compilation" of a nanoGPT |
| [001](001-recipe-prototype-v1.md) | 2026-11-06 | Recipe prototype v1 (Gemini) | ❌ Crashes as written. When patched, MSE is non-monotone, embeddings aren't whitened, generation loops |
| [002](002-recipe-prototype-v2.md) | 2026-11-06 | Recipe prototype v2 (Gemini's repair) | ⚠️ Whitening and monotone MSE fixed. Attention is uniform; worse than a bigram table on the training set |
| [003](003-plan-revision-after-review.md) | 2026-11-06 | Plan revision after external review (decision record) | Corrected 7 of our own overstatements; accepted/rejected Gemini's fixes; added baseline set B, the E-step/forward gate, same-architecture E2 |
| [004](004-baseline-set-b.md) | 2026-11-05 | Baseline set B on TinyStories | KN-5 2.246 val nats/tok is the bar. Unregularized spectral embedding < random features; regularized ≈ random. One mixture block +0.09; EM ≈ k-means++ seeding. Gate passes |

## Template

```markdown
# NNN — <attempt name>

- **Date:** YYYY-MM-DD
- **Commit:** <hash of the code that produced the numbers>
- **Code:** <path(s)>
- **Reproduce:** `<exact command>`
- **Environment:** Python x.y, torch x.y (CPU/GPU), data version

## Hypothesis
What we expected and why.

## Setup
Data (size, split), model size, what was fit/trained, what was measured.

## Results
Numbers, with the baselines they need to be read against. Say whether each number is train or held-out.

## Diagnosis
Why it came out this way. Separate what was verified from what is suspected.

## Decisions / next
What we keep, what we drop, what the next attempt is.
```
