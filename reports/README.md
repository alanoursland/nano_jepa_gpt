# Development reports

One report per attempt, numbered in order and never rewritten after the fact. If a later attempt overturns an earlier conclusion, the new report says so and links back. The old report stays as it was.

| # | Date | Attempt | Outcome |
|---|---|---|---|
| [000](000-kickoff-literature.md) | 2026-11-06 | Project kickoff and literature review | Framing: JEPA objective + closed-form "statistical compilation" of a nanoGPT |
| [001](001-recipe-prototype-v1.md) | 2026-11-06 | Recipe prototype v1 (Gemini) | ❌ Crashes as written. When patched, MSE is non-monotone, embeddings aren't whitened, generation loops |
| [002](002-recipe-prototype-v2.md) | 2026-11-06 | Recipe prototype v2 (Gemini's repair) | ⚠️ Whitening and monotone MSE fixed. Attention is uniform; worse than a bigram table on the training set |
| [003](003-plan-revision-after-review.md) | 2026-11-06 | Plan revision after external review (decision record) | Corrected 7 of our own overstatements; accepted/rejected Gemini's fixes; added baseline set B, the E-step/forward gate, same-architecture E2 |
| [004](004-baseline-set-b.md) | 2026-11-05 | Baseline set B on TinyStories | KN-5 2.246 val nats/tok is the bar. Unregularized spectral embedding < random features; regularized ≈ random. One mixture block +0.09; EM ≈ k-means++ seeding. Gate passes |
| [005](005-spectral-first-layer.md) | 2026-11-06 | Spectral first layer + linear head, Part A: width sweep | Spectral (r=10) beats random by 0.6 nats at k=8, shrinking to a tie at k=256: a real ~2× width compression at small k. B2b still falling at k=256, so 3.34 is not an additive ceiling (corrected in-report). Part B (one-hot ceiling, CCA layer, JEPA heads) pending |
| [006](006-project-reframing.md) | 2026-11-06 | Project reframing (decision record) | Main line becomes a small GPT trained from scratch (E0) plus a JEPA auxiliary loss (E1), judged by held-out CE and a coherence–unpredictability frontier. The statistical compiler moves to a research track (`notes/`) |
| [007](007-e0-small-gpt.md) | 2026-11-06 | E0: small GPT trained from scratch | d512_l8 (27.5M) 1.257 val nats/tok, d384_l6 (12.4M) 1.366; both ~1 nat under KN-5 and still improving. Sampling eval: GPT dominates KN-5 on the coherence–novelty frontier, matches real-text statistics at T ≈ 0.8–1.0, doesn't copy fit; coherence limited by semantic slips. Blind reading pending. **Corrected:** 30% of val stories are exact fit copies; on unseen val 1.281 / 1.386, KN-5 2.465 (GPT lead grows) |
| [008](008-e1-design-jepa-and-representation.md) | 2026-11-06 | E1 design: JEPA for representation, and how to measure it (design record) | Goal is a better internal representation. Literature read: LLM-JEPA needs paired views, STP fine-tuning only, NextLat (latent prediction toward belief states) fits from-scratch. Plan: probe suite + circuits on E0, then NextLat / EMA-span / STP / multi-token control on d384_l6 with a second E0 seed. Step 1 done: future-token and story-progress probes separate trained from untrained models; name probes don't (an untrained network matches them), so the E1 criterion was revised before any E1 run. **Corrected** after review (dup test stories, position shortcut in to_end, ending leak, protocol mismatch); criterion v3: fixed layers, 3 seeds per arm. **Corrected E0 baseline** (seed 0, d384 L4): fut_8 0.251, to_end over position +0.273; the untrained model gets 0.059 and −0.004. **NextLat implemented** (`nextlat.py`, `--aux nextlat`); measured cost +35% on a full d = 1 run. **First NextLat runs (seed 0):** λ = 0.1 matches E0 CE; layer-4 primary probes +0.015 / +0.023, at the one-seed noise line; layer 6 fut_8 +0.077. λ = 1 shifts probes more but is 0.046 worse on val_unseen. **3 seeds, λ = 0.1 meets criterion v3:** L4 fut_8 +0.026 (3.1 SE), to_end +0.021 (3.2 SE), val_unseen −0.003; L6 fut_8 +27%. **Multi-token control (3 seeds) meets it too** (L4 +2.9 / +3.4 SE); NextLat vs control at L4 isn't separable, so the L4 gain is a future-prediction-loss effect. At L6 NextLat is ahead at fut_4–16 (+9–10 SE) and to_end (+8 SE). All one epoch |
| [009](009-behavior-screen.md) | 2026-11-07 | Behavior screen (was/were agreement, object location), patching, ablation, query/key | Both E0 models do **nearest-noun** agreement (conflicting cells 0.14 / 0.30 correct). In d384, mean-ablating L4H2 removes 56–63% of the subject-number effect on the verb; the possessor's number also counts with the marker held constant. Bounded claim, level C, discovery data only. **Location: nothing passes the shortcut-aware gate**; last placement solves the original items, and d512 drops below chance where it misleads. Corrected after review |
| [010](010-llm-jepa-summary-story-data.md) | 2026-11-08 | LLM-JEPA adapted to summary–story pairs: the data | TinyStoriesInstruct parsed: 2.48M records, nearly all with summary + story. 93% of our fit stories have a summary. Instruct's own split doesn't follow ours (it holds 94% of our val), so pairs are assigned by our split. Planned arms: E0, E0-paired (CE on summary + story), LLM-JEPA (story → summary). **Pilot:** the embeddings are severely concentrated (raw cosine 0.999 for matched and shuffled pairs alike), but after centering they still discriminate pairs (top-1 retrieval of 1,024 after centering). With the authors' read-out (closing EOT), centered retrieval on a no-[PRED] read-out is 0.30 (λ = 1) vs 0.15 for E0-paired. On held-out val pairs (story and summary not in fit): 0.31 vs 0.17 (one seed, 300 steps). **Full epoch, seed 0:** concentration becomes near-total at the JEPA-trained read-outs (off-mean share 0.00001), but not at the story's other states. Held-out no-[PRED] retrieval falls to 0.003 vs 0.097 for E0-paired. Probe differences are small (+0.005 to +0.006 at L4) and unresolved with one seed; CE is 0.009 lower than E0-paired on every split, which needs more seeds; cost 2.0×. **Trajectory (tune, seed 0):** λ = 1's best sampled alignment is at step 800, and it's lost by 5,000. **With stop-gradient**, the final model keeps centered retrieval of 0.45 with [PRED] / 0.34 without, vs 0.08 for E0-paired, at nearly unchanged CE. It's less concentrated, but not monotone (0.51 at step 2,000, 0.05 at 5,000). **3 seeds:** λ = 1 loses alignment in every seed. Stop-gradient's final [PRED] retrieval is 0.45–0.74 vs 0.08–0.14 for E0-paired. Its no-[PRED] gain holds in 2 of 3 seeds, and its trajectory is unstable. Neither JEPA arm moves the layer-4 probes by more than 2 SE. CE differences are about 1 SE (λ = 1 −0.005 ± 0.004). **Volume-control pilot** (variance + decorrelation, weight 0.01, seed 0, 2,000 steps): retrieval 0.98 on both read-outs where λ = 1 loses the no-[PRED] one (0.014), at no visible CE cost. **But TF-IDF word overlap alone scores 0.97–0.99 on the same pairs,** so this test can't show anything beyond lexical overlap, and it doesn't show the model is using word overlap either. VC's gain in effective rank (233 vs 35) stands; durability and what information it preserves are open. **Contrast set** (30 hand-checked stories in 15 reversal pairs whose summaries share their tokens; seed 0, step 2,000): every read-out is at chance, VC included (0.50 centered, 3 pairs both right, 3 both wrong). E0-paired is at chance too, so there's no positive control yet |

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
