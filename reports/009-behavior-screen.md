# 009 — Behavior screen: was/were agreement and object location (E0)

- **Date:** 2026-11-07
- **Commit:** working tree (uncommitted: `interpretability/`, `tests/test_behavior.py`, `tests/test_hooks.py`)
- **Code:** `interpretability/tasks.py`, `interpretability/behavior.py`; patching: `interpretability/hooks.py`, `interpretability/interventions.py`, `interpretability/agreement_patching.py`
- **Reproduce:** `python -m pytest -q`; `python -m interpretability.behavior` → `runs/009/screen.json`, `runs/009/items.jsonl` (every item with both models' margins); `python -m interpretability.agreement_patching --model d384_l6` (and `d512_l8`) → `runs/009/patching_<model>.json`
- **Environment:** as 007; fp32 forward, no hooks. Scoring both models takes a few seconds.
- **Plan:** `notes/linguistic-interpretability-plan.md`, Phase 0 "hook-free feasibility screen". All items here are **discovery data**: they choose tasks, they don't confirm anything.

## Hypothesis

Before building interpretability tooling, check which candidate abilities the E0 models actually have. The plan's provisional gate is accuracy ≥ 0.80 with a group-bootstrap 95% lower bound > 0.70, and a real improvement over the strongest shortcut.

## Setup

**Agreement (200 items, 50 groups):** "The dog(s) near the tree(s)" → ` was` / ` were`.
- Each group is one subject/distractor noun pair in all four number crossings (S_S, S_P, P_S, P_P).
- 18 noun pairs, all single tokens in both numbers; 6 prepositions; 4 preambles (including none).
- Shortcuts: nearest noun scores 0.5 overall and 0 on the conflicting cells (S_P, P_S); "always was" scores 0.5.

**Location (400 items, 100 groups):** four levels, each continued in two query forms:
- **Levels:**
  - place in one of two containers;
  - one move;
  - one move then irrelevant filler;
  - two moves among three containers (foil = the previous location).
- **Query forms:**
  - *fact*: "Now the ball was in the";
  - *search*: "Later, Lily wanted the ball, so Lily looked in the", searched by the same person who moved it.
- **Counterbalancing:** answer and foil containers are swapped within each group. The phrasing alternates so the last-mentioned container is the answer in half the groups (13 of 25 per level, so the recency shortcut scores 0.52).

**Scoring:** margin = log P(correct) − log P(foil), both single tokens; accuracy = share of positive margins; 95% intervals from 2,000 bootstrap resamples of whole groups. Boundary audit: tokenizing prefix + continuation jointly gives the scored tokens in all 600 items.

## Results

Accuracy [95% group-bootstrap interval], mean margin in nats.

| cell | d384_l6 | d512_l8 |
|---|---|---|
| agreement S_S | 1.00 [1.00, 1.00] +4.6 | 1.00 [1.00, 1.00] +3.7 |
| agreement P_P | 1.00 [1.00, 1.00] +5.1 | 1.00 [1.00, 1.00] +3.9 |
| agreement P_S (plural subject, singular distractor) | 0.26 [0.14, 0.38] −1.5 | 0.48 [0.34, 0.62] −0.0 |
| agreement S_P (singular subject, plural distractor) | **0.02** [0.00, 0.06] −2.5 | **0.12** [0.04, 0.22] −1.9 |
| **agreement, conflicting cells** | **0.14** [0.08, 0.20] | **0.30** [0.22, 0.38] |
| location place / fact | 0.62 [0.54, 0.70] | 0.72 [0.62, 0.82] |
| location place / search | 0.66 [0.58, 0.76] | 0.48 [0.38, 0.58] |
| location move / fact | 0.60 [0.52, 0.68] | 0.70 [0.62, 0.80] |
| location move / search | 0.42 [0.34, 0.48] | **0.82 [0.72, 0.90]** (passes the gate) |
| location move + filler / fact | 0.36 [0.28, 0.44] | 0.52 [0.44, 0.60] |
| location move + filler / search | 0.38 [0.30, 0.46] | 0.70 [0.62, 0.80] |
| location two moves / fact | 0.44 [0.38, 0.50] | 0.56 [0.48, 0.64] |
| location two moves / search | 0.54 [0.50, 0.60] | 0.64 [0.56, 0.72] |

Location accuracy pooled over levels, by whether the last-mentioned container is the answer or the foil:

| | d384 fact | d384 search | d512 fact | d512 search |
|---|---|---|---|---|
| recency on answer | 0.54 | 0.51 | 0.69 | 0.70 |
| recency on foil | 0.47 | 0.49 | 0.55 | 0.62 |

Conflicting-cell agreement accuracy by preposition:
- d384: 0.06–0.19 (lowest "behind");
- d512: 0.17 ("near") to 0.44 ("with").

## Diagnosis

1. **Both models do nearest-noun agreement, not subject agreement.**
   - With matching numbers they're perfect, with large margins. With conflicting numbers they follow the distractor: 86% of the time for d384, 70% for d512.
   - This is the attraction error, and the mean margins on the conflicting cells are negative. The structural-subject task fails the gate in both models.
   - d512 is less attracted than d384, so size helps somewhat.
2. **The attraction is asymmetric, the same way as in humans.** A plural distractor captures the verb far more than a singular one (S_P 0.02/0.12 vs P_S 0.26/0.48). Human agreement attraction is likewise driven by plural attractors. In our models the asymmetry could also come from a baseline bias toward ` were` after plural nouns, or from token frequency; the plan's R4 marked-plural hypothesis is the thing to test. Not tested here.
3. **Location tracking: d384_l6 doesn't do it; d512_l8 partly does.**
   - d384 is at chance or below on every level.
   - d512 is above chance on most cells. It passes the gate only on move/search (0.82; 25 groups, exploratory).
   - d512 leans on recency: 0.69–0.70 when the last mention is the answer vs 0.55–0.62 when it's the foil. Still above the shortcut's 0.5 even against recency.
4. **The search query has its own confound.** d512 does well on move/search but is at chance on the simplest search cell (place/search, 0.48), while place/fact is 0.72. A plausible cause is TinyStories' lost-object trope: characters often "looked in the" wrong place first. This is the interface problem the plan warns about. The fact and search forms shouldn't be pooled.
5. **What is solid behavior:** agreement with the nearest noun. On the conflicting cells, the nearest-noun prediction wins 86% (d384) and 70% (d512), and on matching cells both models are perfect. That's a robust, well-defined behavior with a known answer, which the plan allows as a failure-mechanism study.

## Results: first patching sweep on the attraction behavior (exploratory)

**Instrumentation** (`interpretability/hooks.py`):
- An explicit-attention forward pass. On both real checkpoints it agrees with `model(x)` to within 4.2e-5 in the logits (fp32, 8 × 200 random tokens).
- Tested on a small CPU GPT (`tests/test_hooks.py`):
  - instrumented logits equal `forward`; a no-op patch at every site leaves logits bit-identical;
  - attention is causal and normalized; head outputs reconstruct the attention output;
  - patching position t never changes logits before t;
  - full-residual patching reproduces the donor; the last-block residual sweep has its exact known effects.

**Pairs:** 60 groups, a new seed (1); no preamble and one-token prepositions, so roles are token-aligned:
- positions: 0 EOT, 1 The, 2 subject, 3 prep, 4 the, 5 distractor, where the verb is predicted;
- metric: logit(` were`) − logit(` was`) at position 5;
- each patch replaces one (block input, position) residual, or one head's output at all positions, with the donor's.

**d384_l6:**

| contrast | total effect (donor − base) | where it sits |
|---|---|---|
| distractor number (S_S ← S_P) | +6.57 | at the distractor position in every layer, embedding to final: it is the current token. Heads move little of it (L3H1 +0.88, L3H0 +0.45) |
| subject number (S_P ← P_P) | +2.54 | at the subject position through block 3 (+2.34 at L3 input), split by block 4 (+1.62 subject / +0.83 verb position), and at the verb position from block 5 on (+2.64) |

**One head carries most of the subject's number to the verb.**
- Patching block 4, head 2 alone gives +1.98 of the +2.54 (78%).
- From the verb position, that head puts 0.42 of its attention on the subject, against 0.04 on the distractor.
- The reverse-direction contrasts are mirror images: −6.57, −2.54, L4H2 −2.00.

**d512_l8:** the same picture, but the subject's number moves gradually through blocks 3–7 (+0.74, 1.41, 1.89, 2.18 at the verb position), spread over several heads. The top heads are L4H1 +0.61, L5H1 +0.49, L3H6 +0.26 and L6H6 +0.22, out of +2.12. The distractor effect is +5.31.

**Reading (level C for the single-site effects, not yet M):**
- In d384_l6 the verb's number is roughly a sum of two signals: local evidence from the noun just read (about 6.6 nats of logit difference) and the subject's number transported mainly by L4H2 (about 2.5).
- Attraction is then the local term outweighing the transported one. That fits the behavior: the distractor wins on conflicting cells.
- d512_l8 transports more redundantly and is less attracted (0.30 vs 0.14 correct). Whether the redundancy causes the improvement isn't tested.

**Not yet established:**
- whether L4H2 is *necessary* (an ablation, not just a donor patch);
- whether its query/key selects "subject" or just "first noun" or "position 2" (same-length prompts confound these);
- held-out prepositions, preambles and longer distractor phrases;
- whether the 6.6 vs 2.5 imbalance predicts per-item errors.

These are the next tests, on fresh items.

## Decisions / next


- **The structural-agreement mechanism study is blocked at the behavior gate.** The plan's next step for a failed task is checking the interface. Candidates:
  1. distance without an attractor ("The dogs outside were", "The dogs there were"), which separates "can't agree across distance" from "pulled by a noun";
  2. the singular/plural baseline bias at the verb, measured by the margin after the noun alone ("The dogs" → were);
  3. relative clauses only if (1) passes.
- **The first mechanism target for validating the tooling: nearest-noun (attraction) agreement in d384_l6.** It's robust, and the answer is known, so it tests the hooks and patching on a mechanism we can check. It's labeled as a study of the model's actual rule, not of structural agreement.
- **Location:** d512_l8 move/fact and move/search are worth expanding to 100+ groups with new templates. d384_l6 has no location behavior to study at this scale, so it's a capability boundary, not a mechanism comparison. That matters for E1: E1 runs are d384_l6, so a location effect would have to show up as E1 rising above chance.
- **Step 3 is done:** hooks and the patching harness are built and tested, and a first sweep has run (above).
- **Next for the attraction study:**
  1. ablate L4H2 (mean and resample) on fresh items;
  2. separate subject from first-noun and position-2 with fronted material and "The dog's friend near the trees";
  3. test whether the per-item ratio of local to transported signal predicts errors;
  4. replicate on held-out prepositions and preambles.
