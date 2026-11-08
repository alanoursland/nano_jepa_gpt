# 009 — Behavior screen: was/were agreement and object location (E0)

- **Date:** 2026-11-07
- **Commit:** working tree (uncommitted: `interpretability/`, `tests/test_behavior.py`, `tests/test_hooks.py`, `tests/test_ablation.py`; query/key: `interpretability/agreement_qk.py`)
- **Code:** `interpretability/tasks.py`, `interpretability/behavior.py`; patching: `interpretability/hooks.py`, `interpretability/interventions.py`, `interpretability/agreement_patching.py`; ablation and role tests: `interpretability/agreement_ablation.py`
- **Reproduce:** `python -m pytest -q`; `python -m interpretability.behavior` → `runs/009/screen.json`, `runs/009/items.jsonl` (every item with both models' margins); `python -m interpretability.agreement_patching --model d384_l6` (and `d512_l8`) → `runs/009/patching_<model>.json`; `python -m interpretability.agreement_ablation --model d384_l6 --k 1` (and `--model d512_l8 --k 4`) → `runs/009/ablation_<model>.json`; `python -m interpretability.agreement_qk --model d384_l6 --heads L4H2` (and `--model d512_l8 --heads L4H1 L5H1`) → `runs/009/qk_<model>.json` (logs alongside)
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

**Open questions after this sweep** (answered in the next section):
- whether L4H2 is *necessary* (an ablation, not just a donor patch);
- whether its query/key selects "subject" or just "first noun" or "position 2" (same-length prompts confound these).

Still open: held-out prepositions, preambles and longer distractor phrases; whether the 6.6 vs 2.5 imbalance predicts per-item errors.

## Results: ablation and role tests (exploratory)

**Design** (`interpretability/agreement_ablation.py`):
- **Heads tested:** the top heads of the seed-1 subject patching sweep above, chosen before seeing these data. d384_l6: L4H2. d512_l8: L4H1, L5H1, L3H6, L6H6, ablated together.
- **Items:** fresh, seed 2, 120 groups per template; ablation references use seed 3. One-token prepositions, no preamble.
- **Templates:** verb predicted after the last token. Each noun's number is crossed singular/plural within a group.
  - *base*: "The {s} {p} the {d}", with the subject at position 2 (counting EOT as 0), the first noun.
  - *clause*: "When the {f} came, the {s} {p} the {d}". The subject moves to position 7 and an earlier noun f comes first.
  - *possessive*: "The {f}'s {s} {p} the {d}". The first noun is the possessor and the subject is the head noun. Confound: the marker ("'s" vs "'") also changes with f's number.
- **Effect of a noun:** mean of logit(were) − logit(was) with that noun plural minus singular, averaged over the other nouns; ± is the SE over groups.
- **Ablations:** the head's output is replaced, at all positions or at the verb position only, in one of two ways:
  - *mean*: its per-position mean over a balanced reference set;
  - *resample*: its output on a random reference prompt, averaged over 10 draws.
  - The two ablations and both position choices agree within 0.1 everywhere, so the table shows mean ablation at all positions.

**d384_l6, L4H2:**

| | base | clause | possessive |
|---|---|---|---|
| clean effect: first noun f | – | +0.28 ± 0.03 | +1.52 ± 0.06 |
| clean effect: subject s | +2.75 ± 0.10 | +2.98 ± 0.09 | +1.59 ± 0.07 |
| clean effect: distractor d | +6.34 ± 0.14 | +7.30 ± 0.13 | +6.18 ± 0.14 |
| L4H2 attention from verb: f / s / d | – / 0.42 / 0.05 | 0.12 / 0.39 / 0.05 | 0.28 / 0.26 / 0.04 |
| L4H2 patch carries: f / s | – / +1.73 | +0.35 / +1.65 | +1.09 / +0.91 |
| subject effect after ablating L4H2 | +1.01 (−63%) | +1.32 (−56%) | +0.67 (−58%) |
| distractor effect after ablation | +6.20 | +7.15 | +6.04 |
| conflicting-cell accuracy, clean → ablated | 0.12 → 0.04 | 0.12 → 0.03 | 0.11 → 0.07 |

- **Necessity:** L4H2 is necessary for most of the subject's effect on the verb, and it is the only head that matters this much.
  - Single-head mean ablation of all 36 heads on the base template: L4H2 removes 1.74 of the 2.75. The next is L3H5 at 0.58; every other head is under 0.25.
  - Ablating L4H2 only at the verb position does as much as ablating it everywhere, so it acts at the verb: it is the read, not something upstream.
  - The distractor effect barely moves (−0.1). So L4H2 carries the earlier noun's number and isn't part of the local signal.
  - About 1.0 of the subject effect survives ablation, so the head isn't the whole path.
- **Not position 2:** in *clause*, where the subject sits at position 7, L4H2 still attends to it (0.39) and carries its number (+1.65).
- **Not simply the first noun:** in *clause*, the earlier noun gets 0.12 attention, carries +0.35 through L4H2, and barely moves the verb (+0.28).
- **Not the syntactic head of the subject phrase either:**
  - In *possessive*, the verb is as sensitive to the possessor as to the head noun (+1.52 vs +1.59). L4H2 splits its attention evenly (0.28 / 0.26) and carries both (+1.09 / +0.91).
  - Part of the possessor effect may come from the marker token, so this needs a marker-free control.
  - The model, and the head, treat "boy's dogs" as two candidate nouns in the subject phrase, not as head plus modifier.
- **Reading:**
  - L4H2 behaves like "attend from the verb slot to the noun(s) of the current clause's subject phrase, before the prepositional phrase", and copies their number.
  - It skips the subordinate-clause noun and the distractor. It does not pick out the syntactic head.
  - This is level C (causal necessity at one site on two shifted templates), not yet M: the query/key features that make it skip the distractor and the clause noun aren't identified.

**d512_l8, four heads jointly** (base / clause / possessive):
- Subject effect clean: +2.97 / +2.60 / +1.66. After ablating the four heads: +0.84 / +0.80 / +0.61, a drop of 72% / 69% / 63%.
- The single-head sweep agrees with the seed-1 choice: L4H1 removes 0.89 and L5H1 0.54, then L3H6 0.27, L6H6 0.26 and L2H7 0.17.
- The roles are not as clean as in d384:
  - L4H1 also attends to the distractor (0.26–0.28) and carries +0.78–0.90 of its effect.
  - Ablating the set lowers the distractor effect from +4.49 to +3.58 and costs accuracy on matching cells (S_S 1.00 → 0.93).
  - L5H1 is the nearest analogue of d384's L4H2: subject 0.49, distractor 0.06 in *base*.
- *clause* and *possessive* give the same pattern as d384: the clause noun is ignored (f +0.22) and the possessor counts as much as the head noun (+1.64 vs +1.66).
- The base-template conflicting accuracy here is P_S 0.62 and S_P 0.05. It's higher than the screen's P_S 0.48 because these items have no preamble and only one-token prepositions.

## Results: marker-free possessor control and L4H2 query/key (exploratory)

**How to read positions.** This follows the hyperdiagram project's convention (`sentence_hyperdiagrams/notes/backward_annotation.md`, `data_model.md`):
- A linking label sits on the right edge of its constituent and points back to a *label* on an earlier token, not to a word. For example, "SUBJECT NOUN ARTICLE 3" sits on the noun, and the PP's label sits on its last noun.
- So the state at a position by layer 4 can hold features about its neighbours.
- That's why the tests below ask *which positions' states* carry a noun's number and what makes the head select a position. They don't assume a word is read at its own position.

**Templates added to `agreement_ablation.py`:**
- *poss_irregular*: "The {child|children}'s {s} {p} the {d}", and the same with person/people. The marker is "'s" in both numbers.
- *poss_pronoun*: "{His|Her / Their} {s} {p} the {d}". The possessor's number is on a pronoun, with no marker.

| d384_l6 | possessive ("'s" / "'") | poss_irregular (same "'s") | poss_pronoun |
|---|---|---|---|
| clean effect: possessor f | +1.52 | +1.21 ± 0.08 | +0.16 ± 0.04 |
| clean effect: subject s | +1.59 | +1.81 ± 0.08 | +1.86 ± 0.09 |
| L4H2 attention from verb: f / s / d | 0.28 / 0.26 / 0.04 | 0.26 / 0.29 / 0.03 | 0.25 / 0.35 / 0.06 |
| after ablating L4H2: f / s | +0.45 / +0.67 | +0.19 / +0.78 | +0.22 / +0.71 |

d512_l8 shows the same pattern. The possessor's clean effect is +1.74 for poss_irregular vs +0.29 for poss_pronoun.

**Possessor control.**
- Possessor number counts without a marker change: "children's dogs" pushes toward *were* almost as much as "dogs" itself. L4H2 carries 84% of that (+1.21 → +0.19).
- So the earlier possessive result is not a marker artifact. The model treats a full-noun possessor as a second candidate for the subject's number. A possessive pronoun's number (His/Their) barely counts.

**Value side** (L4H2's value vector patched at one source position, with a donor that differs only in one noun's number):

| d384_l6 | at the noun's own position | at the next token | elsewhere |
|---|---|---|---|
| subject s, base | +1.08 | +0.17 ("near") | 0 |
| subject s, clause | +1.21 | +0.09 | 0 |
| possessor f, poss_irregular | +0.56 | +0.11 ("'s") | ≤ 0.03 |
| possessor f, poss_pronoun | +0.25 ("His") | −0.31 (at "cat") | 0 |

- A noun's number enters the head mostly from the noun's own position, with a smaller copy on the next token. The next token is where a linking label would sit.
- The pronoun case is the clearest "label near the word": the head reads the pronoun's number at the *following noun's* position, with the opposite sign.
- The single-position value patches add up to less than the whole-head patch (base 1.25 vs 1.73). The rest comes from the subject's number also changing the attention pattern.

**Key side:** what makes L4H2 attend to s and not d or the clause noun.
- The head's input residual is an exact sum of the token embedding, the position embedding, and each earlier head and MLP (tested).
- *Mean ablation* of any one component inside the keys moves attention by ≤ 0.04. That ablation is the wrong test: a per-position mean over the same template still says "a noun is here", so it can't remove role information.
- *Swap test:* exchange one component's contribution between the two role positions inside this head's keys only. The table gives the change in attention to s:

| d384_l6 L4H2 | whole residual | token emb. | position emb. | largest components |
|---|---|---|---|---|
| base, s ↔ d | −0.37 (0.42 → 0.05: flips) | +0.00 | +0.00 | L3 MLP −0.15, L1H5 +0.14, L2 MLP −0.11, L2H3 −0.09 |
| clause, s ↔ d | −0.34 | +0.00 | +0.01 | L2H3 −0.12, L1H5 +0.10, L3H2 −0.10 |
| clause, s ↔ clause noun f | −0.26 (flips) | +0.00 | +0.01 | L1H5 −0.17, L0 MLP −0.08, L3H5 +0.07 |
| poss_irregular, s ↔ f | −0.04 (keys look alike) | +0.00 | −0.01 | components cancel |

- **Selection is by contextual state, not by the word or its position.** Swapping the whole layer-4 state between subject and distractor moves the attention with it. Swapping only the token embedding or only the position embedding does nothing.
- So L4H2 keys on features that layers 0–3 wrote at each position: labels, in your terms.
- These features are distributed. No single component moves attention by more than 0.17. The MLPs in blocks 2–3 and heads L2H3, L2H0 and L3H2 mark the subject position; L1H5 pulls the other way.
- The clause noun is rejected by different components (L1H5, the block-0 MLP) than the distractor (the block 2–3 MLPs).
- The possessor and the head noun get near-identical keys. That matches the behavior: the model has no "head of the noun phrase" feature that this head can see.

**Query side:** mean-ablating any one component inside the verb position's query changes attention by ≤ 0.02. That's the same per-position-mean limitation, so the query isn't tested yet.

**d512_l8:**
- **L5H1** behaves like d384's L4H2. Swapping the whole state between s and d moves 0.43 of attention; the token and position embeddings move none.
- **L4H1** splits attention between the subject and the current token. In the possessive templates its keys at s and d look alike: a whole-state swap moves only 0.01–0.03.
- In both heads the selection again comes from contextual components, mainly the block 2–3 MLPs and L2H1/L2H4, not from either embedding.

**Reading:**
- L4H2 selects positions whose state carries a "noun in the main subject phrase, before the PP" feature. That feature is built by several components in layers 0–3.
- The verb then reads the number stored in those positions' states.
- A full-noun possessor gets the same feature as the head noun, so it competes. A pronoun possessor and a subordinate-clause noun don't.
- The candidate is now one level more specific, but it's still level C: the features are identified only as sums of components, not as named directions.

## Decisions / next


- **The structural-agreement mechanism study is blocked at the behavior gate.** The plan's next step for a failed task is checking the interface. Candidates:
  1. distance without an attractor ("The dogs outside were", "The dogs there were"), which separates "can't agree across distance" from "pulled by a noun";
  2. the singular/plural baseline bias at the verb, measured by the margin after the noun alone ("The dogs" → were);
  3. relative clauses only if (1) passes.
- **The first mechanism target for validating the tooling: nearest-noun (attraction) agreement in d384_l6.** It's robust, and the answer is known, so it tests the hooks and patching on a mechanism we can check. It's labeled as a study of the model's actual rule, not of structural agreement.
- **Location:** d512_l8 move/fact and move/search are worth expanding to 100+ groups with new templates. d384_l6 has no location behavior to study at this scale, so it's a capability boundary, not a mechanism comparison. That matters for E1: E1 runs are d384_l6, so a location effect would have to show up as E1 rising above chance.
- **Step 3 is done:** hooks and the patching harness are built and tested, and a first sweep has run (above).
- **Attraction study, done:**
  - the L4H2 ablation and the position-2 / first-noun tests;
  - the marker-free possessor control and the L4H2 value/key analysis (above).
- **Attraction study, next:**
  1. name the key feature: fit a direction separating subject from distractor keys on one template, check it on a held-out template, then test it with DAS or steering. Query side: a swap test between the verb and a non-verb position;
  2. test whether the per-item ratio of local to transported signal predicts errors;
  3. replicate on held-out prepositions, preambles and longer distractor phrases.
