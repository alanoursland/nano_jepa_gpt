# 009 — Behavior screen: was/were agreement and object location (E0)

- **Date:** 2026-11-07
- **Commit:** working tree (uncommitted: `interpretability/`, `tests/test_behavior.py`, `tests/test_hooks.py`, `tests/test_ablation.py`; query/key: `interpretability/agreement_qk.py`)
- **Code:** `interpretability/tasks.py`, `interpretability/behavior.py`; patching: `interpretability/hooks.py`, `interpretability/interventions.py`, `interpretability/agreement_patching.py`; ablation and role tests: `interpretability/agreement_ablation.py`
- **Reproduce:** `python -m pytest -q`; `python -m interpretability.behavior` → `runs/009/screen.json`, `runs/009/items.jsonl` (every item with both models' margins); `python -m interpretability.agreement_patching --model d384_l6` (and `d512_l8`) → `runs/009/patching_<model>.json`; `python -m interpretability.agreement_ablation --model d384_l6 --k 1` (and `--model d512_l8 --k 4`) → `runs/009/ablation_<model>.json`; `python -m interpretability.agreement_qk --model d384_l6 --heads L4H2` (and `--model d512_l8 --heads L4H1 L5H1`) → `runs/009/qk_<model>.json` (logs alongside)
- **Environment:** as 007; fp32 forward, no hooks. Scoring both models takes a few seconds.
- **Plan:** `notes/linguistic-interpretability-plan.md`, Phase 0 "hook-free feasibility screen". All items here are **discovery data**: they choose tasks, they don't confirm anything.

> **Corrections after two external reviews (2026-11-07).** All verified against the code and saved outputs, then fixed:
> 1. **The location screen couldn't distinguish state tracking from extracting the last placement.** Last placement answers 400/400 of the original items.
>    - Added two counter-shortcut levels and four scored shortcuts.
>    - The gate now requires beating the best shortcut.
>    - No location cell passes in either model, and d512 drops below chance where last placement points to the foil.
> 2. **"d384 has no location behavior" was wrong:** several cells are above chance. Now: no location task passed this screen.
> 3. **Head-role descriptions went beyond the interventions.** Narrowed to a bounded claim, with the stronger "subject selector" reading kept as a competing hypothesis.
> 4. **The two resample ablation numbers:**
>    - "Ablations agree within 0.1 everywhere" holds for d384 but not d512 (up to 0.17).
>    - Resample accuracy is now the mean of per-draw accuracies.
> 5. **The whole-residual key swap is a construction check, not a finding.**
>    - "Near-identical keys" was inferred from attention; now measured directly.
>    - The unexplained patch effect is now decomposed into value-only, pattern-only and interaction.
>    - The pronoun result is two opposing contributions, not exclusion.
>    - Hyperdiagram labels are hypotheses, not findings.
>
>
> **Third review (2026-11-07), also verified and fixed:**
> 6. **Shortcut-agreement scoring counted every wrong shortcut answer as the foil.** First placement in two_moves predicts a third container, which is neither candidate. Agreement now compares the shortcut's prediction with the model's chosen continuation, and out-of-candidate predictions are reported separately (`behavior.py`). This changed the agreement table only, not model or shortcut accuracies.
> 7. **failed_move left the object's location ambiguous.** "Tried to put it in B, but it did not fit" doesn't say the object stayed in A. Both phrasings now say explicitly that the object was left where it was. Only this level was regenerated (the first version is kept in `runs/009/screen_v1.json`, `items_v1.jsonl`).
> 8. **The per-cell location gate can't be passed by construction**, since every cell has a shortcut scoring 1.00. So "no cell passed" shows the cells can't separate the capability from their shortcuts. It is not further evidence that the models lack it.
> 9. **The interaction share was misstated** as "a quarter to a third". It is 27–33% in base and clause and 45–47% in the possessives.
>
> Corrected passages are marked inline.

## Hypothesis

Before building interpretability tooling, check which candidate abilities the E0 models actually have. The plan's provisional gate is accuracy ≥ 0.80 with a group-bootstrap 95% lower bound > 0.70, and a real improvement over the strongest shortcut.

## Setup

**Agreement (200 items, 50 groups):** "The dog(s) near the tree(s)" → ` was` / ` were`.
- Each group is one subject/distractor noun pair in all four number crossings (S_S, S_P, P_S, P_P).
- 18 noun pairs, all single tokens in both numbers; 6 prepositions; 4 preambles (including none).
- Shortcuts: nearest noun scores 0.5 overall and 0 on the conflicting cells (S_P, P_S); "always was" scores 0.5.

**Location (600 items, 150 groups; originally 400 items, 100 groups):** six levels, each continued in two query forms:
- **Levels:**
  - place in one of two containers;
  - one move;
  - one move then irrelevant filler;
  - two moves among three containers (foil = the previous location);
  - *other_object* (added after review): after the move, a different object is put in the old container;
  - *failed_move* (added after review; wording fixed after the third review): the move is only considered and the object is explicitly left in place ("wanted to put the hat in the jar, but the jar was too small, so Tom left the hat where it was"; or "was going to put the hat in the jar, but it was too small for the hat, so Tom did not move the hat").
- **Shortcuts scored per cell:** last-mentioned container, last placement (any object), last placement of the queried object, and first placement of the queried object.
  - The first four levels are solved 100% by last placement.
  - *other_object* defeats last placement and last mention, but not last placement of the queried object, which is also a legitimate retrieval strategy.
  - *failed_move* defeats all three "last" shortcuts, but first placement solves it.
  - So no single shortcut solves every level, but every cell has one that solves it.
- **Query forms:**
  - *fact*: "Now the ball was in the";
  - *search*: "Later, Lily wanted the ball, so Lily looked in the", searched by the same person who moved it.
- **Counterbalancing:** answer and foil containers are swapped within each group. The phrasing alternates so the last-mentioned container is the answer in half the groups (13 of 25 per level, so the recency shortcut scores 0.52).

**Scoring:** margin = log P(correct) − log P(foil), both single tokens; accuracy = share of positive margins; 95% intervals from 2,000 bootstrap resamples of whole groups. Boundary audit: tokenizing prefix + continuation jointly gives the scored tokens in all 800 items.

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
| location move / search | 0.42 [0.34, 0.48] | **0.82 [0.72, 0.90]** (passed the original gate; fails the corrected one, since last placement scores 1.00) |
| location move + filler / fact | 0.36 [0.28, 0.44] | 0.52 [0.44, 0.60] |
| location move + filler / search | 0.38 [0.30, 0.46] | 0.70 [0.62, 0.80] |
| location two moves / fact | 0.44 [0.38, 0.50] | 0.56 [0.48, 0.64] |
| location two moves / search | 0.54 [0.50, 0.60] | 0.64 [0.56, 0.72] |
| location other_object / fact | 0.30 [0.20, 0.40] | 0.36 [0.28, 0.44] |
| location other_object / search | 0.18 [0.10, 0.28] | 0.50 [0.40, 0.60] |
| location failed_move / fact | 0.40 [0.32, 0.48] | 0.44 [0.34, 0.54] |
| location failed_move / search | 0.50 [0.50, 0.50] | 0.42 [0.34, 0.48] |
| location, all six levels | 0.45 [0.42, 0.48] | 0.57 [0.54, 0.61] |

- **The gate now requires beating the best shortcut** (`behavior.summarize`): the confidence interval's lower bound must exceed the best shortcut's accuracy in that cell.
- **No location cell passes in either model.** The best shortcut is 1.00 in every cell and 0.83 pooled.
  - *Corrected:* within a cell this can't happen by construction, so it shows the cells are uninformative, not that the models lack the ability.
  - Pooled over all six levels the gate is passable, since no fixed shortcut exceeds 0.83. Neither model reaches it: lower bounds are 0.42 and 0.54.
- **The first four levels are unchanged.** They are the same items with effectively unchanged scores (58 d512 margins moved by at most 1.2e-5, no choice flipped); the new levels are generated after them.

Location accuracy pooled over all six levels, by whether the last-mentioned container is the answer or the foil. The added levels always put the last mention on the foil, so the "foil" row changed from the first version.

| | d384 fact | d384 search | d512 fact | d512 search |
|---|---|---|---|---|
| recency on answer | 0.54 | 0.51 | 0.69 | 0.70 |
| recency on foil | 0.41 | 0.41 | 0.47 | 0.54 |

How often each model's chosen continuation equals each shortcut's prediction, over all location items. A random binary chooser scores 0.5, except for first placement, where it scores 5/12 ≈ 0.42 because one item in six has neither candidate as its prediction. A model that followed one shortcut exactly would score 1.00 for it.
- *Corrected:* the first version counted a shortcut as agreeing whenever both were wrong, even when the shortcut named a third container.
- First placement names a container that is neither candidate on 17% of items (all of two_moves); those items count as disagreement.

| | last mentioned | last placement | last placement of object | first placement of object |
|---|---|---|---|---|
| d384 fact / search | 0.57 / 0.56 | 0.55 / 0.55 | 0.49 / 0.45 | 0.46 / 0.53 |
| d512 fact / search | 0.58 / 0.55 | 0.62 / 0.62 | 0.57 / 0.62 | 0.43 / 0.31 |

Conflicting-cell agreement accuracy by preposition:
- d384: 0.06–0.19 (lowest "behind");
- d512: 0.17 ("near") to 0.44 ("with").

## Diagnosis

1. **Both models do nearest-noun agreement, not subject agreement.**
   - With matching numbers they're perfect, with large margins. With conflicting numbers they follow the distractor: 86% of the time for d384, 70% for d512.
   - This is the attraction error, and the mean margins on the conflicting cells are negative. The structural-subject task fails the gate in both models.
   - d512 is less attracted than d384, so size helps somewhat.
2. **The attraction is asymmetric, the same way as in humans.** A plural distractor captures the verb far more than a singular one (S_P 0.02/0.12 vs P_S 0.26/0.48). Human agreement attraction is likewise driven by plural attractors. In our models the asymmetry could also come from a baseline bias toward ` were` after plural nouns, or from token frequency; the plan's R4 marked-plural hypothesis is the thing to test. Not tested here.
3. **No location task passes the screening gate in either model, and the screen doesn't separate state tracking from extracting the last placement.** *Corrected after review; the first version said d384 "doesn't do it" and that d512 passes on move/search.*
   - **d384:** above chance on some cells (place/fact 0.62, place/search 0.66, move/fact 0.60) and below chance on others. That's exploratory, task-specific behavior, not "no location behavior". It's just nothing that passes this screen.
   - **d512:** above chance on the first four levels, best on move/search (0.82). But in those levels the answer is always the last placement.
   - **Where last mention and last placement both point to the foil, d512 is at or below chance:** other_object 0.36/0.50, failed_move 0.44/0.42 (with the unambiguous wording). Its choices agree with last placement more often (0.62) than with any other scored rule.
   - The data fit a recency/last-placement heuristic better than tracking updates. They don't show which strategy the model uses.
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
  - *resample*: its output on a random reference prompt, 10 draws. Effects average the draws. Accuracy is the mean of each draw's accuracy, i.e. the expected accuracy under one random intervention; the first version took the sign of the draw-averaged margin, which is a different quantity (both are saved).
  - **Agreement between the four variants (two ablations × two position choices):** within 0.07 for d384 and within 0.17 for d512, the largest gap being in *clause*. *Corrected: the first version said "within 0.1 everywhere".* The table shows mean ablation at all positions.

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
- **The possessor counts too:**
  - In *possessive*, the verb is as sensitive to the possessor as to the head noun (+1.52 vs +1.59). L4H2 splits its attention evenly (0.28 / 0.26) and carries both (+1.09 / +0.91).
  - This template also changes the marker ("'s" vs "'") with the possessor's number; the marker-free control is in the next section.
- **Supported claim (bounded):** on these templates, L4H2 carries information about an earlier noun's number into the was/were decision. That includes the subject and a full-noun possessor; it largely excludes the distractor and the noun of a preceding clause.
- **Competing, stronger hypothesis (not established):** a selector for the nouns of the main clause's subject phrase. These are three templates of one family each. They rule out "position 2" and "first noun" as complete explanations, but they don't test held-out constructions.
- **Level C** (causal necessity at one site, on shifted templates), not M.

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
- The hyperdiagram labels are hypotheses that shaped these tests. Nothing below identifies an internal representation with a hyperdiagram label.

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
- So the earlier possessive result is not a marker artifact: a full-noun possessor's number moves the verb with the marker held constant.
- A possessive pronoun's number (His/Their) has a small *net* effect, but it hides opposing contributions (value side, below).

**Value side** (L4H2's value vector patched at one source position, with a donor that differs only in one noun's number):

| d384_l6 | at the noun's own position | at the next token | elsewhere |
|---|---|---|---|
| subject s, base | +1.08 | +0.17 ("near") | 0 |
| subject s, clause | +1.21 | +0.09 | 0 |
| possessor f, poss_irregular | +0.56 | +0.11 ("'s") | ≤ 0.03 |
| possessor f, poss_pronoun | +0.25 ("His") | −0.31 (at "cat") | 0 |

- A noun's number enters the head mostly through the value at the noun's own position, with a smaller contribution from the next token. The next token is where a linking label would sit, but this test doesn't show what that contribution encodes.
- **The pronoun shows two opposing contributions, not exclusion.** *Corrected: the first version's reading said pronoun possessors "don't get" the feature.*
  - L4H2 gives the pronoun 0.25 attention.
  - Its number enters with +0.25 through the pronoun's own value and −0.31 through the following noun's value, so the net effect is small (+0.16 in behavior).
  - A small net influence can hide competing causal paths.

**Value vs pattern at the verb position.**
- *Corrected:* the first version said the gap between summed single-position value patches (1.25) and the whole-head patch (1.73) "comes from changing attention". Separate patches go through nonlinear downstream layers, so they don't have to add, and that gap isn't a decomposition.
- The head's output at the verb is (pattern row) × (values). We patched, at that position only:
  - the donor's values with the base pattern (*value-only*);
  - the donor's pattern with the base values (*pattern-only*);
  - both.
  - Interaction = both − value-only − pattern-only.

| d384_l6 L4H2, subject number | value-only | pattern-only | both (verb position) | interaction | whole head, all positions |
|---|---|---|---|---|---|
| base | +1.29 | −0.10 | +1.77 | +0.58 | +1.73 |
| clause | +1.32 | −0.10 | +1.67 | +0.45 | +1.65 |
| possessive | +0.61 | −0.10 | +0.93 | +0.42 | +0.91 |
| poss_irregular | +0.74 | −0.18 | +1.05 | +0.49 | +1.03 |

- **Patching the verb position alone reproduces the whole-head effect** (within 0.04). The head's influence on this decision goes through its output at the verb position.
- **The carried number is mostly in the values.** A changed pattern alone does nothing useful (−0.10 to −0.18).
- **Interaction is 33% and 27% of the effect in base and clause, and 45% and 47% in the two possessives.** *Corrected; the first version said "a quarter to a third".* Donor values count for more when they're attended with the donor's own pattern, so routing and content aren't separable here. The interaction is strongest where the subject phrase has two nouns.
- d512's L4H1 and L5H1 show the same structure, with smaller interactions (+0.07 to +0.40).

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

- **The whole-residual swap is a check on the intervention, not a finding.** *Corrected: the first version read the flip as evidence about what the keys encode.* Swapping complete states swaps the keys, and with the query fixed, attention follows by construction.
- **The component swaps carry the information.** Selection depends on contextual representations produced by layers 0–3:
  - The MLPs in blocks 2–3 and heads L2H3, L2H0 and L3H2 push toward the subject position; L1H5 pushes the other way. No single component moves attention by more than 0.17.
  - The clause noun and the distractor are separated from the subject by partly different components: L1H5 and the block-0 MLP for the clause noun, the block 2–3 MLPs for the distractor.
- **What this doesn't exclude:** swapping the direct token or position embeddings has no effect, but lexical or positional information already transformed by earlier layers remains a candidate. Calling these representations "subject-phrase" features would need role and position varied independently, a direction fitted on discovery data, and transfer to held-out constructions.
- **Key similarity.** *Corrected: the first version said possessor and head noun get "near-identical keys" and inferred there's no "head of the noun phrase" feature; that analysis measured attention, not keys.*
  - Measured directly, key cosines are 0.98 for *every* pair of roles, including subject vs distractor, which get very different attention. So cosine is dominated by a shared component and is uninformative here.
  - The query-key score difference is informative:
    - subject − distractor: +2.37 ± 1.14 (mean ± SD over items, base);
    - possessor − subject: +0.13 ± 1.14 (*possessive*) and −0.12 ± 1.06 (*poss_irregular*).
  - Narrower finding: on these templates, the verb's query doesn't distinguish possessor from head noun *on average*. Item-level differences are large, so a distinguishing feature isn't ruled out.

**Query side:** mean-ablating any one component inside the verb position's query changes attention by ≤ 0.02. That's the same per-position-mean limitation, so the query isn't tested yet.

**d512_l8:**
- **L5H1** has a selection profile like d384's L4H2: subject 0.49, distractor 0.06; a subject − distractor score gap of +2.37 ± 1.04. Swapping the token or position embedding moves none of it.
- **L4H1** splits attention between the subject and the current token. It carries the distractor's number as well as the subject's (value-only +0.49 vs +0.83 in base).
- In both heads the selection again comes from contextual components, mainly the block 2–3 MLPs and L2H1/L2H4, not from either embedding.

**Reading** (narrowed after review):
- **Supported on these templates:**
  - L4H2 carries earlier nouns' number into the was/were decision at the verb position, mostly through its values, with an interaction with its attention pattern.
  - Which positions it reads depends on contextual representations built by several layer 0–3 components, not on the direct token or position embedding.
  - A full-noun possessor's number enters about as strongly as the head noun's, with the marker held constant.
  - A pronoun possessor's number enters through two opposing paths.
  - A preceding clause's noun and the distractor are mostly not read.
- **Hypotheses, not findings:**
  - that the selection feature is a "subject-phrase noun" feature;
  - that it corresponds to a hyperdiagram label;
  - that the model lacks a head-of-phrase distinction.
- **Level C:** components are identified as sums of layer outputs, not as named directions, and nothing is yet confirmed on held-out data.

## Decisions / next


- **The structural-agreement mechanism study is blocked at the behavior gate.** The plan's next step for a failed task is checking the interface. Candidates:
  1. distance without an attractor ("The dogs outside were", "The dogs there were"), which separates "can't agree across distance" from "pulled by a noun";
  2. the singular/plural baseline bias at the verb, measured by the margin after the noun alone ("The dogs" → were);
  3. relative clauses only if (1) passes.
- **The first mechanism target for validating the tooling: nearest-noun (attraction) agreement in d384_l6.** It's robust, and the answer is known, so it tests the hooks and patching on a mechanism we can check. It's labeled as a study of the model's actual rule, not of structural agreement.
- **Location:** the screen has to be redesigned before any state-tracking claim. The plan:
  - generate answers from an executable world model;
  - add multiple objects, moves of irrelevant objects and no-op events;
  - query objects whose latest relevant update isn't the final event;
  - score all four shortcuts in every cell;
  - mix event types within the primary evaluation distribution, so every fixed shortcut fails on part of it (third review);
  - report two claims apart: correct retrieval of the queried object's latest valid location, which a legitimate retrieval algorithm can achieve without beating "last placement of the object", and evidence of an incrementally maintained state, which needs internal evidence.
- No location task passes the corrected gate in either model. That's "nothing passed this screen", not a capability boundary. An E1 location claim needs the redesigned screen.
- **Step 3 is done:** hooks and the patching harness are built and tested, and a first sweep has run (above).
- **Attraction study, done:**
  - the L4H2 ablation and the position-2 / first-noun tests;
  - the marker-free possessor control and the L4H2 value/key analysis (above).
- **Attraction study, next:** our current next experiment is to test the explanation on items the analysis hasn't seen. We may revise or replace it as we learn; changes prompted by inspected results will be recorded, and those results treated as discovery evidence. The plan, kept informal:
  - **Claims to test.**
    - *Bounded (main):* in d384, L4H2 carries an earlier noun's number into the was/were decision at the verb; ablating it there cuts the subject effect but not the local noun's. For d512 the same with {L4H1, L5H1, L3H6, L6H6}, with L4H1 also carrying the local noun.
    - *Stronger alternative:* L4H2 selects the main-clause subject phrase.
    - *Weaker alternative:* L4H2 reads the nearest preceding noun to the final preposition in the prefix, whatever that noun's role. If no noun precedes that preposition, this hypothesis makes no noun-selection prediction.
    - *Errors:* per item, the carried and local contributions predict which conflicting items the model gets wrong.
  - **What's actually new.** Everything here used all 18 noun pairs, all six prepositions, all four preambles, child/person, and the base, clause and possessive templates. So new tests use:
    - 20 single-token noun pairs no earlier run used (cow, kid, bug, bee, cookie, shoe, boat, truck, window, stone, cloud, bike, egg, balloon, crayon, picture, wheel, ant, butterfly, monkey; frequent verbs and adjectives left out);
    - six unused one-token prepositions (above, inside, around, over, across, past) and newly written preambles;
    - new constructions: fronted PP, subject relative clause, adverb-filled distance, coordination. These aren't looked at beforehand, so they test transfer to new constructions. Old templates with new words test only new items in familiar constructions, a weaker claim.
    - A few of the new nouns and prepositions go to a small development set for checking code and controls; the rest are kept for the test. A script checks there's no overlap with earlier item files.
  - **Two different "does the construction work" checks:**
    - *Usable subject effect:* clean subject effect ≥ 0.5 nats with its lower bound > 0. Below that, a "fraction removed" isn't computed, but the raw ablation results are still reported.
    - *Structural agreement:* the model actually picks the subject's verb reliably on conflicting items. Only this would let us say we've explained successful syntax. So far, no construction has it; the subject effect exists but the distractor effect is larger.
  - **Quantities.**
    - *Main:* fraction of the subject effect removed by mean-ablating L4H2 at the verb, always with the raw clean and ablated effects and their difference. CIs are from bootstrapping groups, with clean and ablated values paired within each group draw.
    - *Specificity:* local-noun effect barely changes; other block-4 heads and a few random heads remove much less. Collateral is measured where the ablation acts: the verb-position distribution with was/were removed, and the final position of ~500 unrelated val_unseen prefixes, each compared with the same ablation on unrelated heads. Earlier positions can't change, so KL there means nothing.
    - *Stronger vs weaker alternative:* use constructions where the two hypotheses select different nouns. For example, in "Near the cows beside the trees, the dog …", the subject-phrase hypothesis selects dog, while the final-preposition heuristic selects cows (the nearest noun before beside). Cross their numbers and compare the per-group L4H2 attention and value-only patch effects at those positions, bootstrapping the paired differences. First check whether this construction produces interpretable behavior. "Near the trees, the dog …" is only a transfer check: no noun precedes near, so it cannot distinguish these hypotheses by a two-noun comparison. Relative-clause examples likewise need explicit, differing predictions before serving as discriminating tests.
    - *Errors:* fit a logistic regression on the two raw per-item contributions (L4H2's value-only patch effect from the subject, and the direct effect of the local noun), not their ratio. That avoids blow-ups when the local effect is near zero or reversed. Report AUC on the test items.
    - Several tests are run, so all of them are reported, including the ones that fail.
  - **Controls:** noun-only and distance-without-attractor baselines; same-number and bidirectional donors; mean and resample ablation; effects reported separately for correct and incorrect trials.
  - **Directions (exploratory):** fit subject-vs-other and number directions on existing data and test whether they transfer to the new items against lexical, position-only and random-subspace baselines.
  - **Record with each run:** checkpoint and tokenizer hashes, `git rev-parse HEAD`, `git diff HEAD` (which includes staged changes; plain `git diff` doesn't), any untracked source files, generator seeds, and item-level outputs. Earlier outputs get a new tag rather than being overwritten.
