# Agreement mechanism: confirmation protocol (DRAFT, not frozen)

Status: proposal for review (revised after the third review, 2026-11-07: honest hold-out labels,
usable-denominator rule, non-vacuous collateral control). Nothing below is frozen until it is approved and the freeze is
recorded (date, git revision, hash of this file) at the top. Confirmation items are generated
and scored only after that.

Scope: the first mechanism milestone from the roadmap, i.e. a tested explanation of how the
E0 models make the was/were decision, including their attraction errors. A well-supported
attraction mechanism is a valid outcome even if structural agreement stays weak.

## Hypotheses

- **H1 (primary, bounded).** In d384_l6, L4H2 carries information about an earlier noun's
  number into the was/were decision at the verb position. Mean-ablating it there reduces the
  effect of that noun's number on the verb without reducing the effect of the local noun.
- **H1' (d512_l8).** The same, for the head set {L4H1, L5H1, L3H6, L6H6}, chosen on seed-1
  discovery data (report 009). L4H1 is expected to also carry the local noun (already seen).
- **H2 (competing, stronger).** L4H2 selects the noun(s) of the main clause's subject phrase:
  it reads subjects across constructions and does not read nouns outside that phrase.
- **H3 (competing, weaker).** L4H2 reads the most recent noun before the preposition phrase,
  whatever its role. H2 and H3 make different predictions in constructions where they come apart,
  such as fronted PPs ("Near the trees, the dog …") and subject relative clauses.
- **H4 (account of errors).** The per-item balance of local vs carried signal predicts which
  conflicting items the model gets wrong.

## Metric and primary quantities

- **Metric:** logit(` were`) − logit(` was`) at the position predicting the verb.
- **Effect of noun X:** the mean over groups of m(X plural) − m(X singular), averaging over the
  other nouns. The SE is over groups.
- **Primary quantity (H1):** the fraction of the subject effect removed by mean-ablating L4H2 at
  the verb position, with the per-position mean taken over a balanced reference set from the
  same split. It is computed only where the usable-denominator rule below holds, and always
  reported with the raw effects.

## Proposed thresholds (to edit before freezing)

**Usable denominator.** "Fraction removed" is undefined when the clean effect is small or changes
sign. A construction (or noun subset) enters a ratio only if its clean subject effect is ≥ 0.5
nats and the 95% group-bootstrap lower bound is > 0. Otherwise its ratio is not computed and it
is reported as "no usable subject effect". Every ratio is reported alongside the raw clean
effect, the raw ablated effect, and their difference, each with a CI.

| claim | confirmed if (on the sealed set) |
|---|---|
| H1 necessity | ≥ 40% of the subject effect removed; 95% group-bootstrap lower bound ≥ 25% |
| H1 specificity: local noun | local-noun effect changes by ≤ 10% (and, raw, by less than its own 95% CI half-width or 0.3 nats, whichever is larger) |
| H1 specificity: unrelated heads | median removal by the other heads of block 4, and by 5 random heads from other blocks, ≤ 10% |
| H1 specificity: collateral | see "Collateral control" below: L4H2's KL is ≤ 2 × the median unrelated-head KL |
| H2 vs H3 | in each construction where they disagree, the attention and value-only effect at the predicted noun exceed the other's by a CI-separated margin |
| H4 | per-item carried/local ratio predicts correctness on conflicting items: AUC ≥ 0.70 (lower bound > 0.5) |

**Collateral control.** The intervention is at the verb position only, so logits at earlier
positions cannot change, and KL there would be a vacuous check. The control instead measures
changes where the intervention acts:
- *Agreement items, verb position:* KL between the clean and ablated next-token distributions
  after removing ` was`/` were` and renormalizing. This asks whether the head affects anything
  besides the number decision.
- *500 unrelated val_unseen prefixes:* ablate the head at the final position (the same
  per-position mean, taken over those prefixes) and measure KL at that position. This asks how
  much general next-token work the head does.
- *All-positions variant:* ablate the head at every position of the unrelated prefixes and
  measure KL at every position after the first.
Each is compared with the same intervention on the unrelated-head controls.

## Splits

Everything in report 009 so far is **discovery** data, and it already used **all 18 noun pairs
in `tasks.NOUNS`, all six prepositions, all four preambles, child/children and person/people,
and the base, clause and possessive templates.** A new partition of those can't make them unseen
(third review). So the claims are labeled by what is actually new:

- **New lexical items (lexical transfer).** 20 single-token noun pairs that occur in no discovery
  manifest (checked against the BPE-4096 tokenizer). Common verbs and adjectives (train, light,
  block, stick, card, shell) are excluded:
  cow, kid, bug, bee, cookie, shoe, boat, truck, window, stone, cloud, bike, egg, balloon, crayon,
  picture, wheel, ant, butterfly, monkey.
  They are split by fixed hash into development (8) and confirmation (12).
- **New prepositions.** above, inside, around, over, across, past (single tokens, unused so far),
  split 2 development / 4 confirmation.
- **New preambles.** Freshly written, not drawn from the four discovery preambles; split the same way.
- **New constructions (construction transfer).** Fronted PP, subject relative clause,
  adverb-filled distance and coordination. **These are not screened before the freeze**: screening
  them on development nouns would make the later test new items within familiar constructions.
  The behavioral gate (usable subject effect, above) is part of the frozen analysis and is
  applied on the sealed set; a construction that fails it is reported as a screen failure, not
  interpreted.
- **Familiar constructions, new items.** base, clause and possessive with new nouns, prepositions
  and preambles. These are reported as "new items within familiar constructions", a weaker claim
  than construction transfer.
- **Development** uses only the development vocabulary on the familiar constructions plus the
  distance controls. It's for checking code and the controls, not for choosing components.
- **Audit:** before scoring, every confirmation item is checked against every discovery and
  development manifest (`runs/009/items*.jsonl`, the ablation and qk template lexicons) for
  shared noun pairs, prepositions, preambles and exact prefixes. Any overlap fails the build.
- A scenario's number crossings and its intervention donors always stay in the same split.

## Controls

- **Noun-only:** "The dog(s)" → was/were, the baseline verb bias per noun.
- **Distance without an attractor:** "The dogs outside", "The dogs over there", "The dogs that
  day". This separates distance difficulty from attraction.
- **Donors:** bidirectional donor patches (S←P and P←S), and same-number donors, where the
  effect should be ~0.
- **Ablation matching:** mean and resample ablations; unrelated heads ablated at matched
  output-norm change.
- **Correct vs incorrect trials:** every effect is reported separately for correct and
  incorrect clean trials.

## Analyses fixed in advance

- Component selection is frozen to the heads named above; no re-selection on development or
  confirmation data.
- **Value/pattern decomposition** at the verb position: value-only, pattern-only, both, and
  their interaction (`agreement_qk.py`).
- **Directions (exploratory track, not part of H1):**
  - fit a subject-vs-other key direction and a number direction on discovery data, choosing
    rank on development data;
  - test transfer to the confirmation constructions against lexical and position-only
    baselines and random equal-rank subspaces;
  - test with interchange interventions (DAS) that change only that direction.
- **Exclusions:** items whose tokenization breaks role alignment (audited automatically), and
  constructions without a usable subject effect (ratio not computed, raw effects still reported).
  No others.

## Provenance (recorded with every run)

- the sha256 of each checkpoint and of tokenizer.json;
- `git rev-parse HEAD` and `git diff` of the working tree;
- generator settings (seeds, the split hash rule);
- item-level outputs.

Earlier outputs are never overwritten: every run gets a new tag.

## Not in this milestone

The location redesign (executable world model; multiple objects, irrelevant moves, no-ops;
four scored shortcuts), semantic roles, E0/E1 comparison, and the DFC track all follow the
roadmap order and are planned separately.
