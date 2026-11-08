# Agreement mechanism: confirmation protocol (DRAFT, not frozen)

Status: proposal for review. Nothing below is frozen until it is approved and the freeze is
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
  same split.

## Proposed thresholds (to edit before freezing)

| claim | confirmed if (on the sealed set) |
|---|---|
| H1 necessity | ≥ 40% of the subject effect removed; 95% group-bootstrap lower bound ≥ 25% |
| H1 specificity: local noun | local-noun effect changes by ≤ 10% |
| H1 specificity: unrelated heads | median removal by the other heads of block 4, and by 5 random heads from other blocks, ≤ 10% |
| H1 specificity: collateral | the mean KL between clean and ablated next-token distributions at non-verb positions, and on 500 unrelated val_unseen prefixes, is ≤ that of the median unrelated-head control × 2 |
| H2 vs H3 | in each construction where they disagree, the attention and value-only effect at the predicted noun exceed the other's by a CI-separated margin |
| H4 | per-item carried/local ratio predicts correctness on conflicting items: AUC ≥ 0.70 (lower bound > 0.5) |

## Splits

Everything in report 009 so far is **discovery** data. The development and confirmation sets
hold out structure, not just seeds:

- **Noun pairs:** 18 pairs in `tasks.NOUNS`, split by fixed hash into discovery-and-development
  (12) and confirmation-only (6), with new single-token pairs added to confirmation if available.
  Every noun-role combination in the confirmation set is unseen.
- **Prepositions:** discovery and development use near/by/with; confirmation uses behind/under
  (and "next to" for a two-token distance check).
- **Preambles:** discovery and development use none; confirmation uses the three preambles.
- **Template families:**
  - development: base, clause, possessive variants (already seen) plus new *distance* controls;
  - confirmation: fronted PP, subject relative clause, adverb-filled distance, and a
    coordination template. Each is screened behaviorally on development nouns first;
    constructions failing the screen are reported as screen failures, not interpreted.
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
  no others.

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
