# From linguistic features to common-sense reasoning: an interpretability research plan

Date: 2026-11-07. Status: proposed research plan; no experiments performed for this document.

Revision: start with a hook-free E0 behavior screen; use past-tense `was/were` agreement; add a Dedicated Feature Crosscoder discovery track alongside the hypothesis-driven tests. Tokenizer inspection confirmed that leading-space ` was` and ` were` are single tokens (282 and 429 respectively) in the project's BPE-4096 tokenizer. No behavioral screen or crosscoder training has been run for this revision.

## Purpose and scope

Explain how the project's GPTs represent and compute linguistic structure, then investigate whether those mechanisms support entity tracking, event understanding, and common-sense reasoning. The desired output is a collection of falsifiable explanations linking linguistic variables to internal features, computational pathways, and behavior.

An example successful explanation is: "A subject-number subspace at these token positions influences these attention/MLP components, which changes verb agreement across held-out nouns and constructions." A higher-level example is: "An internal ownership variable updates after a transfer and causally controls the predicted recipient's subsequent action."

The progression below is an experimental curriculum, not an assumption that language or the network has seven neatly stacked modules. Components may be shared, distributed, redundant, or reconstructed only when needed. Linguistic theories provide competing hypotheses, not labels that the model must instantiate. No result on these models establishes a universal architecture of human language.

Use the existing d384_l6 and d512_l8 checkpoints first. This plan does not require retraining E0 or running E1 to begin. E1 comparisons come after reliable measurement and at least one validated E0 mechanism. A training objective's name is not evidence that it learns better linguistic structure.

## What counts as state of the art here

Use a combination of methods, selected for the question:

- Controlled linguistic contrasts and systematic generalization tests establish behavior.
- Linear/structural probes locate candidate information; they do not establish use.
- Exact activation interventions, path tests, and causal abstractions test proposed computations.
- Sparse autoencoders (SAEs) and transcoders discover features and candidate circuits when simpler representations are insufficient.
- Dedicated Feature Crosscoders compare paired E0/E1 activations without predefined linguistic labels, generating additional hypotheses to test.
- Independent confirmation, nuisance controls, intervention specificity, and failure analysis determine whether an explanation survives.

Recent work supports this combination while documenting failures of individual methods [R4-R11]. "SOTA" does not mean installing every recent tool or selecting the prettiest attribution graph. Current limitations of causal evaluation and learned interpretation tools are part of the protocol.

The repository presently has probes and geometry diagnostics; the causal tooling described here is proposed. The latest working-tree revisions to report 008 address several earlier problems and narrow its E1 claim. Verify those revisions and their artifacts during setup rather than assuming the historical tables implement the corrected protocol.

## Evidence ladder and gates

| Level | Required evidence | Permitted conclusion |
|---|---|---|
| B: behavior | Reliable controlled contrasts on held-out items | The model exhibits the tested ability under this distribution |
| R: representation | Decoding beyond lexical, position, and random-model controls | The variable is recoverable by the specified decoder |
| C: causal relevance | Targeted interventions produce predicted, selective changes | This internal quantity causally influences this behavior |
| M: mechanism | Input-to-feature-to-output pathway, competing hypotheses, generalization, failure predictions | This bounded computation is supported as an explanation |
| T: transfer | Confirmation on new constructions, domains, or independently trained models | The explanation transfers to the explicitly tested settings |

Every result carries a level. A probe gain never automatically becomes a mechanism claim; successful steering alone does not establish that the unmodified network naturally uses the steered direction.

Before expensive circuit analysis, the task must pass a behavior gate. Provisional operational rule for balanced binary tasks: at least 80% accuracy and a story/template-clustered 95% interval whose lower bound exceeds 70% on development data, with meaningful improvement over the strongest surface baseline. These are project screening thresholds, not universal scientific standards. Freeze them before scoring confirmation data. Also retain and analyze failures; a task below the gate can support a study of a shortcut or failure mechanism, but not a claim that the intended ability has been explained.

## Phase 0 — Behavior screening first, instrumentation second

### First action: hook-free feasibility screen

Before building intervention hooks, activation caches, or dictionaries, score approximately 200 templated contrasts per task on **both existing E0 models**, d384_l6 and d512_l8, using their ordinary forward pass. This is the first bounded work package, intended to settle task viability quickly; measure actual time rather than promise a one-day result.

- **Agreement:** use `was/were`, reflecting the project's past-tense TinyStories setting. Cross subject number with distractor number in "The dog(s) near the tree(s) ...", balanced at roughly 50 examples per cell. Spread examples over multiple nouns and template families. Report both overall performance and the conflicting-number subset, where structural and nearest-noun predictions differ. Audit the final prefix/continuation token boundary, not just standalone verb encodings.
- **Location updates:** use a small difficulty ladder: one placement; one move with no distractor; one move followed by irrelevant text; multiple updates. Allocate roughly 50 contrasts per level in the initial 200-pair screen. Counterbalance destination/foil identities and mentions. A continuation such as "Lily looked in the ..." must be grounded by an explicit intention to retrieve the ball and access to the relevant event; otherwise looking in the old location may be perfectly coherent. Simpler factual continuations can serve as an interface control.
- **Scoring:** record correct-minus-foil log-probability margin, preference accuracy, paired-example reversals, and uncertainty grouped by scenario/template family. Use single-token answers when available; score complete candidates otherwise. Include nearest-noun, last-location/last-mention, and answer-frequency baselines. Do not build a heavy n-gram model solely for this screen.
- **Decision:** retain the simplest nontrivial task that meets the behavior gate and defeats its relevant shortcut. Fifty examples in a difficulty cell are exploratory: expand a promising cell before declaring competence. If location updates fail, step down to one move without distractors, or one placement, and label the resulting claim accordingly. If only one model succeeds, report a capability boundary and study that model; do not pretend there is a shared successful mechanism to compare.

Save these pilot examples and all failures as discovery data. Any template changes prompted by their results require fresh development and confirmation examples. Only after this screen should the larger split budgets and task-specific instrumentation below be built. A failure can justify a narrowly scoped failure analysis, but does not justify proceeding as though state tracking were established.

### Data and scoring

1. Preserve checkpoint, tokenizer, dataset, and code hashes, including the dirty-tree patch for any run. Version task generators, manifests, selection settings, and output paths. Never overwrite historical results.
2. Separate discovery, development, and sealed confirmation sets. A starting budget per phenomenon is 600 discovery, 200 development, and 400 confirmation contrast pairs, grouped by underlying scenario/template family. Adjust on development evidence before confirmation; count independent groups, not only sentences. Add a separately held-out lexical/compositional challenge set of about 200 pairs where feasible.
3. Partition template families and lexical role combinations deliberately. Keep all paraphrases, counterfactual variants, and intervention donors for a scenario in one split. Include both unseen-template and unseen-word tests where the vocabulary supports them.
4. For natural TinyStories examples, use fit-disjoint stories and audit near duplicates. Existing fit-unseen masks address exact story overlap only. Deduplicate the evaluation partitions against each other too. Previously inspected validation items remain exploratory, even after duplicate removal.
5. Use natural continuation likelihoods, not instruction-following or verbal explanations, as the primary interface to these base models. Score all tokens of a candidate continuation, including a fixed boundary convention; report tokenization and length differences. Use same-length/same-token-count contrasts for the first mechanistic tests, then test unequal-length robustness. Do not score only the first token of a multi-token answer.
6. Generate primary syntactic labels from an explicit grammar and semantic labels from an executable scenario specification. Inspect a stratified sample of at least 50 pairs per task for ambiguity and accidental cues; hand-review all templates. Parser-generated natural-text labels are secondary, with error estimates. Store word-to-subword spans and the exact prefix available at every measured position.
7. Include current-token, position-only, bag-of-words, recent-window/n-gram, nearest-noun/last-mention, label-prior, and random-model baselines as appropriate. Separate grammaticality from plausibility. Include semantically odd but structurally valid examples when testing syntax.

For a binary continuation contrast, report the raw log-probability margin m = log P(correct | prefix) - log P(foil | prefix), preference accuracy, and per-construction results. Compare interventions using changes in this margin. Normalized recovery is secondary: its denominator is unstable when clean and corrupted margins are nearly equal. Freeze exclusions on discovery data and report all exclusions and raw effects.

### Instrumentation

Add an optional analysis interface to the custom GPT. Capture residual streams before and after attention/MLP updates, each attention head's output before the output projection, selected Q/K/V vectors, MLP activations, and final normalized states. Name intervention sites precisely. Current fused attention requires a carefully validated explicit path for inspecting attention internals; do not assume a hook library supports this architecture unchanged.

Required small CPU tests: instrumented and original logits agree within declared tolerances; no-op patching leaves logits unchanged; causal masks remain intact; head outputs reconstruct the attention output; word/subword alignment is correct; an intervention cannot import future tokens into a past state. Use synthetic fixtures for known patch effects and label generation. Keep model weights frozen, disable stochastic layers, and record numerical precision.

Learned probes use story-grouped tuning splits, fixed capacity rules across comparisons, convergence checks, and structured shuffled-label/word-type controls. Never interpret a constant label prior as a fitted randomized control.

Deliverable: a versioned behavior scorecard, validated activation interface, and reusable intervention harness. No mechanism claims yet.

## Phase 1 — Lexical and morphological features

**Question:** How are token identity, lexical category, and grammatical number represented, and which influence predictions?

Begin with noun number and **past-tense `was/were` agreement** using familiar TinyStories vocabulary. Present-tense `is/are` and `runs/run` are optional later transfer tests, only after separately screening competence; they are not the primary task. Then examine contextual noun/verb ambiguity, tense, and pronoun case if behavior passes the gate. Tokenizer pieces are not linguistic morphemes: compare regular and irregular noun forms and distinguish suffix cues from abstract number.

Use matched singular/plural contrasts across multiple nouns and constructions, initially holding the verb pair at `was/were`. Balance noun frequency and token length. Probe token embeddings and each residual layer for number and lexical category; compare cross-word generalization with simple token/suffix baselines. A high lexical probe score is expected and is not an explanation.

Identify candidate subspaces or individual MLP directions on discovery data. Patch real donor activations in both directions; compare same-number donors, unrelated directions of matched norm, and changes to other grammatical variables. Check whether an edit changes agreement selectively rather than broadly damaging text likelihood.

The November 2026 grammatical-number study [R4] is a directly relevant replication target, including its marked-plural/default-singular hypothesis. Treat that asymmetry as a hypothesis to test against frequency, baseline logit bias, and intervention scale. Do not assume the Pythia result transfers to our smaller GPTs or equate an SAE feature with one neuron.

**Deliverable/gate:** a held-out, bidirectional causal effect on `was/were` agreement that transfers across nouns and constructions. Transfer to other verb pairs is a separate extension, not required to establish this bounded mechanism. If probes succeed but interventions do not, report representation evidence only.

## Phase 2 — Hierarchical syntax and grammatical relations

**Question:** Does the network distinguish a structural subject from a nearby noun, and how does it maintain or recover that relationship?

Start with the four-way crossing of singular/plural subject and singular/plural distractor: "The dog(s) near the tree(s) was/were ...". Score the verb choice before supplying the remainder of the continuation. Add increasing distractor distance, prepositional phrases, and relative clauses where behavioral competence permits. BLiMP supplies established contrast designs [R1]; a vocabulary-adapted subset is a new evaluation, not a directly comparable BLiMP score.

Probe subject identity, subject number, clause membership, and dependency relations. Structural probes [R2] are useful for geometry, with positional and lexical baselines. In a causal GPT, annotate only relationships available from the prefix: do not demand a complete future-informed parse at an earlier position. Full-sentence annotations can be used at positions where the relevant evidence has arrived.

Patch subject-position states and candidate head/MLP outputs; trace transport to the verb-decision position. Distinguish attention routing (QK) from the information carried (OV). Attention weight alone is not a causal explanation. Perform path tests and selected group interventions to detect redundant or interacting routes.

Test whether a discovered agreement mechanism generalizes across constructions. If competence allows, extend to filler-gap dependencies and negative-polarity licensing as separate tasks; recent research finds different degrees of shared mechanism across these phenomena [R5].

**Deliverable/gate:** a circuit hypothesis distinguishing hierarchical agreement from nearest-noun and memorized-phrase alternatives, confirmed on new templates and with documented errors. Do not claim the model implements a full parser from a few successful constructions.

## Phase 3 — Compositional semantics and semantic roles

**Question:** How does the model distinguish who did what to whom, independently of the words present?

Use role reversals with matched word inventories: "Lily followed Tom" versus "Tom followed Lily." Include active/passive alternations only if the model passes their behavior gate. Use a small typed event schema, such as follow(agent, patient) or give(donor, recipient, object), to generate unambiguous scenarios and plausible consequence foils.

Decode agent, patient, recipient, and event identity separately. Compare lexical identity with grammatical role: a passive subject need not be the agent. Hold out noun-role combinations and constructions, borrowing the compositional split principle from COGS [R3], without claiming to run its semantic-parser benchmark.

Test interchange interventions on a candidate role/binding subspace. For example, swap which entity occupies the recipient role while holding event and object fixed; predict which continuation should change and which should not. Include full-state swaps as a positive control, random equal-rank subspaces, and wrong-role swaps. Learned alignment methods must be fitted on discovery data and tested on new constructions; they can overfit [R5].

**Deliverable/gate:** evidence for a reusable role-binding mechanism that generalizes beyond fixed word order and cannot be explained by name presence alone. If active/passive transfer fails, describe the narrower construction-specific mechanism.

## Phase 4 — Discourse, reference, and changing world state

**Question:** Are entity relations maintained incrementally, retrieved at a query, or implemented by a hybrid?

Build executable miniature worlds with people, rooms, containers, and objects. First test location and possession; then pronoun reference and temporal order. Use operations such as move, give, put, and remove. Example: "Lily put the ball in the box. Tom moved the ball to the bag." The target state is ball-in-bag, and a later action must use that state rather than the first or nearest mention.

Probe state before a query is introduced, at the query, and at the answer-decision position. Separate current from obsolete locations, entity identity from role, and model knowledge from character knowledge. Counterbalance mentions, answer positions, number of updates, and recency. Include distractor events and no-op events. For truncated contexts, label only what the complete available prefix licenses.

Intervene on candidate entity-relation bindings and then on the pathways that update or retrieve them. Compare "maintained summary" against "query-triggered retrieval" explicitly. Binding research [R6-R7] motivates candidate subspaces; the entity-state study [R8] motivates the competing retrieval hypothesis. Neither is assumed to hold here.

**Deliverable/gate:** at least one causally supported update/retrieval mechanism, tested on new names and longer event sequences within the context limit. A mechanism should predict a previously untested failure, such as interference from an obsolete binding, and that prediction should be checked on reserved examples.

## Phase 5 — Physical and causal common sense

**Question:** Can represented state support consequences that are not explicitly stated?

Separate two tracks and report them separately:

- **Explicit-rule worlds:** the text states the dynamics, and an executable simulator determines consequences. This tests rule application, composition, and intervention sensitivity; it is not by itself evidence of acquired everyday common sense.
- **Implicit everyday knowledge:** familiar physical situations omit ordinary rules. Examples include an unsupported object falling, a closed container preventing access, or a wet object remaining wet until something changes it. Use curated, unambiguous cases and distinguish exceptions and alternative valid outcomes. This tests learned knowledge plus its use.

Progress from a single prerequisite to two-step consequences. Contrast causal changes with irrelevant lexical changes. A toy-world example can explicitly state that an object becomes wet when water is poured on it unless it is covered; vary cover state and pouring independently. Ask for continuations about wetness, not an explanation the model can imitate.

Represent the scenario with an explicit causal model. Specify which exogenous facts remain fixed for each counterfactual. Compare observations with interventions that break a causal link, plus no-change controls. Score changed state fields separately from persistent fields so copying unchanged state cannot masquerade as correct simulation [R14].

Identify candidate prerequisite and outcome representations. A stronger explanation requires changing the prerequisite representation to alter the downstream outcome in the direction predicted by the causal model, while irrelevant properties remain stable. Then test novel combinations, paraphrases, and chain lengths. Merely increasing the preferred answer's output logit does not demonstrate causal reasoning.

**Deliverable/gate:** a bounded account of how state and a rule/learned regularity jointly determine an outcome. Explicit-rule success, implicit-knowledge success, and natural-story transfer remain separate results. If these models lack the behavior, record that boundary; do not manufacture a reasoning claim from readable probes.

## Phase 6 — Goals, character beliefs, and narrative reasoning

**Question:** Does the model use goals and character-specific information to predict actions?

Attempt only after behavioral screening. Begin with a goal and a necessary enabling action (wanting an object in a closed box requires opening it under the scenario's stated rules). Next distinguish witnessed from unwitnessed transfers, and eventually belief-dependent actions. These test functional distinctions, not consciousness or human-like theory of mind.

Cross goal, actual world state, and character-observed state independently. Match names and wording, vary event order, and include true-belief, false-belief, and irrelevant-event controls. Compare story continuations under consistent versus inconsistent actions; validate prompts with human readers and avoid treating sentiment or ending words as a substitute for goals.

Probe and intervene on each candidate variable separately. Test whether changing the character's belief representation selectively changes that character's predicted search while preserving questions about actual object location. Ask whether earlier binding/state mechanisms are reused; shared probe geometry is not enough to establish shared circuitry.

**Deliverable/gate:** a narrowly scoped, independently confirmed explanation of goal- or belief-conditioned behavior, or a clear negative result. Validate on natural held-out TinyStories passages when suitable examples exist; distinguish failure of a synthetic task interface from failure of the underlying ability.

## Cross-cutting causal validation

For every claimed mechanism:

1. State the linguistic/causal hypothesis and at least one surface-level alternative before confirmation.
2. Localize broadly with residual patches, then refine to heads/MLPs and subspaces. Use gradients or EAP-style approximations for screening only; validate selected effects with exact forwards.
3. Use matched real-example donors in both directions, same-condition donors, and norm-matched random controls. Align token roles explicitly. Report donor sensitivity and perturbation size; real donors do not guarantee an on-distribution hybrid state.
4. Distinguish necessity-like degradation tests from sufficiency-like restoration tests. Redundancy can hide a component in single ablations; test plausible groups and report interaction effects [R9].
5. Measure unrelated control behaviors and general prediction damage. Reject explanations whose apparent success is broad corruption or direct answer injection.
6. Test the intact model as well as any replacement model. Circuit-faithfulness scores can favor artifacts of the ablation context [R10]; include ordinary behavior, resampling choices, and retained-path checks.
7. Confirm on held-out scenarios, lexical items, and constructions. Compare correct and incorrect model trials. If circuit discovery uses only successful trials, report that conditioning and evaluate all confirmation trials separately.
8. Report raw effects, clustered uncertainty, failures, alternative explanations, and exact scope. Use correction for multiple confirmatory hypotheses (for example Holm correction), with one primary endpoint per mechanism. Large exploratory searches require a separate confirmation set.

An interchange intervention may use a learned orthonormal basis U to replace the recipient's projection with a donor's: h' = h + U U^T(h_donor - h). This is a proposed measurement operation, not proof that U is a natural symbolic register. Its interpretation depends on specificity, generalization, and evidence that the unmodified model computes through it.

## When to use SAEs, transcoders, and attribution graphs

Introduce an SAE after locating a behavior and relevant layers, especially if several concepts appear superposed. Compare direct probes, individual neurons, and a random dictionary first. Use a modern sparse architecture such as TopK as a starting point, with a small development-only sparsity/width sweep; do not assume one architecture is universally best.

Train on representative fit activations with separate held-out reconstruction data. Report reconstruction error, change in language-model loss when reconstructing, dead features, sparsity, and task behavior. For intervention experiments, preserve the original reconstruction residual while editing selected feature contributions, and separately measure the effect of full reconstruction. This separates a feature edit from replacement error.

Evaluate linguistic feature labels on unseen examples, including false positives and counterexamples. Test feature/dictionary consistency across seeds [R12]. Sparse-probing reliability results [R11] apply to specific SAE evaluation protocols, not to every probe or every semantic label. A manually appealing feature name is a hypothesis.

Use transcoders or cross-layer transcoders when the question concerns interactions across MLP computations that simpler patching cannot resolve. Check task and loss fidelity of the replacement, retain error contributions, and validate graph hypotheses in the original GPT. Attribution graphs omit important computations, including limitations around attention routing [R13]. Do not call an entire mechanism understood because a graph is sparse.

A custom-model adapter for any external package must pass the Phase 0 tests. CLT-Forge is a candidate implementation resource [R15], not a verified drop-in dependency or a promise of consumer-GPU runtime.

## Comparing E0 and E1

Run two complementary tracks: the hypothesis-driven linguistic scorecard below and the unsupervised DFC discovery track in the next section. The latter may find differences outside all predefined task labels; neither substitutes for the other.

Keep report 008's corrected future-prediction evaluation as a separate measurement track. This plan adds claims about linguistic computations; it does not silently change E1's existing success criterion.

Freeze task distributions, scoring, probe capacity, and intervention-selection procedures before comparing arms. Match architecture and training data; match compute separately using measured costs if making an equal-compute claim. Use at least three independent training seeds per arm for an initial comparison and treat this as a pilot, not a guarantee of statistical power. Confirm promising effects with additional seeds chosen from a power analysis based on pilot variance.

Report seed-level paired differences when seeds are matched, with uncertainty across both model seeds and scenario groups. Prompt bootstraps do not replace training-seed replication. Do not identify feature indices or attention-head numbers across models by position alone; compare their causal roles and held-out effects. Report both a shared task set and model-specific competence, so analysis does not favor the arm that solves easier examples.

Possible outcomes are distinct: better behavior; more decodable information; more stable or reusable mechanisms; changed but not improved mechanisms; or no detectable difference. More features, lower rank, higher CKA, or a smaller circuit is not intrinsically better. Gains limited to explicit-rule worlds must not be advertised as broad common-sense improvement.

## Unsupervised comparison — Dedicated Feature Crosscoder

**Purpose:** discover differences not anticipated by the linguistic scorecard. Once an E1 checkpoint exists, fit a **Dedicated Feature Crosscoder (DFC)** to paired E0/E1 layer-4 activations. This is a planned comparison, not an existing result. Use same-architecture d384_l6 models for the primary objective comparison; a d384/d512 comparison confounds objective with size.

**Why DFC:** standard crosscoders have a shared-feature bias. The DFC paper [R19] introduces explicitly shared and model-exclusive dictionary partitions to better expose differences across independently trained, including architecturally different, models. Its results motivate using DFC here; performance on these small same-architecture GPTs still needs validation. The architecture reserves exclusive slots, so the number of such slots is not a discovered count of genuinely unique concepts. Treat "shared", "E0-only", and "E1-only" as initial dictionary categories, not established facts about knowledge absence.

### Proposed protocol

1. **Pair identical observations.** Feed the same story prefixes and token positions to both frozen models. Define layer 4 as the residual stream after block 4, before final LayerNorm, matching the probe convention. Cache only selected positions. Estimate normalization separately per model from the dictionary-training split and freeze it; record invertible scaling so interventions return to native units.
2. **Keep discovery open-ended.** Train on a representative sample of fit-story activations, not just agreement/location templates, without linguistic labels or model-output labels. Hold out whole stories for dictionary tuning and feature inspection, and reserve separate fit-disjoint stories for confirmation. Do not tune dictionary settings on the sealed linguistic tests.
3. **Use the actual DFC formulation.** Read and pin the released implementation and relevant methods before coding. Verify partition masks, model-specific reconstruction paths, normalization, sparsity, and dead-feature handling on synthetic paired activations with known shared/private factors. Start with a small memory-bounded pilot; choose dictionary size, sparsity, and exclusive fractions on development reconstruction/stability, not a desired number of E1-only features. Compare multiple partition fractions and a standard-crosscoder diagnostic baseline at comparable capacity and sparsity.
4. **Separate seed differences from objective differences.** Include E0-seed-A versus E0-seed-B diffs as a null comparison, and repeat promising E0/E1 differences across independently trained model pairs and DFC seeds. Also test an identical-checkpoint pair to reveal partition-induced false exclusivity. Until sufficient checkpoints exist, a single-pair diff is exploratory only.
5. **Check fidelity and paired-input leakage.** Measure per-model held-out reconstruction, fraction of variance explained, dead features, firing rates, and behavior/loss effects of reconstruction. Shared codes can draw information from both models; improved behavior after joint reconstruction is not proof that either original model contained that capability. Include model-input ablations and controlled donor pairings to diagnose reliance on the other model. Preserve each original reconstruction residual during targeted feature edits.
6. **Inspect candidates without assuming their meaning.** Predefine a limited review budget, for example 20 candidates from each exclusive partition and 20 shared features with large response differences, with deduplication and counts of all rejected candidates. Rank using discovery-only criteria and include some random features as a check on selection. Inspect top activations, ordinary activations, and counterexamples on held-out stories, preferably with model identity hidden. Labels proposed by a human or LLM remain hypotheses.
7. **Turn discoveries into tests.** For each promising candidate, formulate a new contrast and competing explanation, then create fresh confirmation examples. Test native-model interventions, specificity, and cross-model feature transfer where valid. Look for equivalent information elsewhere in the other model, including neighboring layers, before interpreting a layer-4-private feature as absent knowledge. Any additional layer search is exploratory and requires new confirmation.
8. **Report bounded outcomes.** Distinguish dictionary-private, reproducibly different activation, causally different behavior, and objective-linked difference replicated beyond the E0/E0 null. Report these categories separately. Do not infer that an E1-only feature is an improvement, or that an unsuccessful match proves E0 lacks a concept.

**Deliverable:** a feature-difference atlas containing paired examples, fidelity/stability measurements, seed controls, candidate explanations, and new behavioral/intervention tests. This track can continue on natural text even if a particular location task fails its gate; all newly discovered abilities still require their own behavior screen before a mechanism claim.

## Implementation sequence and bounded first milestone

All paths below are proposed. Keep existing experiment files intact and place new code in an isolated `interpretability/` package with matching tests.

| Order | Proposed module / artifact | Completion condition |
|---|---|---|
| 1 | Minimal task manifests and `behavior.py` | About 200 `was/were` contrasts and 200 location contrasts scored on both E0 models; viability and simplification decisions; no hooks |
| 2 | Expanded `tasks.py`, sealed manifests | Larger grouped splits only for viable tasks; audited labels and token alignment |
| 3 | `hooks.py`, `interventions.py` | No-op/equivalence/causality tests pass on the custom GPT; only instrumentation required by viable tasks |
| 4 | `probes.py`, `circuits.py` | Past-tense number and subject-role localization; exact patch validation |
| 5 | First mechanism report | Held-out `was/were` agreement mechanism or a documented failure to find one |
| 6 | `worlds.py`, role/state task manifests | Expand the simplest viable location task before complex state/reasoning analysis |
| 7 | `crosscoder.py`, difference atlas | Once E1 is available: layer-4 DFC, E0/E0 null comparisons, fidelity/stability tests, new hypotheses |
| 8 | Optional `sparse_features.py` / transcoder adapter | Further feature/circuit resolution when a specific question warrants it |

First milestone: produce the hook-free behavior scorecard for **both E0 models** and choose viable tasks. First mechanistic milestone after that gate: use d384_l6 to compare nearest-noun versus structural-subject `was/were` agreement, trace a candidate pathway, and test on held-out nouns and constructions. Use d512_l8 as a mechanism-transfer check after freezing the explanation; its initial behavioral screen is not a confirmation of the mechanism. Do not begin by training a large dictionary across every layer or repeating the whole 4096-way future-token sweep. The layer-4 DFC is a separate E0/E1 discovery milestone once both models are available.

Use the 3080 Ti's 12 GB budget explicitly. Cache selected positions/layers, stream batches, and avoid full-corpus attention caches. For scale, 10,000 selected states at width 384 in float32 occupy about 15 MB per layer, excluding metadata and other tensors. Benchmark a small batch to measure runtime and peak memory before expanding. No wall-time promises are made here.

If a behavior fails, first test vocabulary and task-interface sensitivity using development data. Then either study the failure mechanism, test another existing checkpoint, or propose a separately labeled training experiment. Fine-tuning to teach a task changes the object of study and must not be presented as interpreting the original E0 model.

## Required report for each mechanism

- Model/checkpoint and data provenance; exact commands and environment.
- Linguistic construct, operational label, competing explanations, and scope.
- Behavior scorecard, including surface baselines and all failed subgroups.
- Representation evidence and controls, separated from causal evidence.
- Intervention sites, donor selection, magnitude, error-residual handling, and specificity checks.
- A compact pathway diagram supported by actual measurements; include unresolved routes.
- Confirmation results with scenario- and model-seed uncertainty as applicable.
- Predicted failure tested on new examples, plus remaining counterexamples.
- Evidence level B/R/C/M/T and a sentence stating exactly what is not established.

The cumulative deliverable is an atlas of verified linguistic and reasoning mechanisms, with explicit gaps. A finding that a plausible linguistic structure is absent, reconstructed only on demand, or implemented differently across seeds is a useful result.

## Research sources and how this plan uses them

Sources checked on 2026-11-07. These are methodological precedents, not evidence about this repository's models. Recent preprints receive less weight than replicated findings. Access notes distinguish full-text sections inspected from abstracts or publication summaries; this document is not a claim to have audited every paper's experiments.

| ID | Source | Use and access scope |
|---|---|---|
| R1 | [Warstadt et al., BLiMP (2020)](https://aclanthology.org/2020.tacl-1.25/) | Linguistic minimal-pair design; publication abstract checked |
| R2 | [Hewitt & Manning, A Structural Probe (2019)](https://aclanthology.org/N19-1419/) | Syntax geometry as a representation test; publication summary checked |
| R3 | [Kim & Linzen, COGS (2020)](https://aclanthology.org/2020.emnlp-main.731/) | Systematic lexical/construction generalization; abstract and introductory material checked |
| R4 | [Solinsky & Pakhomov, Encoding and Propagation of Grammatical Number (2026)](https://arxiv.org/html/2611.07283v1) | Small-model grammatical feature/circuit study; abstract and HTML methodology outline inspected; very recent preprint, replication target |
| R5 | [Kumon & Yanaka, Fine-Grained Analysis of Shared Syntactic Mechanisms (ACL 2026)](https://arxiv.org/html/2604.22166v1) | Cross-construction patching and alignment-overfitting warning; abstract and opening methodological discussion inspected |
| R6 | [Feng & Steinhardt, How do Language Models Bind Entities in Context? (ICLR 2024)](https://arxiv.org/abs/2310.17191) | Causal binding hypothesis; abstract/publication summary checked |
| R7 | [Dai et al., Cell-Based Representation of Relational Binding (ACL 2026)](https://aclanthology.org/2026.acl-long.2194/) | Entity-relation subspaces and interventions; publication abstract checked |
| R8 | [Tang et al., Do Language Models Track Entities Across State Changes? (2026)](https://arxiv.org/abs/2605.30233) | Query-time retrieval as an alternative to persistent state; abstract checked |
| R9 | [Vaidyanathan et al., The Curse of Multiple Mediators (2026)](https://arxiv.org/abs/2606.27510) | Interaction-sensitive interpretation of patching; abstract checked |
| R10 | [Geng et al., Are We Recovering Mechanisms? (2026)](https://arxiv.org/abs/2610.02098) | Circuit evaluation can misrank mechanisms; abstract checked |
| R11 | [Chanin, Are Sparse Autoencoder Benchmarks Reliable? (2026)](https://arxiv.org/html/2605.18229v1) | Metric reliability and probe-control discipline; abstract/introduction inspected |
| R12 | [Song et al., Mechanistic Interpretability Should Prioritize Feature Consistency in SAEs (ACL 2026)](https://aclanthology.org/2026.acl-long.99/) | Dictionary stability across training seeds; abstract checked |
| R13 | [Ameisen et al., Circuit Tracing (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) | Cross-layer transcoders and explicit limitations; overview/limitations inspected |
| R14 | [Lin & Zhang, ScratchWorld (2026)](https://arxiv.org/abs/2606.31689) | Changed-state scoring rather than credit for copied persistence; abstract checked; its full benchmark is not proposed for these GPTs |
| R15 | [Draye et al., CLT-Forge (2026)](https://arxiv.org/abs/2603.21014) | Candidate tooling; abstract checked, custom-model compatibility unverified |
| R16 | [Puyin et al., Bucketing the Good Apples (2026)](https://arxiv.org/abs/2605.02234) | Diagnose where causal abstractions work and fail; abstract checked |
| R17 | [Graichen et al., The Grammar of Transformers (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1679/) | Scope and limits of syntactic evidence; publication abstract checked |
| R18 | [Teoh et al., Next-Latent Prediction Transformers (2026 version)](https://arxiv.org/html/2511.05963v4) | Separate lookahead-probe track and E1 motivation; TinyStories probe protocol checked |
| R19 | [Cross-Architecture Model Diffing with Crosscoders (2026)](https://arxiv.org/html/2602.11729v1) | DFC shared/exclusive partitions and standard-crosscoder shared bias; methods excerpts inspected; implementation and applicability to our small GPTs still to validate |

Before implementing a paper-specific method, read its relevant methods, appendices, and released code, record the version, and list every adaptation. If a fresh result fails to replicate, preserve the negative result rather than adjusting the task until it appears.
