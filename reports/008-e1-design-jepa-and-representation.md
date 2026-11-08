# 008 — E1 design: JEPA for representation, and how to measure representation

- **Date:** 2026-11-06
- **Commit:** working tree on top of `230df18` (uncommitted). Started as a design record; step 1 (probes on E0) has since run.
- **Code:** `probes.py`, `data.py` (`load_unseen`); planned: the JEPA options in `train.py`
- **Reproduce:** step 1 as first run: `python probes.py --sweep-wd` at the time of the run (see the correction under Results). Corrected E0 baseline (criterion v3 protocol): `python probes.py --tag v2` → `runs/008/probes_v2.json`
- **Environment:** as 007 (Windows 11, torch 2.3.0 + CUDA 11.8, RTX 3080 Ti); probes in plain fp32

## Hypothesis

The owner's goal for JEPA is **a better internal representation**, not lower CE as such. That claim is only testable if "better representation" is measured directly. So this report does two things:

1. Picks the JEPA objectives to try in E1 (d384_l6, E0's budget).
2. Defines a representation test suite, built from current interpretability methods, that runs on E0 now and on E1 later.

The working hypothesis, from NextLat's theory (below): a latent-prediction loss pushes hidden states toward **belief states**, i.e. summaries of the story so far that are sufficient for its future. If that happens here, story state (who's in it, what's happened, where it's going) should be more linearly decodable from E1's residual stream *before* the text asks for it, at equal or near-equal val CE.

## Setup: what the literature offers (read 2026-11-06)

"Read" = I read the paper's HTML full text, or its abstract where marked. "Search only" = known from search summaries; not opened.

### JEPA objectives for language models

| method | what's predicted | from | loss | extra cost | tested where | read? |
|---|---|---|---|---|---|---|
| **LLM-JEPA** (Huang, LeCun, Balestriero, [2509.14252](https://arxiv.org/abs/2509.14252)) | last-token final-layer embedding of view 2 | view 1, through k appended [PRED] tokens (shared weights) | 1 − cosine, + next-token CE; λ grid 0.5–4 | ~1–2 extra forward passes | mostly fine-tuning (Llama, Gemma, OLMo, OpenELM, 1B-ish); one small from-scratch run (NL-RX-SYNTH 54.4 → 60.6%) | read (HTML) |
| **STP** (same authors, [2602.22617](https://arxiv.org/abs/2602.22617)) | direction h_t − h_r should continue h_r − h_s (random s < r < t) | the model's own hidden states; identity predictor | 1 − cos(h_t − h_r, h_r − h_s), λ ≈ 0.01 | negligible | fine-tuning only, 1–8B models; "16× less data" on one dataset | read (HTML) |
| **NextLat** (Teoh et al., MSR, [2511.05963](https://arxiv.org/abs/2511.05963)) | final-layer h_{t+1} (… h_{t+d}) | small MLP of (h_t, next token), rolled out d steps | Smooth L1 to stop-grad target + KL between frozen-head token distributions, + CE | small MLP; no extra transformer pass | from scratch: toy world models and 1.3B / 100B tokens on FineWeb-Edu (perplexity slightly worse, LAMBADA better, avg zero-shot +0.4); probes on **TinyStories** for tokens 1–20 ahead | read (HTML) |
| ProteinJEPA ([2605.07554](https://arxiv.org/abs/2605.07554)) | masked-position latents | — | latent + MLM | — | protein LMs; JEPA-only collapses; from scratch less reliable (v1) / needs MLM warm start (v2) | search only |

Takeaways:
- **LLM-JEPA needs paired views.** TinyStories doesn't have them, but TinyStories-Instruct has per-story summaries and features (from memory of the TinyStories paper; to check). That makes a story ↔ summary pair possible later.
- **STP has only been tested in fine-tuning.** Its "geodesic" assumption is a smoothness prior; whether it helps from scratch is open.
- **NextLat is the closest fit.** It works from scratch, needs no views, and its claim is about representations (belief states, lower effective rank). It's been probed on TinyStories before. Its LM gains at 1.3B are small and mixed, which is fine: our target is representation.
- **Every working version keeps the next-token loss.** JEPA-only fails in ProteinJEPA, so the CE term stays in E1.

### Interpretability methods that fit 12–27M models

| method | what it gives | cost here | status of the method |
|---|---|---|---|
| **Linear probes** on frozen residual streams, per layer | what's linearly decodable where (e.g. current speaker, names so far, tokens k ahead, story ending) | minutes | standard; a probe shows *decodable*, not *used* |
| **Activation patching / path patching** on templated prompts | the components (heads, MLPs, positions) that cause a specific behavior: a circuit | minutes per behavior | standard; the IOI-style circuit work |
| **Attention-head analysis** (induction, previous-token, name-mover patterns) | catalog of head roles | minutes | standard; the TinyStories paper itself noted interpretable heads (from memory) |
| **Sparse autoencoders (SAEs)** on the residual stream | a dictionary of sparse features, read off top activations | ~10–30 min per layer on the 3080 Ti for 8–16k latents | widely used. Benchmarks are noisy: per Chanin 2026 ([2605.18229](https://www.alphaxiv.org/abs/2605.18229), search only), k-sparse probing is the most reliable SAEBench metric, and two of them shouldn't be used. Absorption and fragmentation are known failure modes |
| **Transcoders + attribution graphs** (Anthropic circuit tracing, Mar 2025; open-source [circuit-tracer](https://pypi.org/project/circuit-tracer/)) | per-prompt causal graphs of features → logits | train one transcoder per MLP (6–8 here): hours. circuit-tracer ships with Gemma/Llama transcoders; a custom model needs its own and an adapter | the most complete "describe what it computes" tool; graphs keep error nodes, so they're partial. Training libraries exist ([CLT-Forge](https://arxiv.org/abs/2603.21014), abstract only; support for custom models not checked). A TinyStories walkthrough exists as a [blog post](https://lorenzoruggerii.github.io/blog/2025/transcoders-new) (search only) |
| **Geometry:** effective rank, linear CKA between models | compactness; whether E0 and E1 learned the same thing | seconds | NextLat used effective rank |

Relevant finding: Tang et al. 2026 ([2605.30233](https://arxiv.org/abs/2605.30233), ICML; abstract read) report that transformers *don't* incrementally maintain a world state while tracking entities. They gather what's relevant at the query token. That is the opposite of a belief state, and it's exactly what E1's probes can test: does JEPA make state available *before* the query?

## Can we extract circuits or describe what these models learn?

- **Specific behaviors: yes, with today's tools, at this scale.** Candidates where TinyStories gives clean templates and a known answer:
  1. **Name copying:** "Tom and Lily went to the park. Lily gave the ball to" → Tom. This is the IOI analog: induction and name-mover heads.
  2. **Pronoun agreement:** "Lily … she" vs. "Tom … he". This needs name → gender to be stored somewhere.
  3. **Quote closing:** `"` … `"`, including the mojibake variant.
  4. **Ending the story:** "The end." / "happily ever after." → EOT.
  
  For each, activation patching finds the heads and MLPs responsible, and the explanation can be checked by ablation. This is days of work, not weeks.
- **A full description of what the model learned: no.** Nobody can do that for any real LM. SAE features and attribution graphs give a partial dictionary and per-prompt mechanisms, with unexplained error terms. What's achievable is a ranked catalog: the head roles, a few hundred labeled SAE features per layer, and a handful of verified circuits.
- **Comparing models is the useful part.** The same suite on E0 and E1 turns "better representation" into numbers: probe accuracy, sparse-probe quality, circuit differences. It also connects to R1, the owner's distance/EM view, since an SAE is a sparse mixture-like code of the residual stream and can be tested as such.

## Plan

### Step 1 (R1, on E0 now): representation suite, `probes.py`

All probes are trained on activations from fit stories and scored on held-out val stories. Each runs on every layer of d384_l6 and d512_l8. Probes are linear (logistic or ridge), with a probe on the input embedding (layer 0) as the floor.

| probe | label (automatic from text) | what it tests |
|---|---|---|
| **future tokens** | the token at t + k, k = 1, 2, 4, 8, 16 | lookahead (NextLat's TinyStories probe) |
| **names so far** | which of the top ~200 names have appeared in the story | entity memory |
| **current subject** | the most recent name, or the name the next pronoun refers to (heuristic: the next he/she plus the last name of matching gender) | entity tracking |
| **future name** | whether a given already-seen name appears again later in the story | state *before* the query |
| **story progress** | fraction of the story done; tokens until EOT (bucketed) | global plan |
| **ending type** | whether the last sentence contains happy/sad words (lexicon-based, rough) | long-range plan |

Also: effective rank per layer, and linear CKA between the two sizes. Controls:
- the same probes on a randomly initialized model of the same shape;
- the same probes trained on shuffled labels.

### Step 2 (R1): circuits for the four behaviors above, by activation patching on templated prompts. Report the components found and the ablation check.

### Step 3: E1 runs on d384_l6 (21 min each), with everything else as in E0

- **E0 seed 1:** a second plain run. This gives seed noise for every metric; without it no difference is interpretable.
- **E1-NextLat:** MLP predictor of h_t (gradient flows into the model through it) + next-token embedding → h_{t+1}, with d = 1 and then 2. Smooth L1 to stop-grad h_{t+1} (after ln_f), plus KL through the frozen head. λ ∈ {0.1, 1} on tune.
- **E1-EMA-span:** the I-JEPA-style variant. An EMA copy of the model gives target h_{t+k} (k = 8, a future summary). A small predictor maps h_t to it, with 1 − cosine loss. This costs one extra forward pass without backward, planned at about +30% compute; that's an estimate, not a measurement. See "Compute matching" below for how budgets are defined.
- **E1-STP:** λ = 0.01. Nearly free, so it's included.
- **Control, multi-token prediction:** an extra head predicts token t + 2 directly. It separates "predicting latents" from "any future-prediction auxiliary loss".

Each run is scored on val CE, the sampling evaluation of 007, and the step-1 probe suite.

### Step 4 (optional): SAEs on one layer of E0 vs. the best E1, compared by k-sparse probing on the step-1 labels and by reading top-activating examples blind. Transcoders and attribution graphs only if steps 1–3 show a difference worth explaining.

## Decision criteria (stated before any run)

*Revised after step 1, still before any E1 run. The name probes failed the untrained-model control, so the binding criterion is the one under "Decisions / next" at the end. The original is kept below.*

- **"JEPA gives a better representation" means:** on val, the future-name, story-progress and future-token (k ≥ 4) probes improve by more than twice the E0 seed-to-seed difference, at a val CE no more than 0.02 nats/token worse than E0.
- If **multi-token prediction** gives the same probe gains, the gain is "future-prediction auxiliary loss", not JEPA specifically.
- If **probes improve but samples don't** (judges, blind reading), report it as such: the representation changed, the behavior didn't.
- If **no E1 variant beats seed noise**, JEPA at this scale and budget doesn't change the representation as measured, and the next question is whether the probes are the right measure.

## Results: step 1, probe suite on E0

> **Correction (2026-11-07, from an external review; each point checked).** The step-1 numbers below were produced by a protocol with four problems. They are kept as run. The E0 baseline has been rerun under the fixed protocol: see "Results: corrected E0 baseline" below.
>
> 1. **The test set overlapped fit.** 1,061 of the 3,000 val test stories are exact copies of fit stories (30% of val overall; see the correction in 007). Probe test stories now come from unseen val only.
> 2. **`to_end` can be read off absolute position.** Position plus the distribution of story lengths predicts it: the trained models already reach R² 0.44 at layer 0, before any attention. `to_end` is now also scored by a ridge on one-hot position alone (`to_end_position_only`), and only the improvement over that counts.
> 3. **The ending probe saw its answer.** Positions inside the final sentence had the label-defining words in their causal prefix, and stories cut by `--max-len` were labeled from a fragment. Now only positions before the last sentence starts are used, and only for complete stories.
> 4. **The protocol changed under the report.**
>    - The numbers below used per-layer weight-decay sweeps. The reproduce command for them is `python probes.py --sweep-wd` as of the fix (the default is now fixed weight decay).
>    - `FIXED_WD` first set fut_8 to 1e-2. Both trained models picked 1e-3 at their peak layers; 1e-2 came from early layers and the untrained model. That was my error, now 1e-3.
>
> Also: the label prior is *not* "the shuffled-label result in expectation", as written below. A probe fitted to shuffled labels scores at or below the prior on held-out data, so the prior is the stricter baseline. It still doesn't measure probe memorization capacity, which a control task would.
>
> And on interpretation: higher future-token gains mean later tokens are more linearly predictable from the representation (lookahead). They don't show that the model tracks story state.
>
> **Second review (2026-11-07), also checked and fixed:**
> 5. **The weight-decay split was over positions, not stories.** In `--sweep-wd` mode, positions from one story could fall on both sides of the selection split. It now holds out 20% of the training stories. The default fixed-weight-decay protocol doesn't use the split.
> 6. **`returns` treated cut stories as complete.** "The name never appears again" can't be known when the story was cut at 512 tokens (61 of the 3,000 original test stories were). For cut stories, "not again" is now invalid; "again" stays valid.

`python probes.py --sweep-wd` (protocol of this table, results in `runs/008/probes_v1_sweep.json`; defaults: 6,000 fit stories → 96k training positions, 3,000 val stories → 48k test positions, 16 per story, same positions for every model; `runs/008/probes.json`). Total 2 h 07 min, 95% of it in the five 4096-way future-token probes. Tested in `tests/test_probes.py`: labels on a hand-made story, the ending lexicon, the residual stream matching `forward`, CKA and effective rank.

Changes from the plan above:
- Label prior instead of a shuffled-label control. Probes start at the prior; see the correction above on how this relates to a shuffled-label control.
- "Names so far" was dropped in favor of `last_name` / `next_name` / `returns`.
- No pronoun probe.

Metric: held-out **gain in nats** over the label prior (classification), or R² (`to_end`). Last layer shown, peak layer in brackets when different.

| probe | prior CE | d384_l6 | d512_l8 | **d384_l6 untrained** |
|---|---|---|---|---|
| fut_1 | 6.00 | 3.62 | 3.79 | 1.41 [L0] → 1.25 |
| fut_2 | 6.02 | 1.87 | 1.98 [L7: 2.00] | 0.59 |
| fut_4 | 6.03 | 0.70 | 0.73 [L7: 0.75] | 0.17 |
| fut_8 | 6.06 | 0.27 | 0.27 | 0.085 |
| fut_16 | 6.07 | 0.087 | 0.096 [L7: 0.098] | 0.040 |
| to_end (R²) | — | 0.63 [L4: 0.70] | 0.67 [L5: 0.73] | 0.44 |
| returns | 0.52 | 0.15 [L5: 0.17] | 0.17 [L6: 0.18] | 0.10 |
| ending | 0.45 | 0.040 | 0.045 | 0.000 |
| last_name | 1.86 | 0.87 | 0.88 | **0.76** |
| next_name | 2.43 | 1.05 | 1.03 | **1.03** |

Per layer (gain), first to last layer:
- fut_4: d384 0.27 → 0.38 → 0.55 → 0.59 → 0.65 → 0.68 → 0.70. Untrained 0.15 → 0.17, flat.
- to_end: d384 0.44 → 0.59 → 0.69 → 0.69 → 0.70 → 0.69 → **0.63**. d512 peaks at L5 (0.73), then 0.73, 0.71, **0.67**.
- next_name: d384 0.12 → 0.69 → 0.71 → 0.68 → 0.64 → 0.77 → 1.05. **Untrained** 0.04 → 0.38 → 0.69 → 0.84 → 0.94 → 0.98 → 1.03.

Geometry:
- **Effective rank:** grows with depth in the trained models (d512 335 at L1 → 460 at L7), and falls in the untrained one (338 → 275).
- **Linear CKA** between d384 layer i and its best-matching d512 layer is 0.85–0.96. The matches fall at about the same relative depth (L3 ↔ L3, L5 ↔ L6, L6 ↔ L8).

Selected weight decay:
- fut_1 and fut_2 picked the smallest value in the grid (1e-3) in all 23 layer fits, so the grid edge may be holding them back slightly.
- fut_8, fut_16, returns and ending mostly picked 1e-2.

## Diagnosis

1. **The name probes don't measure learning.** The untrained network matches or nearly matches the trained ones on `next_name` (1.03 vs 1.03–1.05) and comes close on `last_name` (0.76 vs 0.87).
   - A random causal transformer averages its context, so which name tokens occurred is linearly readable from it.
   - "Which name comes next" is mostly "a name that has already appeared", so a bag of past tokens solves it.
   - Decodability without a control would have been misread here. As designed, these probes can't support claims about E1.
2. **The future-token probes do measure learning.** At k = 4, trained models gain 0.70–0.73 nats against 0.17 for the untrained one, and the gap stays large at k = 8 (3×) and k = 16 (2.3×). These are the lookahead probes NextLat used.
3. **Story progress and `returns` also beat the control** (R² 0.63–0.73 vs 0.44; 0.15–0.18 vs 0.10). Their gaps are smaller.
4. **Information not needed for the next token fades in the last layer.**
   - to_end peaks in the middle layers (L4–L5) and drops by 0.06–0.07 R² at the last layer in both models.
   - returns, and fut_2 to fut_16 in d512, also dip at the last layer.
   - The final layer specializes toward the next token. Mid-layer peaks are where E1 differences are most likely to show.
5. **The ending probe is close to empty** (0.04–0.05 nats over a 0.45 prior), though it's above the untrained network's 0. The lexicon label (83% "happy") is too crude to be a primary metric.
6. **The two sizes learn similar representations at similar relative depth** (CKA 0.85–0.96). Doubling parameters bought only slightly more decodable lookahead (fut_4 0.73 vs 0.70).
7. **Seed noise is unknown.** Every difference between trained models above is within an amount that a second seed might move. That's why E0 seed 1 is the first E1-stage run.

## Results: corrected E0 baseline (criterion v3 protocol, 2026-11-07)

**Run:** `python probes.py --tag v2` → `runs/008/probes_v2.json` (log alongside). The earlier sweep files are kept.

**Protocol:**
- fixed weight decay (`FIXED_WD`, with fut_8 at 1e-3);
- test stories from unseen val only;
- 96k training / 48k test positions (16 per story) from the same 6,000 fit / 3,000 unseen-val stories for every model;
- the ending label only before the last sentence of complete stories; `returns` censored for cut stories;
- the position-only ridge baseline for `to_end`.

**Cost:** 31.4 min wall (1,882 s, `total_s` in the JSON) on the 3080 Ti for three systems (d384_l6, d512_l8, d384_l6 untrained).

**Position-only `to_end` R² = 0.423** (47,456 test positions).

| metric (gain in nats over the prior; R² for to_end) | d384_l6 L4 (**primary**) | d384_l6 L6 (secondary) | d512_l8 L4 / L8 | d384_l6 untrained L4 |
|---|---|---|---|---|
| **fut_8** | **0.251** | 0.279 | 0.221 / 0.281 | 0.059 |
| **to_end R² − position-only** | **+0.273** (0.696) | +0.203 (0.626) | +0.287 / +0.242 | −0.004 (0.419) |
| fut_4 | 0.679 | 0.722 | 0.654 / 0.760 | 0.202 |
| fut_16 | 0.073 | 0.089 | 0.079 / 0.097 | 0.037 |
| returns | 0.183 | 0.164 | 0.188 / 0.177 | 0.106 |
| ending | 0.030 | 0.033 | 0.031 / 0.037 | 0.002 |
| last_name | 0.636 | 0.914 | 0.731 / 0.928 | **0.736** |
| next_name | 0.642 | 1.047 | 0.708 / 1.030 | **0.951** |
| effective rank | 341 | 335 | 437 / 443 | 281 |

**What this establishes:**
- **The E0 seed-0 reference for criterion v3:** fut_8 = 0.251 and to_end over position = +0.273, at layer 4 of d384_l6.
  - These are one seed. The criterion needs E0 seeds 1 and 2 under the same protocol before any E1 comparison.
- **Both primary metrics reflect training, not architecture or position.**
  - The untrained network gets 0.059 on fut_8.
  - On to_end it gets nothing beyond the position-only baseline (−0.004). The old 0.44 for the untrained model was all position.
- **Everything else from step 1 holds:**
  - The name probes still fail the untrained control: the untrained model *beats* the trained one at layer 4 on next_name (0.95 vs 0.64).
  - to_end still peaks mid-network and drops at the last layer.
  - The ending probe is still near zero.
- **Layer 4 vs the last layer:** the future-token gains are higher at the last layer (fut_8 0.279 vs 0.251), while to_end over position is higher at layer 4. The criterion fixes layer 4 as primary in advance, so this doesn't change it.

## Decisions / next

- **Revised E1 criterion, fixed now, before any E1 run.** "JEPA gives a better representation" means:
  - fut_4, fut_8 and fut_16 at their peak layer, and to_end at its peak layer, improve by more than twice the |E0 seed 0 − seed 1| difference;
  - with val CE no more than 0.02 nats/token worse.

  The name probes are reported but not used. `returns` and `ending` are secondary.
- **Faster, fixed-capacity probing for comparisons:**
  - weight decay fixed per probe at the value E0 selected (fut_1/2/4 and names 1e-3; fut_8/16, returns, ending 1e-2);
  - the ridge sweep stays.

  The same probe capacity for every model makes comparisons cleaner, and runtime drops to about a quarter.
- **Next:** implement the E1 options in `train.py`. Run order: E0 seed 1, then NextLat, then the others from the plan above.

### Criterion, version 3 (2026-11-07, after the review; still before any E1 run; supersedes the two above)

- **One protocol for both sides:** fixed weight decay (`FIXED_WD`), test stories from unseen val, the same 96k/48k positions. E0 is rescored under it before E1 is compared.
- **Layers fixed in advance, not picked per model on val:** layer 4 of d384_l6 is primary (the E0 peak region), and the last layer (6) is secondary.
- **Primary metrics:**
  - fut_8 gain;
  - to_end R² minus the position-only R².
  
  fut_4 and fut_16 are secondary. The name probes, `returns` and `ending` are reported only.
- **Noise from seeds, not one pair:** 3 seeds of E0 d384_l6 and 3 seeds of any E1 arm a claim is made about, 21 min each.
- **A claim needs:**
  - for both primary metrics, E1 mean − E0 mean > 2 × the standard error of the difference, computed from the seed standard deviations;
  - val-unseen CE no more than 0.02 nats/token worse.
  
  With 3 seeds this is a crude threshold. Any positive result is exploratory until it replicates with new seeds.
- **The claim is limited** to "more future-predictive linear information at layer 4". It is not "tracks story state", which would need an intervention test (claim 3 in the North Star note).

### Compute matching (2026-11-07, after a second review)

- **The budget is the number of training targets: 14,678 steps × 32,768 tokens, approximately one corpus-equivalent budget.** Windows are sampled with replacement, so this is not a complete pass in which every fit token appears once. At this budget, matched seeds use the same sampled batches across arms.
- **Each arm's extra cost is measured, not estimated:**
  - `train_s` is optimizer-step time only;
  - `wall_s` is the whole loop, including monitoring evals and checkpoints;
  - `monitor_s` is the monitoring share.
  
  All three are recorded from this change on. E0's `train_s` (2,268 s for d512, 1,260 s for d384) is training-loop time; monitoring added another 109 s (d512), which wasn't counted.
- **Equal-compute claims need a second comparison.** If an arm costs more than 10% extra `train_s`, then before any equal-compute claim, CE-only d384_l6 is also trained with the measured extra fraction of steps. Same schedule shape; seeds as in criterion v3. Without that, the claim is "same data", not "same compute".

## E1-NextLat implementation (2026-11-08)

- **Code:** `nextlat.py`, with `--aux nextlat` in `train.py`; tests in `tests/test_nextlat.py`. Outputs go to `runs/010/`.
  - `python train.py --name nextlat_l<λ>_s<k> --aux nextlat --lam <λ> --seed <k> --run-dir 010`
- **Follows the paper's Appendix C:**
  - The latent dynamics model is a 3-layer GELU MLP over LayerNorm([h_t; e(x_{t+1})]), with output h_t + delta, rolled out d steps with teacher-forced tokens.
  - The loss is CE + λ_h · SmoothL1(sg[h_{t+i}], ĥ_{t+i}) + λ_KL · KL(p(·|sg[h_{t+i}]) ‖ p(·|ĥ_{t+i})), with the output head frozen in the KL. Both aux terms are averaged over the d steps.
  - The paper uses λ_h = λ_KL = 1 on TinyStories; `--lam` sets both.
- **Our choices where the paper is silent or the scale differs:**
  - h is taken after `ln_f`, so head(h) is the model's own logits.
  - The token embedding is the model's own (tied) embedding, and receives aux gradient.
  - The MLP width is 8/3 · d_model = 1,024, the paper's 2048/768 ratio. That is 2.23M aux parameters, about 18% of the model; they're used only in training and saved under `"aux"`.
  - The last layer is zero-initialized, so the predictor starts as ĥ_{t+1} = h_t.
- **Paired with E0:** the predictor is created after the GPT and draws no batches. So E1 seed k starts from the same weights and sees the same batches as E0 seed k.
- **Checked by tests:**
  - with λ = 0 the gradients equal CE-only bit for bit;
  - targets and the KL's target logits get no gradient;
  - positions that are only targets get no gradient;
  - the KL matches `F.kl_div`;
  - the checkpoint's `"model"` loads as a plain GPT, so `probes.py` and the interpretability code work unchanged.
- **Measured cost (300-step pilots, λ = 1, `runs/010/pilot_nextlat_d*.json`):**

  | arm | `train_s`, 300 steps | tok/s | vs E0 | GPU peak |
  |---|---|---|---|---|
  | E0 | 25.6 s | 385k | — | 4.6 GB |
  | NextLat d = 1 | 36.1 s | 273k | **+41%** | 6.2 GB |
  | NextLat d = 2 | 46.1 s | 213k | **+80%** | 7.6 GB |

  - Most of the extra cost is the second pass through the 4,096-way head and the two fp32 softmaxes for the KL.
  - A full d = 1 run is about 30 min.
  - The overhead is above 10%, so the compute-matching rule above applies: an equal-compute claim needs CE-only d384_l6 trained for 1.41× the steps (about 20.7k), 3 seeds. Without that the comparison is "same data".
- **Early CE is slower:** at step 300, tune-prefix CE is 3.65 (d = 1) against 2.99 for E0. That's the start of training only. Whether the gap closes by the end is what the λ = 0.1 vs 1 runs decide.

## Results: E0 at 3 seeds, and first NextLat runs (2026-11-08)

- **Runs:** `bash runs/010/run_e1_lam.sh`, then `python probes.py --ckpt-dir runs/010 --models nextlat_l0.1_s0 nextlat_l1_s0 --random-init --tag v2_nextlat_s0`.
- **Outputs:**
  - `runs/008/probes_v2_seeds12.json` (E0 seeds 1–2);
  - `runs/008/probes_v2_nextlat_s0.json`;
  - `runs/010/nextlat_l*_s0.json`.
- Same probe protocol (criterion v3) as the seed-0 baseline. The two probe runs took about 9 min each.

**Language modeling** (nats/token; E0 is the 3-seed mean from report 007):

| | val | val_unseen | Δ val_unseen vs E0 | `train_s` |
|---|---|---|---|---|
| E0 (3 seeds) | 1.3648 | 1.3845 | — | 1,232 (mean) |
| NextLat λ = 0.1, d = 1 | 1.3643 | 1.3833 | −0.001 | 1,667 (+35%) |
| NextLat λ = 1, d = 1 | 1.4127 | 1.4302 | **+0.046** | 1,666 (+35%) |

- **λ = 0.1 costs nothing in CE.** Its tune curve tracks E0 seed 0 within 0.003 at every checkpoint.
- **λ = 1 is 0.046 worse on val_unseen,** over the 0.02 allowance. It can't count as a win, whatever its probes show.
- **The full-run overhead is +35% `train_s`** against the E0 3-seed mean (1,232 s), and +32% against same-seed E0 (1,260 s). That's lower than the pilot's 41%. The compute-matching rule applies.

**Probes** (E0 seeds 0/1/2, then the difference from the E0 mean for one NextLat seed). The "2 SE" column is what a one-seed difference would need, assuming the E1 seed SD equals E0's; it's a guide only, since the criterion needs 3 E1 seeds.

| layer, metric | E0 seeds | E0 mean ± SD | λ = 0.1 | λ = 1 | 2 SE (1 vs 3 seeds) |
|---|---|---|---|---|---|
| **L4 fut_8** (primary) | 0.251 / 0.257 / 0.244 | 0.250 ± 0.007 | **+0.015** | +0.097 | 0.015 |
| **L4 to_end − position** (primary) | 0.273 / 0.257 / 0.268 | 0.266 ± 0.008 | **+0.023** | +0.043 | 0.019 |
| L6 fut_8 | 0.279 / 0.279 / 0.280 | 0.279 ± 0.000 | +0.077 | +0.191 | 0.001 |
| L6 to_end − position | 0.203 / 0.209 / 0.226 | 0.213 ± 0.012 | +0.072 | +0.121 | 0.027 |

- **E0 seed noise is small:** fut_8 SD 0.007 at L4 and 0.0003 at L6; to_end SD about 0.01.
- **λ = 0.1 at layer 4 (primary):**
  - both differences are about at the one-seed 2 SE line, +0.015 and +0.023;
  - promising, but not a claim until seeds 1 and 2.
- **λ = 0.1 at layer 6 (secondary):**
  - large gains, far beyond seed noise: fut_8 +0.077 (+28%), to_end +0.072;
  - next-token probe performance is similar but slightly lower (fut_1 3.640 vs 3.653), while future-token probe performance improves; this does not establish that next-token information is unchanged or lost;
  - this is the expected place, since the loss acts on the final hidden state.
- **λ = 1 shifts the representation further,** with fut_8 +0.097 at L4 and +0.191 at L6.
  - Its effective rank at L6 drops from 333 to 290, the compactness NextLat reports.
  - But it costs CE, so it shows a tradeoff, not a win.
- **Name probes:** they still fail the untrained-model control, so they're reported only. They rise at L6 for both λ (next_name 1.31 and 1.74, against 1.03–1.06 for E0).

**Reading.**
- NextLat at λ = 0.1 makes the final layer markedly more predictive of the future at no CE cost. The pre-registered layer-4 effect is small and needs the other two seeds.
- What it doesn't show yet:
  - **Is it latent prediction specifically?** That needs the multi-token-prediction control.
  - **Is it the +35% compute?** That needs a compute-matched E0.
  - **Is it "better story state"?** That needs an intervention test, not a probe.
- **λ choice:** λ = 0.1 is chosen for the 3-seed arm. It's the only value tried that passes the CE allowance.

**Next:** NextLat λ = 0.1 seeds 1 and 2 (about 29 min each); then the multi-token-prediction control and the compute-matched E0 (1.35× steps), 3 seeds each.

## Results: NextLat λ = 0.1 vs E0, 3 seeds each (2026-11-08)

- **Runs:**
  - `python train.py --name nextlat_l0.1_s<k> --aux nextlat --lam 0.1 --seed <k> --run-dir 010` for k = 1, 2;
  - `python probes.py --ckpt-dir runs/010 --models nextlat_l0.1_s1 nextlat_l0.1_s2 --random-init --tag v2_nextlat_l0.1_s12` → `runs/008/probes_v2_nextlat_l0.1_s12.json`.
- **Budget:** both arms train for **one corpus-equivalent budget** (approximately 481M training targets) and see the same sampled batches seed for seed. Random windows are sampled with replacement; individual fit positions can repeat or remain unseen. These are fixed-budget endpoints, not demonstrated convergence points.

**Language modeling** (nats/token, mean ± SD over 3 seeds):

| | val | val_unseen | `train_s` |
|---|---|---|---|
| E0 | 1.3648 ± 0.0012 | 1.3845 ± 0.0010 | 1,232 |
| NextLat λ = 0.1 | 1.3618 ± 0.0025 | 1.3811 ± 0.0022 | 1,683 (+37%) |
| difference | −0.003 | **−0.003** (about 2.4 SE) | |

NextLat isn't worse; if anything it is slightly better on CE. That passes the 0.02 allowance with room to spare.

**Probes** (mean ± SD over 3 seeds; SE of the difference from both arms' seed SDs; the criterion needs > 2 SE):

| layer, metric | E0 | NextLat λ = 0.1 | difference | difference / SE |
|---|---|---|---|---|
| **L4 fut_8** (primary) | 0.250 ± 0.007 | 0.277 ± 0.013 | **+0.026** | **3.1** |
| **L4 to_end − position** (primary) | 0.266 ± 0.008 | 0.287 ± 0.008 | **+0.021** | **3.2** |
| L4 fut_1 | 3.090 ± 0.025 | 3.084 ± 0.025 | −0.007 | −0.3 |
| L4 fut_2 / fut_4 / fut_16 | 1.722 / 0.679 / 0.074 | 1.778 / 0.730 / 0.084 | +0.056 / +0.051 / +0.010 | 4.2 / 5.3 / 4.3 |
| L6 fut_8 | 0.279 ± 0.000 | 0.355 ± 0.003 | +0.076 | 44 |
| L6 to_end − position | 0.213 ± 0.012 | 0.286 ± 0.002 | +0.074 | 11 |
| L6 fut_1 | 3.652 ± 0.002 | 3.640 ± 0.002 | −0.012 | −7.7 |
| L6 fut_2 / fut_4 / fut_16 | 1.885 / 0.720 / 0.089 | 2.105 / 0.857 / 0.113 | +0.220 / +0.138 / +0.024 | 76 / 47 / 43 |

- **Effective rank** (E0 → NextLat):
  - L4: 341 / 340 / 342 → 336 / 338 / 337;
  - L6: 335 / 332 / 334 → 325 / 322 / 324.
  
  Slightly more compact at both layers, in all seeds.
- **Name probes** (reported only; they fail the untrained control) rise at both layers for every seed. At L6, next_name goes from 1.03–1.06 to 1.31–1.32.

**Against criterion v3:** both primary metrics improve by more than 2 SE (3.1 and 3.2), and CE is no worse. So NextLat λ = 0.1 meets the criterion: **better linear decodability of future tokens and story progress at layer 4, at equal data and no CE cost.** With 3 seeds this is exploratory until it replicates with new seeds.

**Reading.**
- **Future-token probe improvements extend across horizons 2–16 and are larger at L6 than L4.**
  - At L4, fut_1 is similar and gains appear from fut_2 on. The gains do not increase monotonically with horizon: at L6 they are +0.220, +0.138, +0.076 and +0.024 nats for horizons 2, 4, 8 and 16.
  - At L6 the effects are consistent across seeds: fut_8 gain over the label prior increases by 27%, and to_end R² above the position baseline increases by 35%. These are relative changes in the probe metrics, not equivalent increases in model accuracy or reasoning ability.
  - The L6 next-token probe gain decreases slightly (fut_1 −0.012), while future-token probe gains increase. This establishes a difference in performance under the specified linear probes, not a loss of next-token information; the model's own next-token loss improves slightly.
- **The latent loss is attached to the final hidden state, and its gradients propagate through earlier layers.** The L4 results show an upstream representation change as well as a final-layer change; attachment at the final layer does not restrict learning to that layer.

**What this doesn't establish:**
- **Latent prediction specifically:** the multi-token-prediction control could give the same gain.
- **Equal compute:** NextLat used 37% more `train_s`. A CE-only E0 trained for 1.37× the steps is the same-compute comparison.
- **Better story state:** these are linear probes; "the model uses this information" needs an intervention test.
- **Longer training or a learning trajectory:** these comparisons are at one corpus-equivalent budget. Probes at multiple training checkpoints and longer runs are needed to determine whether the difference emerges earlier, persists, or disappears with further training.

**Next:** the multi-token-prediction control (3 seeds), then the compute-matched E0 (3 seeds).

## Multi-token-prediction control: implementation (2026-11-08)

- **Code:** `mtp_loss` in `nextlat.py`, `--aux mtp` in `train.py` (`--mtp-k`, default 2); tests in `tests/test_nextlat.py`.
  - `python train.py --name mtp_k2_l0.1_s<k> --aux mtp --lam 0.1 --seed <k> --run-dir 010`
- **Design:** kept as close to NextLat as possible, so the only difference is the target.
  - The same 3-layer GELU MLP with a residual (width 1,024, zero-initialized last layer), applied to LN(h_t) only, with no next-token input.
  - It predicts token t + 2 by CE through the same frozen output head, so the aux gradient again reaches the model only through h_t.
  - NextLat's d = 1 predicts h_{t+1}, whose head distribution is over x_{t+2}; the control predicts x_{t+2} directly, without being told x_{t+1}.
  - The same seeds give the same initial weights and batches as E0 and NextLat.
- **Tests:**
  - the targets are exactly k ahead;
  - the head gets no aux gradient;
  - with λ = 0 the gradients equal CE-only.
- **The weight is the same hyperparameter value as NextLat, λ = 0.1.**
  - The loss scales differ: at step 300 the control's aux CE is 4.6 nats, so λ adds about 0.46; NextLat's two terms added about 0.06 by the end.
  - So the control isn't weaker than NextLat in loss terms; if anything it pushes harder.
- **Measured cost (300-step pilot):**
  - `train_s` 31.6 s against E0's 25.6 s, i.e. **+23%** (NextLat's pilot was +41%);
  - 1.84M aux parameters;
  - GPU peak 5.4 GB.
  
  Early CE is unaffected: tune CE at step 300 is 2.993 against E0's 2.992. NextLat was 3.65 at the same point with λ = 1.

## Results: multi-token-prediction control, 3 seeds (2026-11-08)

- **Runs:**
  - `python train.py --name mtp_k2_l0.1_s<k> --aux mtp --lam 0.1 --seed <k> --run-dir 010` for k = 0, 1, 2;
  - `python probes.py --ckpt-dir runs/010 --models mtp_k2_l0.1_s0 mtp_k2_l0.1_s1 mtp_k2_l0.1_s2 --random-init --tag v2_mtp_k2_l0.1` → `runs/008/probes_v2_mtp_k2_l0.1.json`.
- **Setup:** one epoch, with the same seeds, initial weights and batches as E0 and NextLat.

**Language modeling:**
- val_unseen is 1.3811 / 1.3795 / 1.3758, mean 1.3788: 0.006 better than E0 (1.3845) and 0.002 better than NextLat (1.3811).
- `train_s` averages 1,532 s, +24% over E0; NextLat was +37%.
- The aux CE (predicting t + 2 from h_t) ends at 2.56 nats.

**Probes** (3 seeds per arm; differences in units of the SE of the difference):

| layer, metric | E0 | NextLat λ = 0.1 | MTP control | MTP − E0 | NextLat − MTP |
|---|---|---|---|---|---|
| **L4 fut_8** (primary) | 0.250 | 0.277 | 0.266 | +0.016 (2.9 SE) | +0.011 (1.3 SE) |
| **L4 to_end − position** (primary) | 0.266 | 0.287 | 0.282 | +0.016 (3.4 SE) | +0.005 (1.0 SE) |
| L4 fut_2 / fut_4 / fut_16 | 1.722 / 0.679 / 0.074 | 1.778 / 0.730 / 0.084 | 1.772 / 0.712 / 0.081 | +3.6 / +5.5 / +3.6 SE | +0.4 / +1.6 / +1.2 SE |
| L4 effective rank | 341.0 | 337.2 | 339.8 | −1.3 SE | −3.4 SE |
| L6 fut_1 | 3.652 | 3.640 | 3.659 | +3.7 SE | −11 SE |
| L6 fut_2 | 1.885 | 2.105 | 2.126 | +48 SE | −3.9 SE |
| L6 fut_4 / fut_8 / fut_16 | 0.720 / 0.279 / 0.089 | 0.857 / 0.355 / 0.113 | 0.829 / 0.333 / 0.105 | +31 to +39 SE | **+9 to +10 SE** |
| L6 to_end − position | 0.213 | 0.286 | 0.259 | +6.1 SE | **+8.2 SE** |
| L6 effective rank | 333.7 | 323.8 | 331.3 | −2.1 SE | −6.8 SE |

**Reading.**
- **The control also meets criterion v3 at layer 4.** Both primary metrics are > 2 SE over E0, at slightly better CE. NextLat's layer-4 numbers are higher, but not separably so (1.3 and 1.0 SE). **So the layer-4 result is "a future-prediction auxiliary loss helps", not something specific to latent prediction.**
- **At layer 6 the two differ clearly, in a pattern that fits their targets:**
  - The control is best exactly where it was trained, at fut_2, and is also slightly better at fut_1.
  - NextLat's probes score higher further out (fut_4 to fut_16, +9 to +10 SE) and on story progress (+8 SE), and slightly lower on fut_1.
  - So, under these linear probes, NextLat's final layer makes tokens 4–16 ahead and story progress more linearly decodable than the control's does, even though its own target is only one step ahead. *Narrowed after review:* that's a statement about linear decodability of these targets, not about how much story-level or next-token information the layer holds, or how it's used.
- **NextLat's representations are more compact** (lower effective rank at both layers); the control's barely change.
- **Caveats:**
  - one λ for each;
  - the control costs less compute (+24% against +37%);
  - all of it is after one epoch, and linear probes only.
- **Where this leaves E1:** NextLat is the comparison arm, not the goal. The project's JEPA arm is LLM-JEPA on summary–story pairs (report 010). These results set the bar it will be measured against: E0, NextLat, and this control.
