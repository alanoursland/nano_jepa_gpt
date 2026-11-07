# 008 — E1 design: JEPA for representation, and how to measure representation

- **Date:** 2026-11-06
- **Commit:** none. Design record; no code ran.
- **Code:** n/a (planned: `probes.py`, a JEPA option in `train.py`)
- **Reproduce:** n/a
- **Environment:** n/a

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
- **E1-EMA-span:** the I-JEPA-style variant. An EMA copy of the model gives target h_{t+k} (k = 8, a future summary). A small predictor maps h_t to it, with 1 − cosine loss. This costs one extra forward pass without backward, about +30% compute. The CE-only run then gets 30% more steps for matched compute.
- **E1-STP:** λ = 0.01. Nearly free, so it's included.
- **Control, multi-token prediction:** an extra head predicts token t + 2 directly. It separates "predicting latents" from "any future-prediction auxiliary loss".

Each run is scored on val CE, the sampling evaluation of 007, and the step-1 probe suite.

### Step 4 (optional): SAEs on one layer of E0 vs. the best E1, compared by k-sparse probing on the step-1 labels and by reading top-activating examples blind. Transcoders and attribution graphs only if steps 1–3 show a difference worth explaining.

## Decision criteria (stated before any run)

- **"JEPA gives a better representation" means:** on val, the future-name, story-progress and future-token (k ≥ 4) probes improve by more than twice the E0 seed-to-seed difference, at a val CE no more than 0.02 nats/token worse than E0.
- If **multi-token prediction** gives the same probe gains, the gain is "future-prediction auxiliary loss", not JEPA specifically.
- If **probes improve but samples don't** (judges, blind reading), report it as such: the representation changed, the behavior didn't.
- If **no E1 variant beats seed noise**, JEPA at this scale and budget doesn't change the representation as measured, and the next question is whether the probes are the right measure.

## Results / Diagnosis / Decisions

(pending; this is a design record. Next: step 1, `probes.py` on E0.)
