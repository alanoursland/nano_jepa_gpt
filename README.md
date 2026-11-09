# nano_jepa_gpt

**Build a small language model from scratch, on one consumer GPU, that writes text with interesting behavior. Then find out what JEPA-style training adds at this scale.**

Three goals, in order of priority:

1. **A small LLM that works.** Trained from scratch on TinyStories, it should write coherent stories that are not trivial to predict. It won't be a frontier model.
2. **JEPA at small scale.** Add a JEPA-style latent-prediction objective to the same model, at the same compute, and measure what changes.
3. **Research track.** Use the trained models to test ideas from the distance/EM view of neural networks (Oursland's papers below). The long-range, frontier goal is to *construct* networks algorithmically instead of training them. Partial steps are testable now: statistical initialization, interpreting trained layers as mixtures. Building a whole network without SGD isn't. See [`notes/compiler-design.md`](notes/compiler-design.md).

The project originally put goal 3 at its center: a layer-by-layer "statistical compiler" designed with Gemini. Reports 001–005 tested pieces of it, and Gemini later said the multi-layer design had been improvised. [Report 006](reports/006-project-reframing.md) records the change of direction.

---

## What "interesting behavior" means here

It's subjective, so it isn't defined in advance. Two necessary conditions are:
- **Coherent:** "The man sat house on the big red dog" fails.
- **Not trivial to predict:** a model that always tells the same story fails.

The two pull against each other, and sampling temperature trades one for the other. So a model is judged by its **frontier**: how much unpredictability it reaches at a given level of coherence. Each model is sampled from fixed prompts at several temperatures (about 0.6–1.2) and measured on:

| side | measure |
|---|---|
| unpredictable | distinct n-grams and similarity between stories from the same prompt; **novelty**, the fraction of generated 8-grams absent from the fit split (TinyStories is formulaic, so this catches template recombination); repetition within a story |
| coherent | perplexity of the samples under an independent, stronger judge model (fluency); story-level consistency of characters, objects and events, optionally graded by an LLM judge as in the TinyStories paper |
| the final call | **blind pairwise reading:** two stories, one per model, same prompt and temperature, model hidden; pick the more interesting. 20–30 pairs per comparison |

Held-out cross-entropy (nats/token on the official validation split) is still reported for every model, since it is the most reliable single number. KN-5 samples serve as a reference: its cross-entropy is decent, but it can't see past 4 tokens, so it should be locally fluent and globally aimless. If the metrics can't tell it apart from a GPT, the metrics are wrong.

## Plan

| ID | Question | Setup |
|---|---|---|
| E0 | Does a small GPT work here, and how good is it? | Standard GPT, random init, AdamW, on the fit split with the BPE-4096 tokenizer. Roughly 10–30M parameters, chosen in its report. Val CE against steps and wall-clock, measured time and memory, plus the sampling evaluation above (with KN-5 samples and the blind-pair tool). |
| E1 | What does a JEPA auxiliary loss add? | E0's model and compute, with and without a latent-prediction term next to next-token CE. Variants (a stop-gradient/EMA target vs. SIGReg, what is predicted, how far ahead) are chosen in its report. Same comparisons as E0. Known risks: centroid collapse when squared error replaces CE (so CE stays), and multi-token prediction has been reported to hurt small models (to verify). |
| R1 | Do the distance/EM interpretations describe trained layers? | On E0/E1 checkpoints: do attention and MLP units behave like the mixture picture (responsibilities, prototypes, effective rank)? |
| R2 | Does statistical initialization help SGD? | The same architecture initialized from statistics (spectral embeddings first; report 005 shows they beat random at small width) vs. random init, then the same training. Steps and FLOPs to a fixed val CE, init cost included. |
| R3 | (frontier) Algorithmic construction | [`notes/compiler-design.md`](notes/compiler-design.md). Pieces are tested as they become well posed (reports 004–005 did Stage 1 and a single Stage 3 block). |

## Literature

**Planned E1 extension:** [JEPA with a distance-based auxiliary loss](reports/010-llm-jepa-summary-story-data.md#planned-experiment-jepa-with-a-distance-based-auxiliary-loss-2026-11-09). A shared Mahalanobis prototype head converts small distances into feature compatibilities; the story predicts the summary's compatibilities, with explicit volume control. Report 010 contains the derivation, independent-label and categorical alternatives, matched cosine controls, and pilot decision rules. Proposed only; not implemented or run.

External claims, including those in papers and from AI reviewers, are hypotheses until checked here. Several citations entered the project through Gemini.

| Source | Used for | Verified? |
|---|---|---|
| Eldan & Li, *TinyStories* (2023) | the dataset; small models can write coherent stories; LLM-graded evaluation | known paper |
| Balestriero & LeCun, *LeJEPA* ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) | SIGReg anti-collapse regularizer, a candidate for E1 | believed real; check details before use |
| Huang, LeCun & Balestriero, *LLM-JEPA* (2025, as recalled; arXiv ID to find) | a JEPA loss added to LLM training, the closest prior work to E1 | to verify |
| Gloeckle et al., multi-token prediction (Meta, 2024) | reported to help at large scale and hurt small models; a warning for E1 | to verify |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302)) | spectral JEPA optimum Φ(z) = (v₁…v_k)(z)/√p(z) (the basis of compiler Stage 1) | **not verified**: came from Gemini; existence and content to check |
| *The JEPA Paradox in Language* ([arXiv:2607.23531](https://arxiv.org/abs/2607.23531)) | squared-error latent prediction collapses toward the centroid on branching text | **not verified**: came from Gemini; existence and content to check |
| Oursland, [2410.19352](https://arxiv.org/abs/2410.19352), [2502.02103](https://arxiv.org/abs/2502.02103), [2512.24780](https://arxiv.org/abs/2512.24780), [2601.06478](https://arxiv.org/abs/2601.06478) | linear + \|·\| as Mahalanobis distance; OffsetL2; gradient descent as implicit EM on LSE objectives; volume control for LSE models | the author's own papers |

## Data and metric

- **TinyStories** (`roneneldan/TinyStories`, HF). Byte-level BPE, vocab 4096, trained on fit. Cached under `data/` (gitignored).
- **Splits** (fixed; `data.py`):
  - fit = HF train minus its last 20,000 stories (481M tokens);
  - tune = those last 20,000 stories, used for every selection;
  - val = the official validation split, scored once per selected configuration.
- **Metric:** nats/token on val, and nats/byte (tokenizer-independent).
- **Overlap:** about 30% of val (and 28% of tune) stories are exact copies of fit stories (report 008). The headline split is now **val unseen** (`data.load_unseen`), scored alongside full val.
- **Reference numbers so far** (val nats/token, report 004):
  - KN-5: 2.246;
  - KN-3: 2.818;
  - best single-mixture-block feature model: 3.242.

## How this project works

- **Every attempt gets a report** in [`reports/`](reports/) (template in `reports/README.md`). Reports aren't rewritten after the fact; later reports correct earlier ones and link back.
- **Every number names its split,** and held-out cross-entropy is the headline. Fit-set numbers are diagnostics.
- **Comparisons are same-architecture, with controls,** e.g. random init or random features next to anything statistical. Outcomes that would change the plan are written down before the run.
- **Measure, don't estimate:** time and peak memory per stage, no throughput claims without measurement. Record commit, command, seeds, device, versions, and deterministic mode.
- **Numerics:** sufficient statistics in float64; eigensolves in float64 on the CPU for matrices up to about 10k.

**Machine:** Windows 11, RTX 3080 Ti 12 GB, Anaconda base Python.
- Guard entry points with `if __name__ == "__main__":`, use DataLoader `num_workers=0`, and don't rely on `torch.compile`.
- Code also runs with `--device cpu` for quick checks.
- Sustained ~350 W GPU load caused one display-driver reset (report 004). A lower power limit is worth considering for long runs.

## Development history

- [000](reports/000-kickoff-literature.md): literature review and framing.
- [001](reports/001-recipe-prototype-v1.md), [002](reports/002-recipe-prototype-v2.md): Gemini's compiler prototypes. v1 crashes. v2 runs, but its attention is uniform and it is worse than a bigram table on its own training set.
- [003](reports/003-plan-revision-after-review.md): plan revision after external review.
- [004](reports/004-baseline-set-b.md): baseline set B. KN-5 2.246 val nats/token. The spectral embedding as specified is worse than random features; degree regularization brings it level. One mixture block adds ~0.09 nats; EM ≈ k-means++ seeding.
- [005](reports/005-spectral-first-layer.md): spectral first layer. Part A: the regularized spectral embedding beats random by 0.6 nats at width 8, shrinking to a tie at 256, and the window readout is still improving with width. Part B (pairwise features + CCA layer, JEPA heads, one-hot additive ceiling) is designed and implemented but not run.
- [006](reports/006-project-reframing.md): reframing. A trained small GPT becomes the main line, JEPA is tested on it, and the compiler moves to a research track.
- [007](reports/007-e0-small-gpt.md): E0. A 27.5M GPT reaches 1.257 val nats/token (KN-5: 2.246) in 38 minutes and writes story-shaped text with semantic slips; it dominates KN-5 on the coherence–novelty frontier.
- [008](reports/008-e1-design-jepa-and-representation.md): E1 design. JEPA's goal is a better representation, so representation is measured directly: probes, circuits, SAEs. NextLat-style latent prediction is the main candidate.

## Layout

```
data.py              # TinyStories splits (fit / tune / val) + BPE-4096 tokenizer, cached under data/
ngram.py             # add-k and interpolated Kneser-Ney n-grams
spectral.py          # window co-occurrence kernel, (regularized) spectral embedding
model.py             # diagonal-GMM block whose forward is Linear([z², z]); explicit EM
readout.py           # softmax readouts on fixed features (incl. the one-hot additive head)
baselines.py         # baseline runner (reports 004, 005)
context_spectral.py  # pairwise features, CCA layer, JEPA-ridge head (report 005 Part B)
context_layer.py     # report 005 Part B runner
gpt.py               # small GPT + exact held-out scorer stream_ce (E0, E1)
train.py             # resumable GPT training (report 007)
sample_eval.py       # sampling evaluation: novelty, diversity, judges, KN-5 samples, blind pairs
tests/               # GMM gate, n-gram normalization, Part B linear algebra, GPT scorer, sampling metrics
reference/           # Gemini's recipe prototypes as received (+ minimal fixes)
notes/               # the original compiler design (research track)
reports/             # one report per attempt
```

## Status

E0 is done (report 007): d512_l8 at T = 0.8–0.9 is the reference. Pending: the owner's blind reading (`runs/007/blind/pairs.md`). Next: [report 008](reports/008-e1-design-jepa-and-representation.md) — a representation probe suite and circuits on E0 (`probes.py`), then E1 (JEPA variants on d384_l6) judged on those probes as well as CE and samples. Report 005 Part B is ready to run (`runs/005/run_partb.sh`) and isn't blocking; its one-hot ceiling and statistical-layer results feed R2/R3.
