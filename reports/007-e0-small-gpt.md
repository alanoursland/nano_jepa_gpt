# 007 — E0: small GPT trained from scratch

- **Date:** 2026-11-06
- **Commit:** working tree on top of `230df18` (uncommitted: `gpt.py`, `train.py`, `sample_eval.py`, `ngram.py` `kn_next_logprob`, tests)
- **Code:** `gpt.py`, `train.py`, `sample_eval.py`
- **Reproduce:**
  ```
  python -m pytest -q
  bash runs/007/run_e0.sh          # = the two commands below
  python train.py --name d512_l8 --d-model 512 --n-layer 8 --n-head 8
  python train.py --name d384_l6 --d-model 384 --n-layer 6 --n-head 6
  ```
  Throughput pilot: the same with `--name pilot_d<d>_l<L> --max-steps 300 --eval-every 300 --no-final-eval`.
- **Environment:** Windows 11, Python 3.11.7 (Anaconda base), torch 2.3.0 + CUDA 11.8, RTX 3080 Ti 12 GB. bf16 autocast, TF32 on. Deterministic mode **off**: GPU runs aren't bit-reproducible. Seed 0.
- **Data:** the 004 splits and tokenizer (vocab 4096, sha `814f491f9c30a5a7`).

## Hypothesis

A standard small GPT trained for one epoch of the fit split should:
- beat every statistical construction so far by a wide margin (best: 3.242 val nats/token);
- be compared against KN-5 (2.246): it should beat it, since it sees up to 512 tokens of context against KN-5's 4;
- write coherent stories.

The TinyStories paper reports coherent text from models of this size; that's its claim, checked here.

## Setup

**Model** (`gpt.py`): GPT-2 style.
- Pre-LayerNorm without biases, learned positional embeddings, a GELU MLP (4×), tied input/output embeddings, no dropout.
- Init N(0, 0.02), with residual projections scaled by 1/√(2L).

**Sizes:**

| name | d_model | layers | heads | params (incl. embeddings) | non-embedding |
|---|---|---|---|---|---|
| d384_l6 | 384 | 6 | 6 | 12.4M | 10.6M |
| d512_l8 | 512 | 8 | 8 | 27.5M | 25.2M |

**Training** (`train.py`):
- Context 512; batch 64 windows × 512 = 32,768 tokens per step.
- One epoch of fit: 14,678 steps, 481M tokens seen, as random windows that may span story boundaries.
- AdamW (β = 0.9, 0.95), lr 1e-3, 200 warmup steps, cosine to 1e-4, weight decay 0.1 on matrices only, gradient clip 1.0.
- Monitoring: CE on the first 1M tokens of tune every 500 steps.
- Checkpoints every 10 minutes (resumable).

**Evaluation:**
- `gpt.stream_ce` scores every target of a split exactly once, using windows of 512 with stride 256. Every target outside the first window has at least 256 tokens of preceding context.
- Stories average about 230 tokens, so most targets see their whole story.
- Tested in `tests/test_gpt.py`: windows cover each target once, the result matches brute force, and the model is causal.
- val is scored once, at the end.

**Sampling evaluation** (`sample_eval.py`, tested in `tests/test_sample_eval.py` and `tests/test_ngram.py`):
- **Prompts:** 100 val stories chosen with seed 0; the prompt is EOT + the first 12 tokens. The rest of each story is the **real** system and is scored like any sample.
- **Systems:** each GPT at temperatures 0.5–1.3, and KN-5 at 0.7 and 1.0 (sampled from its exact interpolated distribution; `NGram.kn_next_logprob` is tested against the stream scorer). Every system continues every prompt once, until EOT or 512 total tokens. Plain temperature sampling, no top-k/top-p.
- **Unpredictability:**
  - `novelty_n`: fraction of the continuation's token n-grams (n = 4, 8, 16; no EOT) that never occur anywhere in fit. Exact for n = 4, 64-bit hashes for 8 and 16.
  - `distinct_n`: unique / total n-grams over the system's 100 continuations.
  - `rep_4`: within one continuation, fraction of 4-grams repeating an earlier one.
- **Coherence:** judge NLL of the continuation text given the prompt text, in nats per byte (judges use their own tokenizers). Two judges:
  - `ts33m`: TinyStories-33M (Eldan & Li), a GPT-Neo trained on the same corpus. It measures "reads like TinyStories", and rewards low-temperature blandness.
  - `gpt2`: GPT-2 small, general English, not trained on TinyStories.
  
  Neither judge measures coherence directly; the blind reading is the check on them.
- **Blind pairs:** `runs/007/blind/pairs.md` shows 40 pairs of continuations of the same prompt from two of {real, d512_l8@0.8, d512_l8@1, kn5@1}, as A/B in random order. Votes go in `runs/007/blind/votes.txt` (`<pair> A|B|=`), scored with `python sample_eval.py --score-votes runs/007/blind/votes.txt`.
- **Data note:** TinyStories itself contains mojibake (`â€œ` for “), about 4k occurrences per 2M fit tokens against ~55 real curly quotes. The models reproduce it; it isn't a decoding bug.

## Results

**Throughput pilot** (300 steps each, measured; `runs/007/pilot_*.json`):

| model | train tokens/s | ⇒ one epoch | tune-prefix CE at step 300 (9.8M tokens) |
|---|---|---|---|
| d384_l6 | 385k | ≈ 21 min | 2.992 |
| d512_l8 | 210k | ≈ 38 min | 2.834 |

GPU at 67 °C and 262 W at the end of the pilot.

**d512_l8, one full epoch** (`runs/007/d512_l8.json`):

| split | nats/token | nats/byte |
|---|---|---|
| tune (exact, all targets) | 1.217 | |
| **val (official validation)** | **1.257** | **0.320** |
| reference: KN-5, val | 2.246 | 0.571 |
| reference: best statistical construction (004 B3), val | 3.242 | 0.824 |

- Training-loop time 2,268 s (37.8 min) at 212k tokens/s. That's optimizer steps only; the monitoring evals added another 109 s, and checkpointing wasn't timed. Peak GPU memory 6.8 GB, peak RSS 1.8 GB. Final scoring (tune + val) took 35 s.
- Tune-prefix CE every 2,000 steps: 2.325 (step 500), 1.634, 1.503, 1.424, 1.366, 1.319, 1.283, 1.264 (end). It was still falling at the end of the cosine schedule.
- Val is 0.04 nats worse than tune. Tune is held-out train stories; val is the official validation split. A small distribution difference between HF train and validation is suspected but not checked.

**d384_l6, one full epoch** (`runs/007/d384_l6.json`):
- Stopped by request at step ~9,500, resumed from the step-6,750 checkpoint. Batches after the resume repeat the same random draws as the lost steps (the numpy RNG state is checkpointed), so the run is the same schedule; GPU nondeterminism aside, it matches an uninterrupted run.
- Resume first failed: `torch.load(map_location="cuda")` moved the saved CPU RNG state to the GPU. Fixed in `train.py`.
- tune 1.329, **val 1.366 nats/token (0.347 nats/byte)**. Training-loop time 1,260 s at 382k tokens/s (excludes monitoring and checkpointing).

| model | params | val nats/token | val nats/byte | train time |
|---|---|---|---|---|
| d384_l6 | 12.4M | 1.366 | 0.347 | 21 min |
| d512_l8 | 27.5M | 1.257 | 0.320 | 38 min |

**d384_l6 seeds 1 and 2** (added 2026-11-08, for the 3-seed E1 comparison in report 008; `python train.py --name d384_l6_s<k> --seed <k>`, `runs/007/d384_l6_s1.json`, `_s2.json`). Same settings as seed 0; uninterrupted runs.

| seed | tune | val | val_unseen | val nats/byte | train time |
|---|---|---|---|---|---|
| 0 | 1.3287 | 1.3662 | 1.3856 | 0.3472 | 1,260 s |
| 1 | 1.3266 | 1.3641 | 1.3837 | 0.3466 | 1,232 s |
| 2 | 1.3268 | 1.3642 | 1.3840 | 0.3467 | 1,204 s |
| mean ± SD | 1.3274 ± 0.0012 | 1.3648 ± 0.0012 | 1.3845 ± 0.0010 | | |

- **Seed-to-seed spread is about 0.001 nats/token**, well under the E1 criterion's 0.02 allowance on val_unseen.
- Seed 0 is the highest of the three by about 0.002. It was the run that was stopped and resumed, which could account for that, but with three seeds it can't be told apart from noise.

Tune-prefix CE by step (both still falling at the end):

| step | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 14,678 |
|---|---|---|---|---|---|---|---|---|
| d384_l6 | 1.790 | 1.624 | 1.542 | 1.485 | 1.435 | 1.397 | 1.377 | 1.373 |
| d512_l8 | 1.692 | 1.526 | 1.441 | 1.379 | 1.329 | 1.290 | 1.268 | 1.264 |

**Sampling evaluation** (`python sample_eval.py --models d512_l8 d384_l6 --kn`; `runs/007/samples.json`, all samples in `samples.jsonl`; total 21 min, of which KN-5 counts 2.5 min and the novelty pass over fit 5.5 min). 100 prompts per system; judges in nats/byte (lower = more fluent to the judge).

| system | novelty_8 | novelty_16 | distinct_4 | rep_4 | judge ts33m | judge gpt2 | ends with EOT |
|---|---|---|---|---|---|---|---|
| **real** (val continuation) | 0.424 | 0.620 | 0.903 | 0.028 | 0.314 | 0.570 | 1.00 |
| d512_l8 @ 0.5 | 0.404 | 0.897 | 0.775 | 0.060 | 0.206 | 0.504 | 0.99 |
| d512_l8 @ 0.7 | 0.530 | 0.949 | 0.831 | 0.042 | 0.271 | 0.538 | 0.97 |
| d512_l8 @ 0.8 | 0.596 | 0.959 | 0.856 | 0.041 | 0.331 | 0.555 | 0.98 |
| d512_l8 @ 0.9 | 0.652 | 0.965 | 0.880 | 0.028 | 0.391 | 0.594 | 0.92 |
| d512_l8 @ 1.0 | 0.731 | 0.978 | 0.903 | 0.023 | 0.507 | 0.652 | 0.95 |
| d512_l8 @ 1.1 | 0.797 | 0.983 | 0.927 | 0.015 | 0.665 | 0.747 | 0.95 |
| d512_l8 @ 1.3 | 0.926 | 0.994 | 0.971 | 0.005 | 1.344 | 1.151 | 0.98 |
| d384_l6 @ 0.5 | 0.422 | 0.917 | 0.757 | 0.071 | 0.227 | 0.496 | 0.98 |
| d384_l6 @ 0.7 | 0.528 | 0.951 | 0.822 | 0.049 | 0.301 | 0.536 | 0.94 |
| d384_l6 @ 0.8 | 0.590 | 0.963 | 0.846 | 0.042 | 0.361 | 0.555 | 0.98 |
| d384_l6 @ 0.9 | 0.679 | 0.975 | 0.883 | 0.031 | 0.448 | 0.607 | 0.97 |
| d384_l6 @ 1.0 | 0.738 | 0.982 | 0.908 | 0.020 | 0.557 | 0.674 | 0.97 |
| d384_l6 @ 1.1 | 0.841 | 0.991 | 0.931 | 0.016 | 0.794 | 0.812 | 0.94 |
| d384_l6 @ 1.3 | 0.936 | 0.995 | 0.973 | 0.004 | 1.416 | 1.196 | 0.98 |
| kn5 @ 0.7 | 0.411 | 0.979 | 0.768 | 0.010 | 0.831 | 0.804 | 0.94 |
| kn5 @ 1.0 | 0.723 | 0.992 | 0.926 | 0.003 | 1.041 | 0.944 | 0.93 |

Reading samples (two prompts, in `samples.jsonl`):
- **GPT at 0.9:** grammatical, story-shaped (setup, problem, resolution, "The end."), with semantic slips: a "funny style" that is "a funny pants", fetching "coal from the kitchen" to make them; an "ice peach tree" with "chocolate treats".
- **GPT at 1.3:** word salad ("a cozinessy voice", "Wor torn wind blew a few outside over").
- **KN-5 at 1.0:** locally fluent for a few words; names, speakers and threads change every sentence. No story.
- **real:** coherent throughout. Clearly better than any sample read.

> **Correction (2026-11-07, from an external review; checked in report 008): val overlaps fit.**
>
> - 6,601 of 21,990 val stories (30.0%, 33.0% of targets) are exact token-for-token copies of fit stories. Tune has 28%, and fit itself is 15% exact duplicates (2.10M stories, 1.78M unique).
> - 1,061 of the 3,000 probe test stories in 008, and 34 of the 100 sampling prompts above, are such copies.
>
> Scores on the stories with no exact copy in fit (`data.load_unseen`, 15,389 val stories, 3.27M targets; `runs/007/*.json` `val_unseen_*`, KN-5 from a one-off script):
>
> | model | val, as reported | val unseen | val, duplicated stories only |
> |---|---|---|---|
> | d512_l8 | 1.257 | **1.281** (0.324 nats/byte) | 1.210 |
> | d384_l6 | 1.366 | **1.386** (0.351 nats/byte) | 1.327 |
> | KN-5 | 2.246 | **2.465** (0.624 nats/byte) | 1.801 |
>
> - KN-5 gains 0.66 nats on duplicated stories; the GPTs gain only 0.06–0.07. On unseen stories the GPT lead over KN-5 *grows*, from 0.99 to 1.18 nats/token (d512_l8). Point 1 below stands, with these numbers.
> - Point 6 ("the models don't copy") went beyond its evidence. Aggregate n-gram novelty can't exclude occasional long copies, and the "real" reference included duplicated stories, which lowers its novelty. The small duplicate/unseen gap is indirect evidence of little verbatim memorization. No per-sample copy check was run.
> - **Judge scoring (second review):** prompt and continuation were tokenized separately, which changed the judge's tokens in 92 of 1,700 samples. Inputs past the judge's context would also have been divided by the full byte count; none of the saved samples was that long. Rescored with joint tokenization (`runs/007/samples_rejudged.json`), every judge score moves by −0.0005 to −0.0033 nats/byte, the same direction for all systems. No conclusion changes.
> - From now on: unseen val is the headline split, and sampling prompts come from unseen val stories (`sample_eval.py --prompt-split val` reproduces the table above).

## Diagnosis

1. **E0 works.** Both models beat KN-5 by about 0.9–1.0 nats/token, and their samples are stories, which KN-5's aren't. Scaling 12.4M → 27.5M parameters bought 0.11 nats/token.
2. **Neither model is converged.** Tune CE was still falling at the end of the cosine schedule for both; one epoch isn't the limit of this data.
3. **The GPTs dominate KN-5 on the frontier.** At the same 8-gram novelty (~0.72, T = 1.0 for both), the GPT's judge scores are 0.51 / 0.65 nats/byte against KN-5's 1.04 / 0.94. KN-5 is never as fluent as the GPT at any novelty.
4. **d512_l8 vs. d384_l6 on the frontier: a small gap.** At T ≤ 0.8, d512 is 0.02–0.03 nats/byte better (ts33m) and equal on gpt2; at T = 0.9–1.1 it is 0.05–0.13 better (ts33m) at similar novelty. Judge noise across prompts wasn't measured (100 prompts, one sample each), so the small differences are unconfirmed. Bigger model, same frontier shape, somewhat further out.
5. **The real-text statistics are matched at T ≈ 0.8–1.0.** The judges score real text like the GPT at T ≈ 0.75–0.8 (ts33m) or ≈ 0.85 (gpt2); distinct-4 and rep-4 match real at T ≈ 0.9–1.0. Below that the samples are more repetitive and less diverse than real stories; above it the judges degrade quickly.
6. **The models don't copy.** 96–98% of their 16-grams never occur in fit at T ≥ 0.8. Real val continuations are *less* novel: only 62% of their 16-grams are absent from fit. TinyStories (generated text) repeats long formulaic spans, and some val stories likely overlap fit; not investigated.
7. **The judges can't choose a temperature on their own.** Both prefer T = 0.5 to real text (ts33m 0.21 vs 0.31), i.e. they reward blandness. That's why the frontier is read against the real-text point and the blind reading.
8. **Coherence is the limit, not fluency.** From reading: sentence-level grammar and story structure are fine; what's missing is semantic consistency over a few sentences (what objects are and do). This is the axis E1 should be judged on, and the one held-out CE measures least directly.

## Decisions / next

- **E0 reference:** d512_l8, sampled at T = 0.8–0.9. d384_l6 is the cheap model for E1 iterations (21 min/epoch).
- **Blind reading (owner):** 40 pairs in `runs/007/blind/pairs.md` (real, d512_l8 @ 0.8, d512_l8 @ 1.0, KN-5 @ 1.0). It checks the judges and point 8.
- **E1 (report 008):** JEPA auxiliary loss on d384_l6, at the same tokens and wall-clock budget as E0's d384_l6. Compared on val CE and on this sampling evaluation. Before the run, write down what the JEPA target is and what result would count as "JEPA helps".
- **Optional, not blocking:** a second epoch or a longer schedule for d512_l8 (point 2) to know how much of the E0–E1 gap could come from plain extra training.
