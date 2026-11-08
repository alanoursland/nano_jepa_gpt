# 010 — LLM-JEPA adapted to summary–story pairs: the data

- **Date:** 2026-11-08
- **Code:** `instruct.py`
- **Reproduce:** download `TinyStories-Instruct-{train,valid}.txt` from `roneneldan/TinyStoriesInstruct` into `data/instruct/`, then `python instruct.py` → `runs/011/coverage.json`
- **Why:** E1's goal is JEPA in LeCun's sense, and LLM-JEPA (Huang, LeCun & Balestriero, arXiv 2509.14252) needs two views of the same content. Plain TinyStories has none; TinyStoriesInstruct pairs stories with summaries. NextLat (report 008) is kept as a comparison.

## Format

- **Records:** 2,476,533 in train and 25,027 in valid, separated by `<|endoftext|>`.
- **Fields:** each record is `Name: value` fields in varying order: Features, Words, Random sentence, Summary, Story.
- **Coverage of fields:**
  - all but 3 train records have a Summary, and all but 199 have a Story;
  - Words is in 66%, Features in 54%, Random sentence in 30%.
- **Summary position:** the Summary comes after the Story in 30% of records (742,774) and before it in the rest.
- **Duplicates:** one duplicate story in train, none in valid.

## Match to our splits

Exact match on whitespace-normalized story text, against our fit (1,784,894 unique stories), tune (19,982) and val (21,990).

| instruct file | matches our fit | our tune | our val | fit and val (known copies) | fit and tune | no match |
|---|---|---|---|---|---|---|
| train (2,476,334 stories) | 1,648,264 | 13,091 | 14,428 | 6,226 | 5,322 | 789,003 |
| valid (25,026) | 16,944 | 482 | 100 | 0 | 0 | 7,500 |

- **93% of our fit stories have a summary** (1,659,812 of 1,784,894, counting the fit stories that also appear in tune or val). So a paired fit set can be built from the stories E0 already trained on.
- **Instruct's train/valid split doesn't follow ours:**
  - instruct-train contains about 94% of our val stories (20,654 of 21,990);
  - instruct-valid is mostly our fit.
  
  So the instruct split can't be used as is, and pairs are assigned by *our* split.
  - *Corrected:* the first version said stories in our tune or val never enter training. That isn't what the code does. Summaries are attached to every matching **fit** story, and 6,226 fit stories also occur in val and 5,322 in tune. Those are the exact-copy duplicates fit already shares with val and tune (report 008), so the overlap is inherited, not new.
  - Held-out evaluation of the alignment must therefore exclude them, just as the `_unseen` CE evaluation does.
- **Records that match none of our splits (789k in train)** are left out, so every arm trains on the same stories as E0.
- **Summaries for tune and val stories are available.** They can be used to *evaluate* the JEPA alignment on held-out stories without training on them.

## Comparison (planned)

| arm | trains on | tells us |
|---|---|---|
| E0 (existing) | fit stories, CE | reference point |
| E0-paired | the same fit stories, each with its summary in the text, CE | what the extra summary text gives |
| LLM-JEPA | the E0-paired text, CE, plus the JEPA term between the summary and story views | what embedding prediction adds |

- All three keep one epoch and the same seeds, and are scored on story-only val.
- **Direction is a choice.** Summary → story (predict the story's embedding from the summary, like the paper's Text → Code) and story → summary are different prediction problems.
- **The name for this:** "LLM-JEPA adapted to summary–story pairs", not a reproduction of the paper's experiments.

## Implementation (2026-11-08)

**Direction: story → summary** (chosen by the user). From the story view, the model predicts the embedding of the summary view.

**The paired fit stream** (`python instruct.py --prepare` → `data/tok4096/fit_paired.npy`, `fit_pairs.npz`, `fit_paired_meta.json`; 142 s):
- **Contents:** E0's fit stream with `\nSummary: <summary>` after each story that has one.
  - 1,970,476 of 2,099,719 fit stories get a summary: 94%, counting duplicate stories each time.
  - The stream is 564.2M tokens against E0's 481.0M (+17%); 83.2M of them are summary tokens.
- **Story tokens are E0's exactly:** they're copied from `fit.npy`, and only the summary part is tokenized, on its own so the boundary can't merge into story tokens.
- **Length check:**
  - stories have median length 195 tokens (95th percentile 475, max 1,870);
  - summaries have median 40 (max 160);
  - decoded samples read correctly.

**Training** (`--data paired`, `--aux llmjepa` in `train.py`; `llmjepa.py`; tests in `tests/test_llmjepa.py`):
- **E0-paired:** `--data paired`, CE only, one epoch of the paired stream. That's 17,217 steps against E0's 14,678, because the stream is 17% longer.
- **LLM-JEPA:** the same, plus λ · (1 − cos(Pred(Enc(story)), Enc(summary))).
  - Enc is the final hidden state (after `ln_f`) at a view's last token.
  - Pred is the model itself, run over EOT + story + k learned `[PRED]` embeddings and read at the last one. The default is k = 2, the paper's paraphrase-pretraining setting.
  - The views are encoded as separate sequences, which is the same computation as the paper's block-masked single sequence.
  - By default both views get gradient, as in the paper's equation; `--jepa-sg` detaches the target.
- **What the term sees:** each step, 64 pairs (`--jepa-batch`) are drawn by their own RNG. So the CE batches are identical to the E0-paired run with the same seed, and the two arms differ only in the JEPA term.
- **Long stories:** stories longer than the 512-token window, minus the k `[PRED]` slots, are left out of the JEPA term (about 4%) but stay in the CE stream.
- **Shape:** `[PRED]` embeddings are input-only and saved under `"aux"`, so the model is E0's shape and loads in `probes.py` unchanged.
- **Tests:**
  - the views are exactly EOT + story and EOT + `\nSummary: ...`;
  - the prediction is read at the last `[PRED]` token, and padding doesn't change it (a padded batch equals its rows scored alone);
  - k = 0 gives the identity predictor;
  - the stop-gradient option removes gradient through the target only.

**One evaluation wrinkle:** both paired arms learn that a story is followed by `\nSummary:`, not EOT. On story-only val they pay for that at each story's EOT target. The fair CE comparison for LLM-JEPA is therefore against E0-paired, which shares the handicap, and not against E0.

## Pilot (2026-11-08): severe concentration, but pairs stay distinguishable

*Corrected after review. The first version called this "collapse" and said the term carried no pair information; the diagnostics below show that was wrong. The pilots were also rerun once, to keep their checkpoints, so the numbers here are from the saved runs.*

- **Runs:** 300 steps each of E0-paired (`--data paired`) and LLM-JEPA (`--data paired --aux llmjepa`, λ = 1, k = 2, no stop-gradient), seed 0, in `runs/011/pilot_*`.
- **Diagnostics** (no training): `runs/011/jepa_cos_check.py`, then `python runs/011/jepa_diag.py pilot_pairedauxnone pilot_pairedauxllmjepa` → `runs/011/jepa_diag.json`, on 1,024 fit pairs that fit the window.

**Cost:**
- `train_s` is 52.9 s against 25.5 s, i.e. **+107%**, in line with the paper's "2-fold".
- GPU peak is 7.8 GB.
- A full one-epoch run would be about 50 min.
- Tune CE at step 300 is 3.083 against 3.048.

**What the JEPA term does after 300 steps:**

| | E0-paired | LLM-JEPA |
|---|---|---|
| JEPA loss (1 − cos), training EMA | — | 0.0026 |
| raw cosine: matched / shuffled pairs | 0.09 / −0.01 | 0.999 / 0.999 |
| **batch-centered cosine: matched / shuffled** | 0.35 / −0.00 | **0.40 / −0.00** |
| share of squared norm off the batch mean (story prediction / summary) | 0.54 / 0.18 | **0.0009 / 0.0010** |
| effective rank of the centered embeddings (story / summary) | 35 / 23 | 33 / 38 |
| retrieval, raw cosine: top-1 / top-10 of 1,024 (chance 0.001 / 0.01) | 0.03 / 0.14 | 0.10 / 0.32 |
| **retrieval, centered: top-1 / top-10** | 0.13 / 0.46 | **0.17 / 0.47** |
| retrieval, centered, using the story's last token instead of `[PRED]` | 0.14 / 0.43 | 0.07 / 0.27 |

- **Severe directional concentration.** In LLM-JEPA, 99.9% of each embedding's squared norm is one shared mean direction. So raw cosine is about 0.999 for every pair, matched or not, and the raw loss value says almost nothing.
- **The rest still discriminates pairs.**
  - After removing the batch mean, matched pairs score cosine 0.40 against 0.00 for shuffled.
  - The story's prediction retrieves its own summary out of 1,024 at 17% top-1, against 13% for E0-paired at the same read-out.
  - So the term has learned some alignment. It lives in a tiny residual, but the residual's effective rank (33–38) is no lower than the baseline's.
- **The alignment is carried by the `[PRED]` read-out.** In LLM-JEPA, the story's own last token retrieves worse than in E0-paired (0.07 against 0.14 top-1).
- **Why the shared direction dominates is a hypothesis, not established.** Nearly every summary ends with "." (99.91%), so the summary read-out position always predicts EOT next; that may favor a shared component, and gradient into both views makes it cheap to grow. But predicting the same next token doesn't require identical states, and that isn't tested here.
- **What follows for the raw cosine loss:** it is at about 0.003 with almost all of it in the shared direction. If anything, the gradient left for improving pair alignment is small. That's a reason to watch centered retrieval, not the loss, during training.

**Fidelity to the authors' implementation** (`rbalestr-lab/llm-jepa`, `finetune.py`, read 2026-11-08):
- **Matches:**
  - cosine loss, `1 − mean(cos)`;
  - no stop-gradient on either view;
  - each view encoded as its own sequence starting at position 0 (no position IDs are passed);
  - predictor tokens are new, separately learned embeddings appended to the source view;
  - CE on the paired text.
- **Differs:**
  - **The read-out position.** They take the hidden state at each view's last non-pad token, which is the chat template's end-of-turn token. For the source view that comes after the predictor tokens. Here the read-out is the last `[PRED]` itself, and the summary's final ".".
  - **The views are wrapped in a chat template.** Here a view is EOT + text.
  - **λ:** their command-line default is 0.1, while the paper's tuned values are 0.5–4 (pretraining: 0.5 and 2). The pilot used 1.
- **The paper also trained from scratch,** on NL-RX and paraphrases, so "pretrained vs from scratch" can't explain the difference by itself. The dataset, model size, view format and read-out all differ here.

**Next, before changing the objective:**
1. **Match the read-out to the authors' code:** append an end token after the `[PRED]` tokens and after the summary, and read there.
2. **Repeat the pilot and these diagnostics,** adding a run at λ = 0.1 (their default).
3. **Only if pair discrimination still doesn't improve over E0-paired** is an anti-collapse variant (VICReg / SIGReg) a justified next experiment, and it would be reported as a departure from the published construction.
