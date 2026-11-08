# 010 — LLM-JEPA adapted to summary–story pairs: the data

- **Date:** 2026-11-08
- **Code:** `instruct.py`
- **Reproduce:** download `TinyStories-Instruct-{train,valid}.txt` from `roneneldan/TinyStoriesInstruct` into `data/instruct/`, then `python instruct.py` → `runs/011/coverage.json`
- **Why:** E1's goal is JEPA in LeCun's sense, and LLM-JEPA (Huang, LeCun & Balestriero, arXiv 2509.14252) needs two views of the same content. Plain TinyStories has none; TinyStoriesInstruct pairs stories with summaries. NextLat (report 008) is kept as a comparison.

## Format

- **Records:** 2,476,533 in train and 25,027 in valid, separated by `<|endoftext|>`.
- **Fields:** each record is `Name: value` fields in varying order: Features, Words, Random sentence, Summary, Story.
- **Coverage of fields:**
  - every record has a Summary; all but 199 have a Story (train);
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
  
  So the instruct split can't be used as is. Pairs have to be assigned by *our* split, and records whose story is in our tune or val never go into training.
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
- **E0-paired:** `--data paired`, CE only, one epoch of the paired stream. That's 17,215 steps against E0's 14,678, because the stream is 17% longer.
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

## Pilot (2026-11-08): the published construction collapses here

- **Runs:** 300 steps each of E0-paired (`--data paired`) and LLM-JEPA (`--data paired --aux llmjepa`, λ = 1, k = 2, no stop-gradient), seed 0, in `runs/011/pilot_*`.
- **Diagnostic:** `runs/011/jepa_cos_check.py`, on 256 fit pairs that fit the window.

**Cost:**
- `train_s` is 53.3 s against 26.1 s, i.e. **+104%**, matching the paper's "2-fold". The extra forward passes over the story and summary views roughly double each step.
- GPU peak is 7.8 GB.
- A full one-epoch run would be about 50 min.

**The JEPA loss falls to 0.003 (cosine 0.997) within 300 steps, and the cosines show why:**

| pilot | matched pair | shuffled pair | [PRED] vs another story's [PRED] | summary vs another summary | story's last token vs its summary |
|---|---|---|---|---|---|
| E0-paired (no JEPA term) | 0.05 | −0.04 | 0.46 | 0.82 | 0.67 |
| LLM-JEPA | **0.999** | **0.999** | 0.999 | 0.999 | 0.62 |

- **It is collapse, not alignment.** The `[PRED]` read-out and every summary's final state have converged to one shared vector: matched and shuffled pairs score the same. The term carries no information about which summary belongs to which story.
- **The target makes this easy.** Even without the JEPA term, summary-final states are already similar to each other (0.82). Every summary ends with "." before EOT, and in a next-token model the last-token state mostly encodes "what comes next", which is EOT, not what the summary says. With gradient into both views, the cheapest fix is to make that state constant.
- **CE barely pays for it:** tune CE at step 300 is 3.087 against 3.054. So CE alone doesn't prevent the collapse at this scale.
- In the paper the models were pretrained LLMs with richer final states, and InfoNCE did worse than cosine there. This failure may be specific to from-scratch training with short, uniformly ended targets.

**Any fix departs from the published construction.** The options, with what each changes:
1. **Stop-gradient on the summary embedding** (`--jepa-sg`, already implemented). It stops the target from being pulled, but the target is already near-constant (0.82), so the predictor can still match it trivially.
2. **A different encoder:** mean-pool over the view, or read the state before the final period. That gives a target that actually differs between summaries.
3. **An anti-collapse regularizer:** variance/covariance (VICReg) or SIGReg (LeJEPA, Balestriero & LeCun 2025), which keeps embeddings spread out without negatives.
4. **Track matched − shuffled cosine during training**, whichever is chosen. That's the quantity that shows whether the term means anything.
