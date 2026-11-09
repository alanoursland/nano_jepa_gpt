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

## Pilots (2026-11-08): severe concentration, surviving pair information

*Corrected after two reviews.*
- *The first version called this "collapse" and said the term carried no pair information. The diagnostics show that was wrong.*
- *The pilots were rerun once, to keep their checkpoints, so all numbers are from the saved runs.*
- *The first diagnostics also gave the E0-paired baseline unseeded random `[PRED]` embeddings and lived in an untracked script. They are replaced by `llmjepa_diag.py` (tracked), with a fixed seed for the baseline's `[PRED]` and a read-out that uses no `[PRED]` at all.*

**Runs** (300 steps each, seed 0, k = 2, no stop-gradient; `runs/011/pilot_*`):
- **E0-paired:** `--data paired`.
- **LLM-JEPA, first read-out:** `--data paired --aux llmjepa --lam 1 --jepa-read last`. The prediction is read at the last `[PRED]`, and the summary at its last token.
- **LLM-JEPA, authors' read-out:** `--jepa-read end`, now the default. Each view is closed with an EOT and read there, as in the authors' `finetune.py`, where a view's last token is the end-of-turn token. Run at λ = 1 and λ = 0.1 (their command-line default).
  - Tests check the closing EOT positions, compare the read-out with a hand-built sequence, and check that padding doesn't change it.

**Diagnostics** (no training): `python llmjepa_diag.py --out diag_v3 pilot_pairedauxnone:last pilot_pairedauxnone:end pilot_pairedauxllmjepa pilot_llmjepa_end_l1 pilot_llmjepa_end_l0.1` → `runs/011/diag_v3.json`, kept in `reports/010-data/diag_v3.json`.
- **Data:** the same 1,024 fit pairs for every checkpoint. These are *training* pairs, from one pilot seed, so this is not held-out evidence.
- **Retrieval** asks whether each story embedding ranks its own summary first among the 1,024 (chance 0.001 top-1, 0.01 top-10), after subtracting the batch mean ("centered").
- **Three story read-outs:**
  - *pred:* as in training. The E0-paired baseline has no trained `[PRED]`, so it gets freshly initialized ones with a fixed seed: a random read-out, not a trained one.
  - *eot:* EOT + story + EOT, with no `[PRED]`, read at the closing EOT. It's identical for every checkpoint, so it's the controlled comparison.
  - *last:* the story's own last token.

**Cost and CE at step 300:**
- `train_s` per 300 steps is 52.9 s (λ = 1, first read-out), 51.1 s (λ = 1) and 51.9 s (λ = 0.1), against 25.5 s for E0-paired: about 2×, in line with the paper.
- GPU peak is 7.8 GB.
- Tune CE is 3.083, 3.072 and 3.052 respectively, against 3.048.

| checkpoint | raw cos, matched / shuffled (pred) | off-mean share of the avg squared norm, story pred / summary | centered eff. rank, story pred / summary | retrieval top-1, raw (pred) | **centered top-1 / top-10: pred** | **centered top-1 / top-10: eot (no [PRED])** | centered top-1: last |
|---|---|---|---|---|---|---|---|
| E0-paired, read as "last" | 0.07 / −0.02 | 0.51 / 0.18 | 31 / 24 | 0.03 | 0.13 / 0.43 (random [PRED]) | 0.15 / 0.44 | 0.14 |
| E0-paired, read as "end" | 0.87 / 0.80 | 0.16 / 0.09 | 13 / 23 | 0.04 | 0.16 / 0.43 (random [PRED]) | 0.15 / 0.44 | 0.11 |
| LLM-JEPA λ = 1, first read-out | 0.999 / 0.999 | 0.0009 / 0.0011 | 32 / 37 | 0.09 | 0.17 / 0.47 | 0.10 / 0.34 | 0.08 |
| **LLM-JEPA λ = 1, authors' read-out** | 0.999 / 0.999 | 0.0012 / 0.0007 | 23 / 30 | 0.22 | **0.30 / 0.63** | **0.30 / 0.64** | 0.08 |
| **LLM-JEPA λ = 0.1, authors' read-out** | 0.996 / 0.993 | 0.0066 / 0.0053 | 20 / 25 | 0.16 | **0.23 / 0.58** | **0.19 / 0.51** | 0.12 |

**Reading.**
- **No complete collapse, but severe concentration.**
  - With the JEPA term, 99.9% (λ = 1) or 99.3% (λ = 0.1) of the *average* squared norm of the embeddings is the shared batch mean. So raw cosine is about 0.99+ for matched and shuffled pairs alike.
  - The low raw loss largely reflects this shared-direction alignment; it does not establish strong pair discrimination.
  - What remains after centering does discriminate pairs: centered cosine is 0.39–0.55 matched against 0.00 shuffled.
- **With the authors' read-out, the term improves retrieval on these sampled fit pairs over E0-paired.** That's 300 steps of one seed. It says nothing yet about held-out pairs, generalization, or language modeling.
  - On the controlled no-`[PRED]` read-out, centered top-1 is 0.30 (λ = 1) and 0.19 (λ = 0.1), against 0.15.
  - The gain doesn't depend on the trained-vs-random `[PRED]` asymmetry: at λ = 1 the no-`[PRED]` read-out does as well as the trained `[PRED]` one.
- **With the first read-out the term didn't help on the controlled read-out:** 0.10 against 0.15. Only its own trained `[PRED]` reached 0.17.
- **The story's own last token gets worse with the term** (0.08–0.12 against 0.11–0.14). Retrieval favors the read-out position over the story's last state; that doesn't establish that useful information is absent there.
- **Residual effective rank changes in both directions.** For the first read-out, the story prediction's barely changes (31 → 32), while the summary's rises (24 → 37). With the authors' read-out, the prediction's is 20–23 against 13 for the baseline read the same way, and the summary's 25–30 against 23. It isn't uniformly lower or higher.
- **Why the shared direction dominates is a hypothesis, not established.** 99.91% of summaries end with "." before the closing EOT, so their read-out states may share a component, and gradient into both views makes that cheap. Predicting the same next token doesn't require identical states, and this isn't tested.

**Fidelity to the authors' implementation** (`rbalestr-lab/llm-jepa`, `finetune.py`, read through a fetch on 2026-11-08; a reviewer could not retrieve it independently):
- **Matches:**
  - cosine loss, `1 − mean(cos)`;
  - no stop-gradient on either view;
  - each view encoded as its own sequence starting at position 0;
  - predictor tokens are new, separately learned embeddings appended to the source view;
  - CE on the paired text;
  - and now the read-out at each view's closing end token.
- **Differs:**
  - the views are not wrapped in a chat template (here a view is EOT + text + EOT);
  - λ = 1 is the paper's typical value, while their command-line default is 0.1. Both were piloted.
- **The paper also trained from scratch,** on NL-RX and paraphrases, so "pretrained vs from scratch" can't explain differences by itself. The dataset, model size and view format all differ here.

**Next (options, chosen by the evidence):**
1. **A held-out alignment set:** val stories that have a summary in TinyStoriesInstruct, excluding the ones val shares with fit. The same diagnostics on those pairs.
2. **Full one-epoch runs** of E0-paired and LLM-JEPA with the authors' read-out (about 25 and 50 min), then probes, CE, and held-out retrieval.
3. **An anti-collapse variant** (VICReg / SIGReg), as a labeled departure from the published construction, if the concentration turns out to limit discrimination.

## Held-out alignment set (2026-11-08)

*Revised after review:*
- *retrieval ranks now count ties against the right answer;*
- *held-out pairs now also exclude summaries that occur in fit;*
- *the conclusions are narrowed.*

- **Build:** `python instruct.py --prepare tune val` → `data/tok4096/{tune,val}_paired.npy`, `{tune,val}_pairs.npz`, `*_paired_meta.json`, about 1 min each.
  - Same construction as fit: the split's own story tokens, followed by the summary of a matching instruct record.
  - Each pair carries two flags:
    - `unseen`: its story has no exact copy in fit (`data.unseen_mask`);
    - `summary_unseen`: its summary's token sequence is no fit pair's summary.
- **Held-out pairs have both flags.** The prep code enforces this, rather than relying on the sample.
  - val: 20,754 of 21,990 stories have a summary, and 14,528 of those stories are unseen. Six of those share a summary with a fit pair, leaving **14,522 held-out pairs** (14,207 fit the window with the closing-EOT read-out).
  - tune: 13,573 unseen and 13,566 held out.
- **Diagnostics:**
  - `python llmjepa_diag.py --split val --out diag_val_v2 pilot_pairedauxnone:last pilot_pairedauxnone:end pilot_pairedauxllmjepa pilot_llmjepa_end_l1 pilot_llmjepa_end_l0.1` → `reports/010-data/diag_val_v2.json`;
  - the fit-pair rerun with the same fix → `diag_v4.json`.
  - Both use 1,024 sampled pairs.
- **Tie fix:** retrieval rank now counts a wrong candidate that scores *equal* to the right one as ranking ahead (`retrieval` in `llmjepa_diag.py`; tests in `tests/test_llmjepa_diag.py`). Before, ties counted in favour, so identical embeddings would have scored top-1 = 1. The fix changes two scores, both raw `[PRED]` top-10 values, each by one pair of 1,024: the first-read-out JEPA goes 0.3203 → 0.3193, and λ = 1 with the authors' read-out 0.5498 → 0.5488. So there were ties in raw similarity. All centered scores, and every top-1 score, are unchanged. Unchanged aggregates don't show that no ties occurred elsewhere in the rankings.
- **Sampling noise:** excluding the six duplicate-summary pairs (a data exclusion, unrelated to the tie fix) changed which 1,024 val pairs are drawn. The earlier sample (`runs/011/diag_val_v1.json`, superseded) differs from this one by 0.01–0.02 top-1. That's in line with the binomial SE of about 0.013–0.014 at these rates. Seed-to-seed training variation isn't measured.

Centered retrieval, top-1 / top-10 among 1,024:

| checkpoint (300-step pilots, seed 0) | fit pairs: eot (no [PRED]) | **val held out: eot (no [PRED])** | val held out: pred | val held out: last |
|---|---|---|---|---|
| E0-paired | 0.149 / 0.44 | **0.165 / 0.48** | 0.15–0.17 (random [PRED]) | 0.11–0.14 |
| LLM-JEPA λ = 1, first read-out | 0.104 / 0.34 | 0.120 / 0.38 | 0.194 / 0.50 | 0.07 |
| **LLM-JEPA λ = 1, authors' read-out** | 0.296 / 0.64 | **0.309 / 0.65** | 0.300 / 0.67 | 0.07 |
| **LLM-JEPA λ = 0.1, authors' read-out** | 0.186 / 0.51 | **0.235 / 0.59** | 0.272 / 0.65 | 0.13 |

- **The retrieval gain is not confined to exact training stories.** On held-out val pairs, whose story and summary occur nowhere in fit, the controlled no-`[PRED]` read-out gives 0.31 (λ = 1) and 0.24 (λ = 0.1), against 0.17 for E0-paired.
  - For λ = 1 and E0-paired, the fit-pair and held-out numbers are close: 0.296 against 0.309, and 0.149 against 0.165.
  - For λ = 0.1, held out is *higher* than fit: 0.235 against 0.186. That's about 2.8 combined binomial SEs, so it's more than sampling noise from the pair draw and isn't explained here. It may reflect differences between the val and fit pair distributions.
  - None of this rules out some memorization alongside generalization; it shows the gain isn't only that.
- **The first read-out's pattern also holds out:** it's below baseline on the controlled read-out (0.12) and above it only through its own trained `[PRED]` (0.19).
- **What this establishes:** at 300 steps and one seed, the LLM-JEPA term with the authors' read-out makes a story's closing-EOT state more predictive of its own summary's closing-EOT state, also for stories and summaries not in fit. **What it doesn't:** better language modeling, better probes, or anything about full training.
- **Tests:** the new split preparation and held-out filter have no unit test. A reviewer independently checked that every tune and val pair's story matches its original token sequence and that its `unseen` flag matches the story's.

## Full one-epoch runs, seed 0 (2026-11-08): near-total concentration at the JEPA read-outs, and held-out alignment falls below baseline

*Corrected after review:*
- *the concentration is now limited to the positions measured;*
- *the probe wording is weakened, and the units are fixed;*
- *the bf16 hypothesis is withdrawn;*
- *the CE and probe JSONs are kept in `reports/010-data/`.*

**Runs** (`runs/011/run_full_s0.sh`; one epoch of the paired stream, 17,217 steps, seed 0):
- **E0-paired:** `python train.py --name e0paired_s0 --data paired --seed 0 --run-dir 011`.
- **LLM-JEPA λ = 1, authors' read-out:** `--aux llmjepa --lam 1`, otherwise the same. The CE batches are the same as E0-paired's.
- Then the report 008 probes (`runs/008/probes_v2_paired_s0.json`), and `llmjepa_diag.py` on fit pairs (`diag_full_fit_s0`) and held-out val pairs (`diag_full_val_s0`).
- **Kept in `reports/010-data/`:** the run summaries with CE (`e0paired_s0.json`, `llmjepa_l1_s0.json`), the probe results (`probes_v2_paired_s0.json`) and both diagnostic files.

**Cost:** `train_s` is 2,890 s against 1,421 s, so 2.03×. The `[PRED]` embeddings add 768 parameters.

**The JEPA term goes to zero early.** The logged term is 0.16 at step 50, 0.0002 by step 800 and below 0.00005 from step 5,300 on; its final EMA is 1.7 × 10⁻⁵.

**CE** (nats/token, story-only eval; both arms carry the val EOT handicap described under Implementation):

| | tune | tune unseen | val | val unseen |
|---|---|---|---|---|
| E0-paired | 1.3618 | 1.3755 | 1.4008 | 1.4209 |
| LLM-JEPA λ = 1 | 1.3530 | 1.3667 | 1.3917 | 1.4120 |
| difference | −0.009 | −0.009 | −0.009 | −0.009 |

- LLM-JEPA is 0.009 *lower* on every split. That's one seed per arm. E0's three seeds spread by 0.002 on val unseen, so this is larger than that spread, but the paired arms' own seed variation isn't measured.
- How the term helps CE while being near zero isn't known. It isn't tested whether the effect comes from the early steps, where the term is large.

**Probes** (layer 4 primary):
- `fut_8` is the held-out gain in nats over the label prior.
- `to_end` is R² minus the position-only R² of 0.4227.

| | L4 fut_8 | L4 to_end − position | L6 fut_8 | L6 to_end − position |
|---|---|---|---|---|
| E0, 3 seeds (stories data) | 0.250 ± 0.007 | 0.266 ± 0.008 | | |
| E0-paired, seed 0 | 0.244 | 0.270 | 0.285 | 0.202 |
| LLM-JEPA λ = 1, seed 0 | 0.250 | 0.275 | 0.284 | 0.195 |

- **The observed differences are small:** +0.006 and +0.005 at layer 4, smaller than E0's seed-to-seed SD (about 0.012 and 0.014).
- **Their reliability is unresolved with one seed per arm.** This doesn't show that there is no effect, and the report 008 criterion can't be applied.
- For scale: NextLat λ = 0.1 was +0.026 and +0.021 over E0 at layer 4 (3 seeds).

**Alignment diagnostics** (1,024 pairs; centered retrieval top-1 / top-10; chance top-1 0.001):

| checkpoint (full, seed 0) | off-mean share, story pred / summary (end) | raw cos matched / shuffled (pred) | fit: pred | fit: eot (no [PRED]) | **val held out: eot (no [PRED])** | val held out: pred | val held out: last |
|---|---|---|---|---|---|---|---|
| E0-paired, read as "end" | 0.053 / 0.031 | 0.967 / 0.943 | 0.060 / 0.20 (random [PRED]) | 0.055 / 0.21 | **0.097 / 0.22** | 0.094 / 0.22 (random [PRED]) | 0.190 / 0.49 |
| LLM-JEPA λ = 1 | 0.000014 / 0.000016 | 0.99999 / 0.99998 | 0.070 / 0.24 | 0.006 / 0.05 | **0.003 / 0.04** | 0.072 / 0.24 | 0.005 / 0.05 |

- Off-mean share and raw cosine are from the val pairs; the fit pairs give the same picture.
- **The story's other read-outs keep their spread.** Off-mean share for no-`[PRED]` EOT and last token, val:
  - LLM-JEPA: 0.039 and 0.40;
  - E0-paired: 0.056 and 0.39.

**Reading.**
- **At the two positions the term trains, the concentration seen in the pilots is near-total after a full epoch.** These are the story's `[PRED]` read-out and the summary's closing EOT.
  - There, the batch mean holds all but 0.0014% of the average squared norm.
  - Raw cosine is 0.99999 for matched and shuffled pairs alike. That's what drives the term to near zero.
- **It doesn't extend to the story's other states.** The no-`[PRED]` closing EOT keeps 3.9% off-mean, against 5.6% for E0-paired, and the last token 40%, against 39%. Those states align poorly with the summary (below), but they haven't collapsed.
- **Most of the remaining pair information is at the trained read-out.**
  - Centered, the `[PRED]` read-out ranks its own summary first for 0.072 of held-out pairs (70× chance), with a centered effective rank of 42. That's below E0-paired's 0.094 with random `[PRED]`.
  - The other read-outs keep much less, but not none: top-10 of 0.040–0.045 against 0.01 chance.
- **The pilot's gain on the controlled read-out did not survive training.** On held-out val with no `[PRED]`, LLM-JEPA scores 0.003 against 0.097 for E0-paired, and 0.005 against 0.19 at the story's last token. At 300 steps it was 0.31 against 0.17. So the closing-EOT state without `[PRED]`, and the story's own last state, are now *less* predictive of the summary than in the baseline.
- **The baseline's alignment also dropped with training,** from 0.17 (pilot) to 0.10 at the closing EOT, while its last-token read-out rose from 0.11–0.14 to 0.19. So E0-paired's closing-EOT state becomes less summary-specific with more training, without any JEPA term.
- **Why the concentration sets in isn't established.** An earlier version suggested bf16 rounding. A reviewer checked the training autocast and found the final hidden states and the cosine are float32, with only attention and MLP outputs in bf16. Comparing a whole-vector residual with bf16's per-component precision doesn't support that hypothesis. Whether mixed precision matters would need a direct comparison.
- **What this establishes,** for one seed and one epoch:
  - The published construction, with both views getting gradient and no anti-collapse term, reaches near-total concentration at its trained read-outs here.
  - Direct retrieval against the summary is substantially worse than E0-paired's after full training.
  - Probe differences are small, and their reliability is unresolved.
  - CE is 0.009 lower, which needs more seeds before it's read as an effect.
- **What it doesn't:** why the concentration happens, or that useful information has disappeared throughout the model.

**Options** (to choose among; none started):
1. **More seeds** (1 and 2) of both paired arms, about 75 min per seed pair, to see whether the CE difference holds.
2. **An anti-collapse variant** (VICReg / SIGReg variance terms), labeled as a departure from the published construction. The diagnostics are consistent with concentration as the limiting factor, though that isn't shown.
3. **A stop-gradient on the target** (`--jepa-sg`), which already exists, as a cheaper check on whether gradient into the summary view drives the concentration.
4. **λ = 0.1**, which was less concentrated in the pilot (off-mean share 0.007 against 0.001).

## Plan (2026-11-08): alignment trajectory, stop-gradient first

From a review: run a small, monitored comparison rather than another full epoch without checkpoints. Find out *when* the alignment disappears, not just when the loss gets small. Make decisions on tune pairs and leave val for reporting.

**Context from the literature** (from the reviewer; I haven't checked it independently):
- The LLM-JEPA paper reports downstream gains, including when training from scratch. But its models, data and evaluation differ from ours (for example, a roughly 1B model on NL-to-regex, and paraphrase pretraining followed by classification). Its downstream gains aren't the same measure as our direct cosine retrieval, so this result neither reproduces nor contradicts them.
- LeJEPA (Balestriero and LeCun) adds SIGReg to constrain the embedding distribution, rather than relying on alignment alone. So concentration under alignment alone isn't surprising in principle. That doesn't show SIGReg would fix it here.
- This doesn't test the idea that transformer blocks accumulate labels. It shows that this objective can make the chosen read-outs agree without keeping their distinctions.

**Runs** (`runs/011/run_traj_s0.sh`; seed 0; snapshots `<name>@<step>.pt` at steps 300, 800, 2,000 and 5,000, through `--save-at` in `train.py`, each with a tune-prefix CE):
1. **LLM-JEPA λ = 1 with stop-gradient on the summary view** (`--jepa-sg`), over a full epoch. Then probes.
   - This isn't a full anti-collapse mechanism: the encoder is shared, so the target still moves through CE and the story branch.
2. **λ = 1 and E0-paired, rerun to step 5,000** for their early snapshots. They use `--max-steps`, which keeps the full-run LR schedule, so the snapshots are comparable.
   - The end points are the existing full runs. Training isn't run deterministically, so the reruns won't be bit-identical to them.
3. **`llmjepa_diag.py --split tune`** on all snapshots and the three final checkpoints. It reports centered retrieval, concentration, and the `[PRED]` and no-`[PRED]` read-outs, on held-out tune pairs.

About 50 + 14 + 7 min of training, plus diagnostics and probes.

**After that, chosen by the results:**
- λ = 0.1 the same way.
- If both simple variants lose alignment, an explicit anti-collapse term (a labeled new variant). Success there means better held-out discrimination or useful behavior, not just healthier variance statistics.
- Seeds 1 and 2 for E0-paired and whichever JEPA conditions we draw conclusions from. If stop-gradient looks promising, both JEPA conditions should get them, to tell a reproducible gain from seed luck. If the −0.009 CE difference becomes the question, more seeds of the existing arms come first.
- The bf16 question waits until a direct precision comparison supports it.

## Trajectory results, seed 0 (2026-11-08): stop-gradient keeps much of the alignment through a full epoch

*Corrected after review:*
- *the comparisons between checkpoints and the JEPA-term range are fixed;*
- *claims about unsampled intervals are removed;*
- *concentration and retrieval are now treated as separate measures.*

**Ran:** `runs/011/run_traj_s0.sh` as planned.
- Tune diagnostics: `reports/010-data/diag_traj_tune_s0.json`, on 1,024 held-out tune pairs, from 12,988 eligible.
- Stop-gradient run: `llmjepa_sg_l1_s0.json`. Its probes: `probes_v2_sg_s0.json`. Both are kept in `reports/010-data/`.

Centered retrieval top-1 / top-10 on held-out tune pairs (chance top-1 0.001). "Off-mean" is the share of the average squared norm off the batch mean, at the story's `[PRED]` read-out:

| step | E0-paired: eot (no [PRED]) / last | λ = 1: pred / eot / last | λ = 1 off-mean | **λ = 1 + stop-grad: pred / eot** / last | stop-grad off-mean |
|---|---|---|---|---|---|
| 300 | 0.167 / 0.117 | 0.272 / 0.268 / 0.085 | 0.0012 | 0.179 / 0.173 / 0.032 | 0.0008 |
| 800 | 0.146 / 0.146 | **0.349** / 0.317 / 0.104 | 0.0003 | 0.188 / 0.191 / 0.020 | 0.0007 |
| 2,000 | 0.140 / 0.180 | 0.288 / 0.014 / 0.071 | 0.0001 | **0.509 / 0.510** / 0.060 | 0.0004 |
| 5,000 | 0.126 / 0.224 | 0.071 / 0.005 / 0.020 | 0.00005 | 0.041 / 0.050 / 0.003 | 0.0001 |
| 17,217 (end) | 0.076 / 0.182 | 0.068 / 0.003 / 0.009 | 0.00002 | **0.452 / 0.341** / 0.025 | 0.014 |

- Steps 300–5,000 for λ = 1 and E0-paired are from the reruns. Their end points are the original full runs, which aren't bit-identical to the reruns.
- E0-paired's random-`[PRED]` read-out tracks its eot one, within 0.01 at the end.

**Reading** (one seed; four snapshots plus the end):
- **λ = 1 without stop-gradient:**
  - Its best sampled alignment is at step 800 (0.35 pred, 0.32 eot). With four snapshots, that isn't an established peak.
  - The no-`[PRED]` read-out goes first: 0.014 by step 2,000, while the trained `[PRED]` read-out still holds 0.29.
  - The `[PRED]` read-out is 0.07 at step 5,000 and at the end. The interval in between wasn't sampled.
  - Concentration deepens throughout, from an off-mean share of 0.0012 to 0.00002.
- **With stop-gradient, the final model aligns best of the three final models:** 0.45 with `[PRED]` and 0.34 without, against 0.08 for E0-paired and 0.07 / 0.003 for λ = 1.
  - It isn't the best checkpoint: its own step-2,000 snapshot reached 0.51 / 0.51.
  - Its final concentration is much less: an off-mean share of 0.014 against 0.00002.
  - Its logged JEPA term doesn't go to zero. The EMAs at evaluation points range from about 0.0002 to 0.003 (0.0008 at the end), against 0.00002 for λ = 1.
- **But the stop-gradient trajectory isn't monotone.** It reached 0.51 at step 2,000, fell to 0.04–0.05 at step 5,000, and recovered by the end. What happened between 5,000 and 17,217 wasn't sampled. So the end-point value may depend on when training stops, and a single seed can't say whether this is reproducible.
- **E0-paired's closing-EOT alignment falls steadily** (0.17 → 0.08), while its last-token read-out rises (0.12 → 0.18–0.22). That's without any JEPA term.
- **The story's last token aligns poorly in both JEPA arms.** Under stop-gradient it's 0.003–0.06 across snapshots; at the end that's 0.025, against 0.009 for λ = 1 and 0.18 for E0-paired. Retrieval favors the read-out position; that doesn't establish that useful information is absent at the last token.
- **Concentration alone doesn't explain retrieval quality.** Stop-gradient's best sampled retrieval (step 2,000) came with an off-mean share of only 0.0004. Its final model has 0.014, 35× more, yet retrieves less well. A tiny residual can carry strong alignment, so the size of the off-mean part and its usefulness need to be tracked separately.

**CE and probes:**

| | tune | val | val unseen | L4 fut_8 (nats) | L4 to_end − position (R²) | L6 fut_8 | train_s |
|---|---|---|---|---|---|---|---|
| E0-paired | 1.3618 | 1.4008 | 1.4209 | 0.244 | 0.270 | 0.285 | 1,421 |
| λ = 1 | 1.3530 | 1.3917 | 1.4120 | 0.250 | 0.275 | 0.284 | 2,890 |
| λ = 1 + stop-grad | 1.3605 | 1.3998 | 1.4201 | 0.255 | 0.267 | 0.288 | 2,749 |

- **Stop-gradient's CE is nearly unchanged from E0-paired's,** slightly lower on all four splits (by 0.0009–0.0013). The −0.009 that λ = 1 showed doesn't appear with stop-gradient.
- **Probe differences are small** (+0.011 fut_8 and −0.003 to_end at L4 against E0-paired). Their reliability is unresolved with one seed.
- **Tune-prefix CE during training is close for all three** (for example, 1.6365 E0-paired, 1.6352 λ = 1 and 1.6422 stop-grad at step 5,000).

**What this establishes:** for seed 0, the λ = 1 term without stop-gradient has its best sampled held-out alignment early (step 800) and loses it, the no-`[PRED]` read-out first. With stop-gradient, the final model has much better tune-set alignment than E0-paired or λ = 1, at essentially unchanged CE, but its intermediate alignment was unstable. **What it doesn't:** whether that holds across seeds, why the stop-gradient run dipped at step 5,000, better downstream representations, or a reliable cure for concentration.

**Next (options):**
1. **Seeds 1 and 2 of the stop-gradient run, with denser snapshots** (every 1,000 steps, plus 300 and 800; the final step is always kept), with the same schedule and the same tune sample. That shows whether the end-point alignment and the dip repeat.
   - Matching E0-paired seeds are needed for comparative claims.
   - Matching λ = 1 seeds are needed to claim stop-gradient reliably changes the outcome. That also bears on the CE question.
   - Costs per seed: about 46 min (stop-gradient), 48 min (λ = 1) and 24 min (E0-paired).
3. λ = 0.1 with stop-gradient.

## Replication, seeds 1 and 2 (2026-11-09): stop-gradient's gain at the trained read-out holds; the no-[PRED] gain and the trajectory don't

**Ran:** `runs/011/run_traj_s12.sh`.
- For seeds 1 and 2: E0-paired, λ = 1, and λ = 1 with stop-gradient, each one full epoch.
- Snapshots at steps 300 and 800, every 1,000 steps after that, and the final step. That's 5.9 GB of snapshots for seeds 0–2 together, in `runs/011/*@*.pt`.
- Tune diagnostics use the same fixed 1,024 held-out pairs as seed 0 (`diag_traj_tune_s{1,2}.json`).
- Probes: `probes_v2_paired_s{1,2}.json`. Run summaries with CE: `{e0paired,llmjepa_l1,llmjepa_sg_l1}_s{1,2}.json`.
- All of these are kept in `reports/010-data/`.
- Seed 0 has sparser snapshots (300, 800, 2,000, 5,000), and its λ = 1 and E0-paired snapshots come from reruns to step 5,000.

**Final checkpoints,** centered retrieval top-1 on held-out tune pairs (chance 0.001):

| seed | E0-paired: eot / random [PRED] | λ = 1: pred / eot | **stop-grad: pred** / eot | stop-grad off-mean (pred) |
|---|---|---|---|---|
| 0 | 0.076 / 0.076 | 0.068 / 0.003 | **0.452** / 0.341 | 0.014 |
| 1 | 0.135 / 0.121 | 0.040 / 0.006 | **0.483** / 0.267 | 0.021 |
| 2 | 0.128 / 0.119 | 0.092 / 0.002 | **0.739** / 0.031 | 0.001 |

**Trajectories** (centered top-1; pred / eot for the JEPA arms):
- **λ = 1, no stop-gradient: the same pattern in all three seeds.**
  - The best sampled snapshot is early, at step 800 or before (0.35, 0.29, 0.24 pred).
  - The no-`[PRED]` read-out goes first: below 0.02 by step 2,000 in seeds 0 and 1, and by step 1,000 in seed 2.
  - The `[PRED]` read-out ends at 0.04–0.09, below E0-paired.
- **Stop-gradient: the trained-read-out gain holds at the end, but the path differs by seed.**
  - *Seed 1* swings widely between neighbouring snapshots: for example 0.83 at step 10,000, 0.23 at 11,000, 0.85 at 12,000, 0.40 at 13,000. Its peak is 0.86 (step 9,000).
  - *Seed 2* stays at 0.64–0.85 on the `[PRED]` read-out from step 3,000 on. But its no-`[PRED]` read-out drops from 0.54 to 0.07 between steps 12,000 and 13,000, and stays at 0.03–0.05 to the end.
  - *Seed 0* dipped to 0.04 at step 5,000 (see above).
  - A binomial SE at these rates is at most about 0.016, so swings of 0.3–0.6 are changes in the model, not sampling noise from the pair draw.
- **E0-paired's closing-EOT alignment** moves between 0.12 and 0.24 over training in seeds 1 and 2 and ends at 0.13. Seed 0's fall to 0.08 is the low end.
- **Concentration size and retrieval quality move separately again.** Seed 2's stop-gradient run has the best final `[PRED]` retrieval (0.74) at an off-mean share of only 0.001, while seed 1's has 0.021 and retrieves 0.48.
- **Caution on reading peaks:** each seed has 20 snapshots scored on one fixed tune sample. The best snapshot is therefore an optimistic estimate. The final checkpoint, fixed in advance, is the fair comparison.

**CE** (nats/token, mean of 3 seeds; differences paired by seed, since each seed shares its CE batches across the three arms):

| | tune | val | val unseen | SD across seeds (val unseen) | val unseen − E0-paired, per seed | mean ± SE |
|---|---|---|---|---|---|---|
| E0-paired | 1.3601 | 1.3992 | 1.4193 | 0.0065 | | |
| λ = 1 | 1.3552 | 1.3943 | 1.4146 | 0.0023 | −0.009, +0.004, −0.009 | −0.005 ± 0.004 |
| λ = 1 + stop-grad | 1.3568 | 1.3959 | 1.4160 | 0.0040 | −0.001, −0.000, −0.009 | −0.003 ± 0.003 |

- **Seed 0's −0.009 for λ = 1 doesn't hold up as a clear effect.** Over three seeds the mean is −0.005 ± 0.004, about 1 SE. Seed 1 goes the other way.
- **E0-paired varies much more across seeds** (SD 0.0065) than E0 on stories (about 0.001). That isn't explained here. Seed 0's single-seed comparisons above should be read with that spread in mind.
- Both JEPA arms are within the report 008 CE allowance (no more than 0.02 worse).

**Probes** (3-seed means; differences paired by seed, mean ± SE):

| | L4 fut_8 (nats) | L4 to_end − position (R²) | L6 fut_8 | L6 to_end − position |
|---|---|---|---|---|
| E0-paired | 0.256 | 0.278 | 0.286 | 0.213 |
| λ = 1 − E0-paired | +0.003 ± 0.002 | 0.000 ± 0.003 | −0.003 ± 0.002 | **−0.015 ± 0.004** |
| stop-grad − E0-paired | +0.004 ± 0.004 | −0.001 ± 0.003 | +0.001 ± 0.001 | −0.002 ± 0.003 |

- **At layer 4, the report 008 criterion's primary layer, neither JEPA arm differs from E0-paired by more than 2 SE.** By that criterion, neither gives a better representation.
- **λ = 1 lowers layer-6 `to_end` by 0.015 (about 3.7 SE).** That fits its states being pulled toward a shared direction at the end, but this wasn't a planned comparison.
- For scale, NextLat λ = 0.1 was +0.026 fut_8 and +0.021 to_end over E0 at layer 4.

**What this establishes** (three seeds, one epoch):
- **The published construction without stop-gradient reliably loses held-out alignment.** λ = 1 ends below E0-paired on both read-outs in all three seeds.
- **Stop-gradient reliably gives much better final alignment at its trained `[PRED]` read-out:** 0.45–0.74 against 0.08–0.14 for E0-paired. That comparison has an asymmetry, though: E0-paired's `[PRED]` is random, not trained. On the controlled no-`[PRED]` read-out, the gain holds in two seeds (0.34 and 0.27) and fails in the third (0.03). So it isn't reliable.
- **Training under stop-gradient is unstable** in retrieval terms, so results depend on when training stops.
- **Neither arm changes the report 008 probes at layer 4,** and CE differences are within about 1 SE.

**What it doesn't:** why the alignment is unstable, whether the `[PRED]` read-out's alignment is useful for anything beyond retrieving its own summary, or anything about LeCun-style JEPA in general.

**Options:**
1. **An explicit anti-collapse term** (VICReg variance and covariance, or SIGReg) with stop-gradient, as a labeled new variant. It would be judged on held-out retrieval at the final checkpoint and on its stability across snapshots, not on variance statistics.
2. **Look into the instability** using the saved snapshots (no training): for example, what changes in the `[PRED]` embeddings, or in the summary embedding, between seed 1's steps 10,000, 11,000 and 12,000.
3. **λ = 0.1 with stop-gradient,** in case the instability comes from the term's weight.

## Volume control: implementation and pilot plan (2026-11-09)

**What's being tested.** Volume control preserves diversity in a representation while another objective pushes for agreement. Without that counterpressure, a model can lower its loss by making different inputs produce nearly identical representations. Oursland's [2601.06478](https://arxiv.org/abs/2601.06478) implements it with two penalties: variance, against constant features, and decorrelation, against features that duplicate each other. Features can each have high variance while all encoding the same quantity, so both matter.

- **This is a testable adaptation, not an established result.** The paper tests a single-layer decoder-free model with a log-sum-exp objective. Its account doesn't by itself give an anti-collapse guarantee for a cosine JEPA objective.
- **Close relatives:** VICReg (agreement, plus a variance hinge, plus covariance redundancy reduction) and LeJEPA's SIGReg (an isotropic Gaussian target for the embedding distribution, which is broader). There is no evidence yet that this form beats either here.
- **Success** means stable held-out discrimination (final checkpoint, on both read-outs, and across snapshots), useful probes or downstream behavior, and acceptable CE. Variance statistics alone don't count: more volume can encode irrelevant variation.

**Implementation** (`volume_terms` in `llmjepa.py`; `--vol-var`, `--vol-tc` in `train.py`, default 0, which leaves training unchanged):

`L = CE + λ (1 − cos) + w_var · L_var + w_tc · L_tc`, where each penalty is the average over the two views' read-outs (the story's `[PRED]` read-out and the summary's closing EOT), and for a batch z:
- `L_var = −mean_j log Var(z_j)`
- `L_tc = ‖Corr(z) − I‖²_F / d`

**Departures from the paper, each deliberate:**
- **Unit-normalized embeddings.** Cosine doesn't oppose growth in scale, unlike the paper's LSE term, so on raw embeddings `−log Var` could fall without limit by inflating them. On the unit sphere the total variance is capped.
- **Divided by d** (a mean over dimensions, and the Frobenius norm over d), so the weights don't depend on the width. The paper sums over 64 units.
- **Always float32.** A matmul under autocast would otherwise run in bf16.
- **The target's volume gradient is kept under `--jepa-sg`.** Stop-gradient stops only the alignment gradient.

**Limits of the estimate.** With 64 pairs in 384 dimensions, the sample correlation has rank at most 63, so `L_tc` can't go below about 5 in a batch, even for embeddings that are independent across the data. The gradient can still reduce true correlations, but it's noisy. `--jepa-batch` can raise the batch at extra cost. VICReg also uses batches smaller than its embedding width.

**Tests** (`tests/test_llmjepa.py`, 66 passing in all): the formula against numpy, scale invariance, higher variance penalty when concentrated, higher decorrelation penalty with duplicated features, finite values and gradients on identical embeddings, float32 under autocast, and that the target keeps its gradient under stop-gradient.

**Weights: a smoke test ruled out the paper's 1.0.** At `w_var = w_tc = 1`, the gradient norm is 20–50 (about 1 without the terms). With a gradient clip of 1.0, that shrinks the CE update, and CE at step 100 is 6.95 against 5.55. The paper's weights were untuned, and its model differs. So the pilot uses 0.01 and 0.1 (both penalties at the same weight), bracketing a volume gradient comparable to CE's.

**Pilot** (`runs/011/run_vol_pilot.sh`; about 15 min of GPU, not run yet):
- λ = 1, **no stop-gradient** (the case that loses alignment in all three seeds), seed 0, 2,000 steps of the full-epoch LR schedule, snapshots at 300, 800 and 2,000.
- Tune diagnostics on the same held-out pairs, alongside the existing seed-0 E0-paired and λ = 1 snapshots at the same steps (`diag_vol_pilot_s0`).
- **Read it as a screen only.** The earlier 300-step pilot showed that early results may not last. λ = 1's no-`[PRED]` read-out had already fallen by step 2,000 (0.014), so that's the first thing to look at. A promising setting would need a full epoch and more seeds.

## Volume-control pilot (2026-11-09): alignment holds to step 2,000 at no CE cost, but retrieval turns out to be solvable by word overlap

**Ran:** `runs/011/run_vol_pilot.sh` as planned: λ = 1, no stop-gradient, seed 0, 2,000 steps of the full-epoch LR schedule, with both penalties at weight w. Diagnostics are in `reports/010-data/diag_vol_pilot_s0.json`, run summaries in `vol_w0.01_s0.json` and `vol_w0.1_s0.json`.

Centered retrieval top-1 on the fixed 1,024 held-out tune pairs (chance 0.001). Pred / eot (no `[PRED]`) for the JEPA arms; eot for E0-paired:

| step | E0-paired | λ = 1 | **λ = 1 + volume, w = 0.01** | λ = 1 + volume, w = 0.1 |
|---|---|---|---|---|
| 300 | 0.167 | 0.272 / 0.268 | 0.687 / 0.676 | 0.093 / 0.093 |
| 800 | 0.146 | 0.349 / 0.317 | 0.968 / 0.969 | 0.824 / 0.829 |
| 2,000 | 0.140 | 0.288 / 0.014 | **0.979 / 0.979** | 0.958 / 0.959 |

At step 2,000:

| | E0-paired | λ = 1 | w = 0.01 | w = 0.1 |
|---|---|---|---|---|
| tune-prefix CE | 1.8446 | 1.8467 | **1.8429** | 2.0001 |
| off-mean share, story pred | 0.063 | 0.0001 | 0.052 | 0.74 |
| centered effective rank, story pred / summary | 7.5 / 9.3 | 35 / 40 | 233 / 233 | 228 / 227 |
| raw cos, matched / shuffled | 0.965 / 0.934 | 0.9999 / 0.9999 | 0.990 / 0.948 | 0.915 / 0.260 |
| centered cos, matched | 0.609 | 0.434 | 0.812 | 0.883 |
| story last-token retrieval (top-1) | 0.180 | 0.071 | 0.000 | 0.044 |
| `train_s` | 165 | 337 | 360 | 361 |

**The lexical baseline.** A top-1 of 0.98 was high enough to need a check, so I added `llmjepa_lexical.py`: retrieval by token overlap alone, no model, on the same 1,024 pairs (`reports/010-data/lexical_tune.json`).

| | top-1, raw | top-1, centered | top-10, centered |
|---|---|---|---|
| TF-IDF | 0.967 | 0.979 | 1.00 |
| binary × IDF | 0.977 | 0.986 | 1.00 |

**This changes how every retrieval number in this report should be read.** Among 1,024 random pairs, a summary can be found almost perfectly from the words it shares with its story. Retrieval here doesn't require anything beyond lexical overlap, so high retrieval doesn't show abstraction or structural understanding. No model in this report, including the stop-gradient runs' best snapshots (0.86), beats the better bag-of-tokens score (0.986).

**What the baseline does and doesn't change.** It doesn't invalidate the volume-control result: over this window, VC still preserves discriminability and greatly raises effective rank. What it removes is the inference from high retrieval to semantic understanding. It also doesn't show that the model is using word overlap, which is untested.

**Reading.**
- **Volume control did what it was built to do, over this short window.** At w = 0.01, the no-`[PRED]` read-out, which λ = 1 had lost by step 2,000 (0.014), is at 0.979. Off-mean share is 0.05 against 0.0001, and effective rank is 233 against 35.
- **CE is not hurt at w = 0.01** (1.8429 against 1.8446 for E0-paired). w = 0.1 is much worse (2.0001, +0.156), and it would fail the report 008 allowance if that gap persisted.
- **Removing the `[PRED]` tokens at inference barely changes retrieval:** the two read-outs differ by at most 0.011 at every step, for both weights (largest: 0.6865 against 0.6758, w = 0.01, step 300). This doesn't show the tokens are unnecessary, since they were present during training. That needs a matched run trained without them.
- **Direct retrieval from the story's last token is worse than baseline** (0.000 against 0.18). This is specific to this metric: it doesn't establish that useful information is absent there.
- **The JEPA loss settles at about the penalty weight:** 0.0100 at w = 0.01, and about 0.10 at w = 0.1, from step 300 on. A simplified balance accounts for the scale. Let `s` be the off-mean share and `c` the centered matched cosine, and assume both views have equal `s`, aligned means and roughly constant norms. Then the alignment loss is about `s(1 − c)`. Holding the residual geometry and `c` fixed, the variance term contributes about `−w log s`, so `L(s) ≈ λ s(1 − c) − w log s`, which is minimized at `λ s(1 − c) ≈ w`. With λ = 1, the measured values fit at w = 0.01: 0.0146 × (1 − 0.298) = 0.0102 at step 300, and 0.052 × (1 − 0.812) = 0.0097 at step 2,000. At w = 0.1, step 2,000 gives 0.74 × (1 − 0.883) = 0.087, so the fit is looser. In training, `c`, both means, CE and the decorrelation term all change too, so this explains the observed scale but isn't a general law that w sets the remaining alignment error.
- **`L_tc` stays near its sampling floor** (6.8, where independent features would give about 6). So these batches can't tell whether true correlations are falling. The rise in effective rank on 1,024 pairs suggests the embeddings are spreading, but this doesn't separate the two penalties, since they were only run together.

**What this establishes** (one seed, 2,000 steps): volume control at w = 0.01 keeps both read-outs discriminating where plain λ = 1 loses the no-`[PRED]` one, keeps the embeddings far less concentrated, and has no visible CE cost. **What it doesn't:**
- that this lasts: stop-gradient seed 0 was at 0.51 at step 2,000 and fell to 0.05 at step 5,000;
- what information the retained distinctions carry. They could be no more than which words occurred, or they could be more; this test can't tell;
- anything about probes, which weren't run at 2,000 steps, or held-out CE.

**Options:**
1. **A small, manually checked contrast set where vocabulary can't solve the task** (no training, uses saved snapshots). Each held-out story gets its correct summary and foils that share its words as far as possible: "Jack chased Jane" against "Jane chased Jack", or a success against a failed attempt. TF-IDF and the saved models are scored on exactly those alternatives. Each item needs a hand check that the foil really is false of the story, and about 100 items gives a standard error near 0.05 around chance.
   - Two versions I first proposed don't work. Restricting candidates to TF-IDF's top-ranked summaries can't make a case harder when TF-IDF already ranks the correct summary first, which it does for about 98% of queries. Scoring only TF-IDF's mistakes leaves 22 cases for centered TF-IDF (14 for binary × IDF), which is useful as examples but too few for a benchmark.
2. **A full epoch of w = 0.01,** with snapshots and probes, to see whether it's stable.
3. **Each penalty alone,** to separate the variance and decorrelation effects.

We have initial evidence that volume control fixes the measured geometric degeneration. Its durability, and what information it preserves, are still open.

## Contrast set: draft and scoring plan (2026-11-09)

**Purpose.** A cheap, exploratory check of which outcome we're in: VC mainly preserves lexical matching (still a useful anti-collapse result, but a narrower claim), or VC also improves sensitivity to relations (a stronger reason to invest in full runs, ablations and a larger independently built evaluation). It's a development set, not confirmatory evidence.

**The set** (`reports/010-data/contrast_v0.json`, review copy `contrast_v0_review.md`): 15 groups of two hand-written stories, 30 in all, with 5 groups each for who did what to whom, event order, and success versus failure.
- Each group has two summaries and reverses which is correct between its stories, so always preferring one candidate gets exactly half.
- The two summaries have identical BPE token inventories in 13 groups. S3 differs by reached / did not reach (changed in review from managed / failed, since Max did climb partway), and S4 by one "not". On the 13, TF-IDF ties by construction.
- In 8 groups the story's first-mentioned name or event is not first in the correct summary, so copying surface order picks the wrong one.
- Each group records the intended distinction, why the wrong summary is wrong, and any ambiguity flags.
- **Limit:** the stories are 35–59 tokens, while real tune stories are about 200 (5th percentile 130), and the summaries are shorter too. Embeddings of these texts may sit in an unusual region for the model.

**Scoring plan, after manual review.** Candidates are compared by the cosine of story and summary embeddings, using the training views (EOT + story + `[PRED]` × 2 + EOT; EOT + "\nSummary: ..." + EOT), with the `[PRED]` and no-`[PRED]` read-outs reported separately.
- **Checkpoints:** seed 0, step 2,000: `e0paired_s0_traj`, `llmjepa_l1_s0_traj`, `llmjepa_sg_l1_s0`, `vol_w0.01_s0`. E0-paired's `[PRED]` read-out is untrained, as elsewhere in this report.
- **No per-question centering.** Centering within a two-candidate question changes the scoring geometry with the candidate set. Raw cosine is reported, and centered cosine uses each model's means (per view and read-out) estimated once from the fixed 1,024 held-out tune pairs.
- **Reported:** accuracy, the margin (correct minus incorrect cosine), and each individual error. TF-IDF is scored the same way.

**Rules fixed after review, before any score was seen** (coded in `llmjepa_contrast.py --score`):
- The reviewed file is `contrast_v0.json`, SHA-256 `fd57a1e9…1f49fc`, which the scorer checks. Candidate order is a then b. Calibration, checkpoints and read-outs are as above; TF-IDF's IDF and means also come from the calibration pairs.
- The 26 stories in exact-inventory groups are reported apart from the 4 in near-match groups (S3, S4), and each category is reported separately.
- A tie gets half credit and is counted, unlike the pessimistic convention in the retrieval ranks, which would give TF-IDF's indistinguishable candidates 0% rather than chance-level credit.
- For each reversal group we report whether both stories are correct. A fixed candidate preference gets 50% of items but can't get both. The 30 stories are paired observations, not 30 independent examples.
- **Limits:** these are identical token inventories, not identical token sequences. Opposing first-mention order defeats that particular shortcut, not all word-order or local-phrase shortcuts. The stories stay short for this first pass; failure here would mean the evaluated read-out failed this short-story test, not that the model lacks relational information everywhere.

## Contrast set: results (2026-11-09): every read-out is at chance

**Ran:** `python llmjepa_contrast.py --score` on the reviewed set, under the rules above. Results are in `reports/010-data/contrast_scores_v0.json`, including every margin. Accuracy gives ties half credit. A group is "both right" only if both its stories have a positive margin, and there are 15 groups. "Who / order / outcome" are the three categories.

**Raw cosine:**

| | all 30 | exact 26 | near 4 | groups: both right / both wrong / split or tied | mean margin, exact | who / order / outcome |
|---|---|---|---|---|---|---|
| TF-IDF | 0.500 | 0.500 (26 ties) | 0.500 | 0 / 0 / 15 | +0.00000 | 0.50 / 0.50 / 0.50 |
| E0-paired, `[PRED]` (untrained) | 0.433 | 0.423 | 0.500 | 0 / 2 / 13 | -0.00013 | 0.30 / 0.50 / 0.50 |
| E0-paired, no `[PRED]` | 0.467 | 0.462 | 0.500 | 0 / 1 / 14 | -0.00017 | 0.40 / 0.50 / 0.50 |
| λ = 1, `[PRED]` | 0.500 | 0.500 | 0.500 | 1 / 1 / 13 | +0.00000 | 0.50 / 0.50 / 0.50 |
| λ = 1, no `[PRED]` | 0.467 | 0.462 | 0.500 | 0 / 1 / 14 | -0.00000 | 0.40 / 0.50 / 0.50 |
| stop-gradient, `[PRED]` | 0.500 | 0.500 | 0.500 | 0 / 0 / 15 | +0.00000 | 0.50 / 0.50 / 0.50 |
| stop-gradient, no `[PRED]` | 0.533 | 0.500 | 0.750 | 1 / 0 / 14 | +0.00000 | 0.50 / 0.50 / 0.60 |
| **VC, w = 0.01**, `[PRED]` | 0.467 | 0.462 | 0.500 | 2 / 3 / 10 | +0.00005 | 0.50 / 0.40 / 0.50 |
| **VC, w = 0.01**, no `[PRED]` | 0.467 | 0.462 | 0.500 | 2 / 3 / 10 | +0.00006 | 0.50 / 0.40 / 0.50 |

**Centered cosine, with means from the 1,024 calibration pairs:**

| | all 30 | exact 26 | near 4 | groups: both right / both wrong / split or tied | mean margin, exact | who / order / outcome |
|---|---|---|---|---|---|---|
| TF-IDF | 0.500 | 0.500 (26 ties) | 0.500 | 0 / 0 / 15 | +0.00000 | 0.50 / 0.50 / 0.50 |
| E0-paired, `[PRED]` (untrained) | 0.400 | 0.385 | 0.500 | 0 / 3 / 12 | -0.00096 | 0.30 / 0.50 / 0.40 |
| E0-paired, no `[PRED]` | 0.433 | 0.423 | 0.500 | 1 / 3 / 11 | -0.00185 | 0.30 / 0.60 / 0.40 |
| λ = 1, `[PRED]` | 0.533 | 0.538 | 0.500 | 2 / 1 / 12 | +0.00095 | 0.60 / 0.50 / 0.50 |
| λ = 1, no `[PRED]` | 0.533 | 0.500 | 0.750 | 2 / 1 / 12 | -0.00040 | 0.40 / 0.60 / 0.60 |
| stop-gradient, `[PRED]` | 0.533 | 0.538 | 0.500 | 2 / 1 / 12 | +0.00037 | 0.50 / 0.50 / 0.60 |
| stop-gradient, no `[PRED]` | 0.500 | 0.500 | 0.500 | 0 / 0 / 15 | +0.00064 | 0.50 / 0.50 / 0.50 |
| **VC, w = 0.01**, `[PRED]` | 0.500 | 0.500 | 0.500 | 3 / 3 / 9 | +0.00123 | 0.50 / 0.50 / 0.50 |
| **VC, w = 0.01**, no `[PRED]` | 0.500 | 0.500 | 0.500 | 3 / 3 / 9 | +0.00146 | 0.50 / 0.50 / 0.50 |

TF-IDF ties on the 26 exact-inventory stories, as it must. On the 4 near-match stories it prefers the summary without "not" both times, so it's right on S3a and S4a and wrong on S3b and S4b.

**Stories scored incorrect, centered:**

- E0-paired, `[PRED]` (untrained): R1b, R2b, R3a, R4a, R4b, R5a, R5b, O1b, O2a, O3a, O4a, O5b, S1b, S2a, S2b, S3b, S4a, S5b
- E0-paired, no `[PRED]`: R1b, R2b, R3a, R4a, R4b, R5a, R5b, O1b, O2a, O3a, O5b, S1b, S2a, S2b, S3b, S4a, S5b
- λ = 1, `[PRED]`: R1b, R2a, R3b, R5a, O1b, O3b, O4a, O4b, O5a, S1b, S2a, S3b, S4b, S5a
- λ = 1, no `[PRED]`: R1b, R2b, R3b, R4a, R5a, R5b, O1b, O3a, O4a, O5b, S1a, S2b, S4b, S5a
- stop-gradient, `[PRED]`: R1a, R2a, R2b, R3b, R5a, O1a, O2b, O3b, O4b, O5b, S1b, S2b, S3a, S4b
- stop-gradient, no `[PRED]`: R1a, R2b, R3b, R4b, R5a, O1a, O2b, O3b, O4b, O5b, S1b, S2b, S3a, S4b, S5a
- **VC, w = 0.01**, `[PRED]`: R2a, R2b, R3a, R3b, R5a, O1a, O3b, O4a, O4b, O5a, S1b, S2b, S3a, S4a, S5a
- **VC, w = 0.01**, no `[PRED]`: R2a, R2b, R3a, R3b, R5a, O1a, O3b, O4a, O4b, O5a, S1b, S2b, S3a, S4a, S5a

**Stories scored incorrect, raw:**

- E0-paired, `[PRED]` (untrained): R1a, R2a, R3a, R4a, R4b, R5a, R5b, O1b, O2a, O3a, O4b, O5b, S1b, S2b, S3b, S4a, S5b
- E0-paired, no `[PRED]`: R1a, R2a, R3a, R4a, R4b, R5a, O1b, O2a, O3a, O4b, O5b, S1b, S2b, S3b, S4a, S5b
- λ = 1, `[PRED]`: R1b, R2a, R3a, R4a, R5a, O1b, O2b, O4a, O4b, O5a, S1b, S2a, S3b, S4b, S5a
- λ = 1, no `[PRED]`: R1b, R2a, R3b, R4b, R5a, R5b, O1b, O2b, O3b, O4a, O5b, S1b, S2a, S3b, S4b, S5b
- stop-gradient, `[PRED]`: R1b, R2b, R3b, R4b, R5b, O1a, O2b, O3b, O4b, O5b, S1b, S2b, S3a, S4a, S5a
- stop-gradient, no `[PRED]`: R1b, R2b, R3b, R4b, R5b, O1a, O2b, O3b, O4b, O5b, S1b, S2b, S3a, S5a
- **VC, w = 0.01**, `[PRED]`: R2a, R2b, R3a, R3b, R5a, O1a, O2b, O3b, O4a, O4b, O5a, S1b, S2b, S3a, S4b, S5a
- **VC, w = 0.01**, no `[PRED]`: R2a, R2b, R3a, R3b, R5a, O1a, O2b, O3b, O4a, O4b, O5a, S1b, S2b, S3a, S4b, S5a

**Reading.**
- **No evaluated read-out shows sensitivity to these relations.** On the 26 exact-inventory stories, centered accuracy runs from 0.385 to 0.538, and raw from 0.423 to 0.500. VC is 0.500 centered on both read-outs and 0.462 raw. No arm separates from the others.
- **VC gets as many groups wrong in both directions as right:** 3 both right, 3 both wrong, 9 split, on both read-outs and centered. That's a coin flip per story. Its preference flips between a group's two stories more often than the other arms' (6 of 15 groups centered, against 0 to 4), but the flips aren't toward the right answer. With this few groups, I wouldn't read anything further into that.
- **Of the two outcomes this check was built to distinguish, this one fits the narrower claim:** at step 2,000, VC's discrimination isn't accompanied by measurable sensitivity to who did what, event order or outcome. It remains a useful anti-collapse result on the geometry measured earlier. It doesn't show that the model matches on words; it shows only that this test found nothing beyond that.
- **Margins on the raw λ = 1 and stop-gradient arms are around 0.00001,** which is what concentration predicts; their raw accuracies are close to sign noise.

**What this doesn't show.**
- That the model lacks relational information. The result is about these read-outs on this short-story test. Other layers, or the model's own next-token predictions, could still carry it.
- Anything about full-epoch models: these are seed 0, step 2,000. E0-paired is also at chance here, so there's **no positive control**, and we don't know that any model in this family can pass this test.
- A precise estimate: treating each group as one observation, the standard error of accuracy is about 0.08 for VC, so moderate sensitivity isn't excluded. This is a development set.

## Planned experiment: JEPA with a distance-based auxiliary loss (2026-11-09)

**Status:** proposed; no implementation or training yet. This is a new objective, not a reproduction of LLM-JEPA. Start with a small controlled pilot; collect longer runs and additional seeds only if the result warrants them. Keep this separate from the existing cosine-plus-VC experiment.

**Question.** Does predicting distance-derived feature membership preserve useful shared information better than aligning raw activation directions? Under Oursland's interpretation, small distance means a strong match to a prototype. Cosine does not require an intensity interpretation, but large-magnitude coordinates dominate its dot product and it ignores overall scale. Applied directly to distance-valued features, it can emphasize shared large distances rather than shared close matches. Our GPT read-outs are signed residual vectors, however; we have not established that their individual coordinates are distances. The proposed head makes that interpretation explicit instead of assuming it.

**Sources and scope.**
- Oursland, [Interpreting Neural Networks through Mahalanobis Distance](https://arxiv.org/abs/2410.19352): the connection between affine transforms, whitening, and distance from a prototype.
- Oursland, [Neural Networks Learn Distance Metrics](https://arxiv.org/abs/2502.02103): distance versus intensity representations and OffsetL2.
- Oursland, [Gradient Descent as Implicit EM in Distance-Based Neural Models](https://arxiv.org/abs/2512.24780): responsibility-weighted gradients in distance/energy log-sum-exp objectives.
- Oursland, [Deriving Decoder-Free Sparse Autoencoders from First Principles](https://arxiv.org/abs/2601.06478): variance and decorrelation as volume control.
- Related controls: [LLM-JEPA](https://arxiv.org/abs/2509.14252), [VICReg](https://arxiv.org/abs/2105.04906), and [LeJEPA/SIGReg](https://arxiv.org/abs/2511.08544).

The derivation below is a proposed adaptation. These papers do not establish that it works for this GPT, that the learned prototypes are linguistic labels, or that it prevents every form of collapse.

### Distance head and two candidate objectives

Let z_s = Pred(Enc(story)) and z_t = Enc(summary), using the existing closing-EOT read-outs. Apply the same prototype-distance head to both views. For prototype j:

$$
D_j(z)=(z-\mu_j)^\top\Sigma_j^{-1}(z-\mu_j)
=\|\Sigma_j^{-1/2}(z-\mu_j)\|^2.
$$

D_j is a squared Mahalanobis distance: a smaller value means a closer match. Begin with fixed shared positive-definite covariance (identity is the simplest case), fixed temperature tau, and shared learned prototypes. Record feature scaling explicitly. A learned projection, if introduced, must also appear in the matched controls. Learned covariance and temperature are deferred because they add scale degeneracies and confounds.

**Candidate A: categorical prototype responsibilities (mixture baseline).** With fixed equal priors pi_j:

$$
r_j(z)=\frac{\pi_j\exp[-D_j(z)/(2\tau)]}
{\sum_k\pi_k\exp[-D_k(z)/(2\tau)]},\qquad
q_j=\operatorname{sg}(r_j(z_t)),\quad p_j=r_j(z_s).
$$

Use L_align = mean_i KL(q_i || p_i). Cross-entropy -sum_j q_j log p_j has the same source gradient because q is detached; report KL separately so target entropy is not confused with alignment error. The source gradient is

$$
\frac{\partial L_i}{\partial D_j}=\frac{q_j-p_j}{2\tau},\qquad
\nabla_{z_s}L_i=\frac1\tau\sum_j(q_j-p_j)\Sigma_j^{-1}(z_s-\mu_j).
$$

Gradient descent reduces distance to prototypes underrepresented by the source and increases distance to those overrepresented relative to the target. This explicitly learns from close-match evidence. Distances [1, 2] and [10, 20] have the same cosine direction but different responsibility confidence at a fixed temperature. Shared covariance normalization cancels in categorical responsibilities; if distinct Gaussian covariances are later learned, their determinant factors must be included for a likelihood interpretation.

**Candidate B: independent compatibilities (primary proposal).** A set of simultaneous labels need not compete for one unit of probability. Define independent feature compatibilities:

$$
a_j(z)=\exp[-D_j(z)/(2\tau)],\qquad q_{ij}=\operatorname{sg}(a_j(z_{t,i})),
$$
$$
L_{\mathrm{align}}=-\frac1{BK}\sum_{i,j}
\left[q_{ij}\log a_j(z_{s,i})+(1-q_{ij})\log(1-a_j(z_{s,i}))\right].
$$

This makes a Bernoulli modeling assumption for each feature, not a categorical mixture assumption. Several prototypes may match at once, or none may match. For one feature with source compatibility a, its gradient with respect to squared distance is (q-a)/(2 tau (1-a)), away from the boundary a=1. It attracts when the target compatibility is higher and repels when it is lower. Implement stable log probabilities and explicitly test the zero-distance boundary; naive exp followed by log can produce infinities. Bernoulli KL has the same detached-target source gradient and should be logged as alignment error, since BCE includes target entropy.

Candidate B is the closer fit to the sets-of-labels hypothesis; candidate A is a useful alternative, not a prerequisite for the first pilot. Compatibility is not a calibrated probability without further evidence.

### Volume control and remaining degeneracies

Neither objective prevents constant assignments: if every input produces the same compatibility vector, matched views agree without retaining distinctions. Proposed total loss:

$$
L=L_{\mathrm{CE}}+\lambda L_{\mathrm{align}}
+\alpha L_{\mathrm{variance}}+\beta L_{\mathrm{decorrelation}}.
$$

- Measure and regularize the distance head's **compatibility outputs**, not only the upstream hidden states. Hidden states can vary while assignments remain constant. Retain upstream diagnostics too.
- Stop-gradient detaches only the alignment target. Its volume-control path remains differentiable. Shared encoder and head weights still update through the source and CE paths; this is not a frozen teacher.
- For candidate B, bounded compatibilities prevent unbounded variance growth by scaling the outputs, but distances can still saturate every compatibility near zero. Test initialization, distance scaling, gradient magnitudes, prototype redundancy, and feature occupancy before a pilot.
- Do not blindly reuse the unit-normalization in the current cosine VC implementation: it would alter the absolute independent compatibilities. Specify the VC equations and weights for this output space before running.
- Candidate A lies on a simplex: its coordinates sum to one, so its covariance is singular and arbitrary independent-variance targets are impossible. It needs geometry-appropriate constraints. Even candidate B cannot have full-rank batch covariance when its width exceeds B-1; the present batch size is 64.
- Linguistic labels can legitimately correlate. Decorrelation is a soft diversity bias, not a demand that meaningful relations be independent. Increased volume is not evidence of better semantics.

### Pilot, controls, and decision rules

1. **Verify the mathematics in code:** distances against a hand calculation; monotonic compatibility with distance; analytical gradients against autograd; stable boundary behavior; stop-gradient isolation; and collapse/saturation examples. Test data-independent initialization before training.
2. **Choose one small primary pilot:** candidate B plus VC, seed 0, to step 2,000 with the full-epoch LR schedule and snapshots at 300, 800, and 2,000. Fix head width, covariance, temperature, normalization, initialization, loss reductions, and weights before reading evaluation results. Record any smoke-test tuning separately.
3. **Matched comparisons:** retain existing cosine-plus-VC as context, and add a cosine control with the same head, parameters, initialization, compatibility output, and VC. Change only the alignment loss for the direct objective comparison. Keep CE batches, pair batches, model size, and schedule matched; report compute overhead. Do not attribute benefits from an added head to the new loss.
4. **Separate later ablations:** candidate A versus B; VC off, variance only, decorrelation only, and both; target stop-gradient versus both-view alignment. Do not launch the full grid before the primary pilot is informative.
5. **Evaluate on tune:** fixed-pair retrieval with the loss-appropriate assignment divergence, raw/centered cosine as secondary diagnostics, head and original read-outs, feature occupancy and redundancy, effective rank, tune CE, and the existing contrast development set. Use the same candidate sets and report lexical baselines. Score both predictor and no-predictor inputs. Freeze scoring and calibration before inspecting outcomes.
6. **Interpret contrasts cautiously:** the current short-story set has no demonstrated positive model control. Passing would motivate independent confirmation; failing would not establish absence of relational information. A strong lexical-retrieval score alone is insufficient.
7. **Advance only on useful evidence:** preserved discrimination without unacceptable CE cost is an initial screen. If promising, run a full epoch with denser snapshots and probes, then matched seed replication and a larger independent structural evaluation. Do not select a best snapshot and present it as a final-checkpoint result.

**Outcomes that change the plan:** if VC improves geometry but not discrimination, volume alone is insufficient; if the matched cosine head performs equally well, the gain is not specific to the distance-derived alignment loss; if only lexical retrieval improves, bound the claim accordingly. The intended contribution is a tested connection between distance-signal learning and useful representations, not simply replacing one similarity function with another.
