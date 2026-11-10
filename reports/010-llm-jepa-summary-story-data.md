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

## Log-likelihood candidate positive control: rules (2026-11-09)

Added after the contrast results, so it's a separate analysis of the same reviewed set (`llmjepa_contrast.py --loglik`). It's a candidate positive control until it succeeds. It uses no training, and these rules were recorded before any likelihood was computed.

- **Score.** For each story and each of its two candidates, the summed log-probability of the candidate's tokens through its terminating EOT, conditioned on EOT + story + `"\nSummary:"`. In the training format the space after the colon is part of the candidate's first token (` Tom`), so the context ends at the colon. Only the continuation is scored. The margin is correct minus incorrect.
- **Primary:** the summed score on the 26 exact-inventory stories, where the candidates have equal length, so a length preference is controlled.
- **Secondary:** the 4 near-match stories, reported separately, with the score per candidate token as a sensitivity check.
- **As before:** margins, tied stories at half credit, categories and reversal-group outcomes.
- **Checkpoints, durations kept apart:** step 2,000 (E0-paired, λ = 1 and stop-gradient, seeds 0–2, and VC w = 0.01, seed 0) and full epoch (E0-paired, λ = 1 and stop-gradient, seeds 0–2). No full-epoch VC model exists yet. Log-likelihood doesn't use the read-out or `[PRED]`.

**Interpretation, set in advance:**
- *Likelihood succeeds, embeddings fail:* the model can distinguish the summaries when conditioned on the story, and direct embedding similarity fails to expose that ability. This doesn't prove the information was already stored in the closing-EOT vector, since the model performs additional computation while processing the summary.
- *Both fail:* neither tested interface demonstrates the ability. That doesn't establish that the model cannot do the task under another formulation, or that longer training will fix it.
- *Full-epoch likelihood succeeds where step 2,000 fails:* stronger evidence that training duration matters for this test.

No numerical pass mark was set. The result is read from accuracy, group outcomes and margins, and it's a development set.

## Log-likelihood candidate positive control: results (2026-11-09): it hasn't succeeded

**Ran:** `python llmjepa_contrast.py --loglik` under the rules above. Every margin is in `reports/010-data/contrast_loglik_v0.json`. No story tied on any checkpoint. Accuracy is on the summed score unless marked per token.

**Step 2,000:**

| | exact 26 | exact groups: both right / both wrong / split | mean margin (nats) | near 4, sum / per token | who / order / outcome, all stories |
|---|---|---|---|---|---|
| E0-paired, seed 0 | 0.462 | 3 / 4 / 6 | +0.014 | 0.50 / 0.50 | 0.60 / 0.50 / 0.30 |
| E0-paired, seed 1 | 0.500 | 3 / 3 / 7 | +0.236 | 0.50 / 1.00 | 0.70 / 0.40 / 0.40 |
| E0-paired, seed 2 | 0.500 | 4 / 4 / 5 | +0.028 | 0.50 / 0.75 | 0.80 / 0.30 / 0.40 |
| λ = 1, seed 0 | 0.500 | 4 / 4 / 5 | -0.486 | 0.50 / 0.50 | 0.60 / 0.50 / 0.40 |
| λ = 1, seed 1 | 0.538 | 4 / 3 / 6 | -0.022 | 0.50 / 0.50 | 0.70 / 0.50 / 0.40 |
| λ = 1, seed 2 | 0.500 | 5 / 5 / 3 | -0.107 | 0.50 / 0.50 | 0.70 / 0.40 / 0.40 |
| stop-gradient, seed 0 | 0.423 | 3 / 5 / 5 | +0.148 | 0.50 / 0.50 | 0.50 / 0.50 / 0.30 |
| stop-gradient, seed 1 | 0.462 | 2 / 3 / 8 | -0.381 | 0.50 / 0.25 | 0.50 / 0.60 / 0.30 |
| stop-gradient, seed 2 | 0.500 | 3 / 3 / 7 | +0.709 | 0.50 / 0.75 | 0.70 / 0.40 / 0.40 |
| VC w = 0.01, seed 0 | 0.500 | 1 / 1 / 11 | -0.467 | 0.50 / 0.25 | 0.40 / 0.60 / 0.50 |

**Full epoch (no VC model exists yet):**

| | exact 26 | exact groups: both right / both wrong / split | mean margin (nats) | near 4, sum / per token | who / order / outcome, all stories |
|---|---|---|---|---|---|
| E0-paired, seed 0 | 0.538 | 4 / 3 / 6 | +0.783 | 0.50 / 0.50 | 0.80 / 0.40 / 0.40 |
| E0-paired, seed 1 | 0.615 | 6 / 3 / 4 | +0.734 | 0.50 / 0.75 | 0.80 / 0.50 / 0.50 |
| E0-paired, seed 2 | 0.462 | 3 / 4 / 6 | -0.239 | 0.50 / 0.50 | 0.50 / 0.50 / 0.40 |
| λ = 1, seed 0 | 0.423 | 2 / 4 / 7 | +0.362 | 0.50 / 0.50 | 0.60 / 0.40 / 0.30 |
| λ = 1, seed 1 | 0.423 | 3 / 5 / 5 | +0.787 | 0.50 / 0.25 | 0.50 / 0.50 / 0.30 |
| λ = 1, seed 2 | 0.462 | 3 / 4 / 6 | +0.796 | 0.50 / 0.75 | 0.60 / 0.50 / 0.30 |
| stop-gradient, seed 0 | 0.654 | 4 / 0 / 9 | +1.505 | 0.50 / 0.75 | 0.80 / 0.60 / 0.50 |
| stop-gradient, seed 1 | 0.538 | 4 / 3 / 6 | +0.239 | 0.50 / 0.50 | 0.70 / 0.50 / 0.40 |
| stop-gradient, seed 2 | 0.538 | 5 / 4 / 4 | +0.446 | 0.50 / 0.75 | 0.80 / 0.50 / 0.30 |

**How many checkpoints got each story right** (summed score, margin > 0):

| group | story order | step 2,000: story a / story b | full epoch: story a / story b |
|---|---|---|---|
| R1 | matches | 9 / 10 of 10 | 9 / 9 of 9 |
| R2 | opposes | 0 / 4 of 10 | 3 / 7 of 9 |
| R3 | opposes | 8 / 9 of 10 | 8 / 6 of 9 |
| R4 | matches | 6 / 10 of 10 | 9 / 9 of 9 |
| R5 | opposes | 0 / 6 of 10 | 0 / 1 of 9 |
| O1 | matches | 9 / 3 of 10 | 9 / 0 of 9 |
| O2 | opposes | 10 / 0 of 10 | 9 / 0 of 9 |
| O3 | matches | 10 / 5 of 10 | 9 / 7 of 9 |
| O4 | opposes | 5 / 1 of 10 | 9 / 0 of 9 |
| O5 | opposes | 3 / 1 of 10 | 1 / 0 of 9 |
| S1 | opposes | 3 / 2 of 10 | 0 / 1 of 9 |
| S2 | opposes | 0 / 1 of 10 | 3 / 3 of 9 |
| S3 | matches | 10 / 0 of 10 | 9 / 0 of 9 |
| S4 | matches | 10 / 0 of 10 | 9 / 0 of 9 |
| S5 | matches | 6 / 6 of 10 | 9 / 0 of 9 |

**Reading, against the interpretations set in advance.**
- **The control has not succeeded, so it stays a candidate.** On the 26 exact-inventory stories, step-2,000 accuracy is 0.423–0.538, and full-epoch accuracy is 0.423–0.654. Mean accuracy by arm is 0.44–0.58. No arm consistently gets both stories of a reversal group right.
- **At step 2,000, both interfaces fail.** Neither embedding similarity nor likelihood demonstrates the ability. That doesn't establish that the model can't do the task under another formulation, or that longer training will fix it.
- **Full epoch isn't stronger evidence that duration matters.** Best is stop-gradient seed 0 at 0.654 (4 groups both right, 0 both wrong), but seeds 1 and 2 are 0.538. Across seeds, E0-paired goes from 0.487 to 0.538 and stop-gradient from 0.462 to 0.577, while λ = 1 goes from 0.513 to 0.436. These don't show a duration effect, given the seed-to-seed spread.
- **VC at step 2,000 is 0.500, with 1 group both right, 1 both wrong and 11 split.** It's one seed, and it neither gains nor visibly loses against the other step-2,000 models.
- **Near-match stories:** every checkpoint gets S3a and S4a right and S3b and S4b wrong on the summed score, so it always prefers the candidate without "not". Per token, accuracy varies from 0.25 to 1.00 and shows no pattern.

**After-the-fact description, not a planned test.** Pooling checkpoints, likelihood is right on 0.74 (step 2,000) and 0.78 (full epoch) of stories in the 10 exact-inventory stories whose order matches the summary, and on 0.33 and 0.35 of the 16 that oppose it. That's what a preference for the story's surface order would produce, but the checkpoints are correlated, this split wasn't specified in advance, and the two sets of stories differ in content. R1 and R4 are reversed correctly at every full-epoch checkpoint, which could be a local phrase shortcut ("ran after Mia" toward "chased Mia"). R3 is mostly right even though its order opposes, so surface order isn't the whole account. Several groups are fixed preferences (O1, O2, O4, S5 at full epoch).

**What follows.** We still have no positive control on this set, so the embedding failure can't be read as a loss specific to JEPA or VC: the plain E0-paired model doesn't demonstrate the ability through its likelihood either. This doesn't change the case for the full-epoch VC run, which asks a different question, whether the anti-collapse effect lasts.

## Full-epoch volume control: plan (2026-11-09)

**Question:** does VC's anti-collapse effect survive training, without harming language modeling? The contrast set hasn't established a usable measure of structural improvement, so it doesn't block this.

**Configuration** (`runs/011/run_vol_full.sh`, about an hour of GPU): the pilot's, unchanged. λ = 1, no stop-gradient, both penalties at 0.01, seed 0, same data and full-epoch LR schedule. It's a fresh run from step 0 rather than a resume, so the schedule is the original one and the new step-2,000 snapshot can be compared with the pilot's.

**Measured:**
- Snapshots at 300, 800, 2,000, then every 1,000 steps, plus the final step. Fixed-tune-pair retrieval, concentration, effective rank and tune-prefix CE at each.
- At the final checkpoint: the existing probes, the full CE evaluation, and contrast scoring through both interfaces (embedding and likelihood). The embedding test also scores the seed-0 full-epoch comparators.

**Reporting.** The headline is the final checkpoint plus the trajectory, not the best retrieval snapshot. Near-perfect lexical retrieval would establish sustained discrimination, not understanding. If VC lasts, the next experiments are variance-only versus decorrelation-only, then replication of the informative conditions.

## Full-epoch volume control, seed 0 (2026-11-09): the anti-collapse effect lasts, CE cost is small, and the future-token probes are lower

**Ran:** `runs/011/run_vol_full.sh` as planned: a fresh run from step 0, λ = 1, no stop-gradient, both penalties at 0.01, seed 0, 17,217 steps. Results are in `reports/010-data/`: `vol_w0.01_s0_full.json`, `diag_vol_full_tune_s0.json`, `probes_v2_vol_full_s0.json`, `contrast_scores_v0_full_s0.json` and `contrast_loglik_v0_vol_full.json`. Training code is at ff5134e; the uncommitted changes in that tree were to contrast scoring and reports only.

**Consistency with the pilot.** The new step-2,000 snapshot matches the pilot closely but not exactly, as expected without deterministic mode: retrieval 0.975 / 0.972 against 0.980 / 0.979, tune-prefix CE 1.8415 against 1.8429, off-mean share 0.051 against 0.052, effective rank 234 against 233.

**Final checkpoint against the seed-0 full-epoch comparators** (fixed 1,024 held-out tune pairs; chance 0.001):

| final checkpoint | centered top-1, pred | centered top-1, eot | off-mean share, story pred | effective rank, story pred / summary | story last-token top-1 | val-unseen CE | `train_s` |
|---|---|---|---|---|---|---|---|
| E0-paired | n/a (random [PRED]) | 0.076 | 0.06226 | 5 / 6 | 0.182 | 1.4209 | 1421 |
| λ = 1 | 0.068 | 0.003 | 0.00002 | 35 / 32 | 0.009 | 1.4120 | 2890 |
| stop-gradient | 0.452 | 0.341 | 0.01369 | 2 / 2 | 0.025 | 1.4201 | 2749 |
| **VC, w = 0.01** | 0.957 | 0.959 | 0.26273 | 222 / 222 | 0.001 | 1.4265 | 2930 |

**Trajectory** (the same 1,024 pairs; JEPA loss stays at 0.010 from step 300 on):

| step | centered top-1, pred / eot | off-mean share, story pred | effective rank, story pred / summary | centered cos, matched | raw cos, shuffled | tune-prefix CE |
|---|---|---|---|---|---|---|
| 300 | 0.693 / 0.677 | 0.014 | 211 / 209 | 0.295 | 0.985 | 3.0945 |
| 800 | 0.976 / 0.974 | 0.021 | 236 / 234 | 0.568 | 0.978 | 2.1864 |
| 2,000 | 0.975 / 0.972 | 0.051 | 234 / 233 | 0.817 | 0.949 | 1.8415 |
| 3,000 | 0.974 / 0.972 | 0.077 | 234 / 235 | 0.869 | 0.923 | 1.7414 |
| 4,000 | 0.971 / 0.973 | 0.103 | 236 / 237 | 0.886 | 0.896 | 1.6828 |
| 5,000 | 0.966 / 0.967 | 0.110 | 233 / 234 | 0.917 | 0.890 | 1.6414 |
| 6,000 | 0.963 / 0.963 | 0.117 | 234 / 232 | 0.924 | 0.883 | 1.6051 |
| 7,000 | 0.954 / 0.956 | 0.148 | 241 / 240 | 0.925 | 0.853 | 1.5753 |
| 8,000 | 0.953 / 0.955 | 0.176 | 231 / 231 | 0.939 | 0.824 | 1.5508 |
| 9,000 | 0.959 / 0.960 | 0.185 | 230 / 230 | 0.943 | 0.815 | 1.5273 |
| 10,000 | 0.959 / 0.958 | 0.186 | 230 / 232 | 0.946 | 0.814 | 1.5054 |
| 11,000 | 0.959 / 0.959 | 0.245 | 230 / 228 | 0.950 | 0.756 | 1.4889 |
| 12,000 | 0.959 / 0.958 | 0.269 | 231 / 228 | 0.952 | 0.731 | 1.4695 |
| 13,000 | 0.958 / 0.958 | 0.237 | 227 / 226 | 0.955 | 0.764 | 1.4524 |
| 14,000 | 0.953 / 0.955 | 0.270 | 232 / 233 | 0.955 | 0.730 | 1.4409 |
| 15,000 | 0.956 / 0.956 | 0.271 | 229 / 228 | 0.958 | 0.729 | 1.4273 |
| 16,000 | 0.957 / 0.957 | 0.290 | 229 / 228 | 0.959 | 0.710 | 1.4192 |
| 17,000 | 0.954 / 0.953 | 0.296 | 224 / 223 | 0.961 | 0.705 | 1.4140 |
| 17,217 (final) | 0.957 / 0.959 | 0.263 | 222 / 222 | 0.961 | 0.738 | 1.4134 |

**Retrieval is not evidence of understanding.** TF-IDF on these pairs scores 0.979 centered and binary × IDF 0.986, and VC's final 0.957 / 0.959 is below both. This shows sustained discrimination.

**Cross-entropy.** Full evaluation, final checkpoint:

| | tune | val | tune unseen | val unseen |
|---|---|---|---|---|
| E0-paired | 1.3618 | 1.4008 | 1.3755 | 1.4209 |
| λ = 1 | 1.3530 | 1.3917 | 1.3667 | 1.4120 |
| stop-gradient | 1.3605 | 1.3998 | 1.3744 | 1.4201 |
| **VC, w = 0.01** | 1.3674 | 1.4065 | 1.3809 | 1.4265 |

Tune-prefix CE by step (each arm's full-epoch run):

| step | E0-paired | λ = 1 | stop-gradient | VC, w = 0.01 |
|---|---|---|---|---|
| 2,000 | 1.8466 | 1.8503 | 1.8546 | 1.8415 |
| 5,000 | 1.6396 | 1.6352 | 1.6422 | 1.6414 |
| 10,000 | 1.5015 | 1.4921 | 1.4998 | 1.5054 |
| 15,000 | 1.4230 | 1.4141 | 1.4194 | 1.4273 |
| 17,217 | 1.4089 | 1.3990 | 1.4064 | 1.4134 |

**Probes,** layer 4 is the report 008 primary. Gains in nats; `to_end` is R² over position-only (0.4227). "The other 9" are E0-paired, λ = 1 and stop-gradient, seeds 0–2:

| | VC | E0-paired seed 0 | E0-paired mean, sd (3 seeds) | VC − mean | the other 9 full-epoch models |
|---|---|---|---|---|---|
| L4 fut_1 | 2.986 | 3.065 | 3.084, 0.047 | -0.098 | 3.050 to 3.138 |
| L4 fut_4 | 0.624 | 0.673 | 0.687, 0.013 | -0.063 | 0.673 to 0.699 |
| **L4 fut_8** | 0.221 | 0.244 | 0.256, 0.011 | -0.035 | 0.244 to 0.266 |
| L4 fut_16 | 0.068 | 0.074 | 0.078, 0.003 | -0.009 | 0.074 to 0.083 |
| **L4 to_end** | 0.251 | 0.270 | 0.278, 0.007 | -0.027 | 0.267 to 0.288 |
| L4 returns | 0.183 | 0.188 | 0.188, 0.001 | -0.005 | 0.187 to 0.190 |
| L4 ending | 0.024 | 0.033 | 0.032, 0.001 | -0.008 | 0.031 to 0.033 |
| L6 fut_8 | 0.257 | 0.285 | 0.285, 0.001 | -0.029 | 0.280 to 0.288 |
| L6 to_end | 0.186 | 0.202 | 0.213, 0.012 | -0.027 | 0.191 to 0.226 |

Layer-4 name probes are higher (last_name 0.808, next_name 0.842, against E0-paired 0.665 / 0.661 in seed 0 and a range of 0.665–0.836 for the other 9), but report 008 found an untrained network matches those, so they aren't part of the criterion.

**Contrast set at full epoch** (fixed calibration means, same set as before; TF-IDF ties all 26 exact stories):

| full epoch, seed 0 | embedding, exact 26: centered pred / eot | eot groups: right / wrong / split | who / order / outcome (eot, all 30) | mean abs margin (eot) | likelihood, exact 26 | likelihood groups: right / wrong / split |
|---|---|---|---|---|---|---|
| E0-paired | n/a / 0.538 | 1 / 0 / 12 | 0.50 / 0.60 / 0.60 | 0.012 | 0.538 | 4 / 3 / 6 |
| λ = 1 | 0.500 / 0.500 | 0 / 0 / 13 | 0.50 / 0.50 / 0.50 | 0.011 | 0.423 | 2 / 4 / 7 |
| stop-gradient | 0.462 / 0.538 | 2 / 1 / 10 | 0.60 / 0.60 / 0.30 | 0.009 | 0.654 | 4 / 0 / 9 |
| **VC, w = 0.01** | 0.346 / 0.346 | 2 / 6 / 5 | 0.40 / 0.30 / 0.30 | 0.172 | 0.308 | 0 / 5 / 8 |

**Reading.**
- **The anti-collapse effect lasted a full epoch in this seed.** Final retrieval is 0.957 / 0.959, against 0.076 for E0-paired and 0.068 / 0.003 for λ = 1. It drifted down from 0.976 / 0.974 at step 800 and has sat between 0.953 and 0.960 since step 7,000. There is no collapse like stop-gradient's fall to 0.05 at step 5,000 (seed 0). Effective rank stays between 222 and 241 from step 800 on, against 35 for λ = 1 and 2 for stop-gradient at their final checkpoints.
- **Concentration falls as training goes on, rather than rising.** Off-mean share grows from 0.05 at step 2,000 to 0.26 at the end, while the centered matched cosine rises to 0.96. λ = 1 ends at 0.00002. The final values still fit the simplified balance from the pilot, under its assumptions: 0.263 × (1 − 0.9615) = 0.0101, against a JEPA loss of 0.0103. Off-mean share isn't smooth (0.296 at step 17,000, then 0.263 at the final step).
- **CE cost is small but not zero.** Val-unseen CE is 1.4265, which is 0.0056 above seed-0 E0-paired and inside report 008's 0.02 allowance. It's also 0.0017 above the top of E0-paired's three-seed range (1.4122–1.4248), and 0.0146 above seed-0 λ = 1, so VC doesn't keep λ = 1's seed-0 CE advantage. The gap opens during training: VC is ahead of E0-paired by 0.005 at step 2,000 and behind by 0.004 at step 10,000 onward (tune-prefix).
- **The future-token probes are lower, which is the opposite of what the criterion wants.** At layer 4, fut_8 is 0.221 and to_end +0.251, against E0-paired means of 0.256 and +0.278. Every future-token probe in the table, and `to_end`, is below all nine other full-epoch models, at layers 4 and 6. This is one seed against a 3-seed spread (fut_8 sd 0.011), so it can't meet the 3-seed criterion in either direction, but it isn't a null result. The cause is unknown, and this run can't separate the two penalties.
- **The answer to "without harming language modeling" is mixed.** Held-out CE is close to baseline. The probe readout of predictive structure is worse.
- **Contrast set: nothing here supports a structural gain.** On the 26 exact-inventory stories VC is 0.346 on both embedding read-outs and 0.308 on log-likelihood, the lowest accuracy among the seed-0 full-epoch models. Below chance is not established. Sign tests on the reversal groups give 2 right against 6 wrong for embeddings (two-sided p = 0.29) and 0 against 5 for likelihood (p = 0.06), with one seed and a development set.
- **The log-likelihood candidate control remains unsuccessful.** VC doesn't change that.

**After-the-fact description, not a planned test.** VC's embedding margins are much larger on these pairs than the other arms' (mean absolute centered margin 0.172, against 0.009–0.012). Its chosen candidate also changes with the story in 8 of 13 groups (2 right, 6 wrong) against 0–3 of 13 for the others. By recorded story order, VC's embedding is right on 7 of 10 stories whose order matches the summary and 2 of 16 that oppose it, on both raw and centered scores. That's what a preference for the story's surface order would produce, and it's a sharper version of the pattern likelihood showed. So VC's read-outs appear to carry more story-specific information about these sequences than the comparators do, without that information tracking who did what. The two story sets differ in content, the split wasn't specified in advance, and there's one seed.

**What this establishes** (one seed): VC at w = 0.01 keeps both read-outs discriminating and keeps effective rank high through a full epoch of λ = 1 training, where plain λ = 1 loses them. Held-out CE stays within the 0.02 allowance. **What it doesn't establish:**
- that this holds across seeds;
- that the read-outs carry structure beyond word overlap (the contrast set says nothing supports that, and there's still no positive control);
- whether the probe decrease is real across seeds, or which penalty is responsible;
- that VC improves any language-modeling measure.

**Next,** as planned: variance-only against decorrelation-only (with the same final probes, CE and contrast scoring), then replicate the informative conditions. The probe decrease is now a second reason to separate the two penalties.

## Single-penalty volume control: plan (2026-11-10)

**Question:** which penalty keeps the read-outs from collapsing, and which, if either, accounts for the lower future-token probes in the combined run?

**Configuration** (`runs/011/run_vol_split.sh`): the full-epoch combined run with one penalty set to zero. Variance-only is `--vol-var 0.01 --vol-tc 0`, decorrelation-only is `--vol-var 0 --vol-tc 0.01`. Both are fresh runs from step 0 with λ = 1, no stop-gradient and seed 0. The unused penalty is still logged at weight 0. Snapshots, trajectory diagnostics, final probes, full CE and contrast scoring through both interfaces match the combined run.

**Reporting.** As before, the headline is the final checkpoint plus the trajectory, not the best snapshot. These are one seed each, compared with the seed-0 combined run; replication of the informative conditions comes after.

## Single-penalty volume control, seed 0 (2026-11-10): neither penalty alone does what the pair does

**Ran:** `runs/011/run_vol_split.sh` as planned; both runs and all their measurements finished. Results are in `reports/010-data/`, under `vol_var0.01_s0_full` and `vol_tc0.01_s0_full`, with `var` or `tc` in the name of each diagnostic, probe and contrast file. One seed each, weight 0.01 each.

**Final checkpoint** (fixed 1,024 held-out tune pairs; chance 0.001). "Both penalties" is the combined run above:

| final checkpoint | centered top-1, pred | centered top-1, eot | off-mean share, story pred | effective rank, story pred / summary | raw cos, matched / shuffled | training L_var / L_tc | val-unseen CE | tune-prefix CE |
|---|---|---|---|---|---|---|---|---|
| E0-paired | n/a | 0.076 | 0.06226 | 5 / 6 | 0.9656 / 0.9320 | not computed | 1.4209 | 1.4089 |
| λ = 1 | 0.068 | 0.003 | 0.00002 | 35 / 32 | 1.0000 / 1.0000 | not computed | 1.4120 | 1.3990 |
| both penalties | 0.957 | 0.959 | 0.26273 | 222 / 222 | 0.9912 / 0.7381 | 7.32 / 6.42 | 1.4265 | 1.4134 |
| **variance only** | 0.330 | 0.007 | 0.96684 | 1 / 1 | 0.9980 / 0.0568 | 6.09 / 382.96 | 1.4291 | 1.4162 |
| **decorrelation only** | 0.626 | 0.614 | 0.00008 | 306 / 306 | 0.9999 / 0.9999 | 15.41 / 6.15 | 1.4202 | 1.4072 |

**Trajectory** (the same pairs; retrieval is centered top-1, rank is the story pred effective rank):

| step | both: pred / eot, rank | variance only: pred / eot, rank | decorrelation only: pred / eot, rank |
|---|---|---|---|
| 300 | 0.693 / 0.677, 211 | 0.262 / 0.270, 1 | 0.212 / 0.216, 210 |
| 800 | 0.976 / 0.974, 236 | 0.432 / 0.405, 1 | 0.460 / 0.455, 249 |
| 2,000 | 0.975 / 0.972, 234 | 0.510 / 0.520, 1 | 0.496 / 0.493, 274 |
| 3,000 | 0.974 / 0.972, 234 | 0.322 / 0.009, 1 | 0.575 / 0.566, 282 |
| 5,000 | 0.966 / 0.967, 233 | 0.266 / 0.009, 1 | 0.589 / 0.576, 290 |
| 10,000 | 0.959 / 0.958, 230 | 0.301 / 0.006, 1 | 0.578 / 0.587, 300 |
| 15,000 | 0.956 / 0.956, 229 | 0.323 / 0.011, 1 | 0.607 / 0.619, 305 |
| 17,217 (final) | 0.957 / 0.959, 222 | 0.330 / 0.007, 1 | 0.626 / 0.614, 306 |

**Probes** (gains in nats; `to_end` is R² over position-only; layer 4 is primary):

| | E0-paired mean, sd (3 seeds) | the 9 non-VC full-epoch models | both penalties | variance only | decorrelation only |
|---|---|---|---|---|---|
| L4 fut_1 | 3.084, 0.047 | 3.050 to 3.138 | 2.986 | 3.043 | 3.111 |
| L4 fut_4 | 0.687, 0.013 | 0.673 to 0.699 | 0.624 | 0.678 | 0.678 |
| **L4 fut_8** | 0.256, 0.011 | 0.244 to 0.266 | 0.221 | 0.253 | 0.248 |
| L4 fut_16 | 0.078, 0.003 | 0.074 to 0.083 | 0.068 | 0.079 | 0.074 |
| **L4 to_end** | 0.278, 0.007 | 0.267 to 0.288 | 0.251 | 0.272 | 0.259 |
| L6 fut_1 | 3.651, 0.007 | 3.635 to 3.661 | 3.542 | 3.649 | 3.649 |
| L6 fut_4 | 0.725, 0.003 | 0.718 to 0.732 | 0.673 | 0.715 | 0.716 |
| L6 fut_8 | 0.285, 0.001 | 0.280 to 0.288 | 0.257 | 0.281 | 0.284 |
| L6 to_end | 0.213, 0.012 | 0.191 to 0.226 | 0.186 | 0.190 | 0.206 |

**Contrast set at full epoch** (TF-IDF ties all 26 exact stories, as before):

| full epoch, seed 0 | embedding, exact 26: centered pred / eot | eot groups: right / wrong / split | mean abs margin (eot, centered) | eot right on order-matching, opposing stories | likelihood, exact 26 | likelihood groups: right / wrong / split |
|---|---|---|---|---|---|---|
| both penalties | 0.346 / 0.346 | 2 / 6 / 5 | 0.1722 | 7/10, 2/16 | 0.308 | 0 / 5 / 8 |
| **variance only** | 0.423 / 0.500 | 0 / 0 / 13 | 0.0002 | 5/10, 8/16 | 0.538 | 5 / 4 / 4 |
| **decorrelation only** | 0.500 / 0.462 | 2 / 3 / 8 | 0.0282 | 6/10, 6/16 | 0.500 | 3 / 3 / 7 |

**Reading.**
- **Variance only collapses to one dimension.** Final retrieval is 0.330 / 0.007, and effective rank is 1 from step 300 on. Its L_tc is 382.96, against a maximum of 383 (d − 1) if every pair of coordinates is perfectly correlated, so the coordinates move together along essentially one line. Off-mean share is 0.97, so this penalty does what it literally asks: each coordinate has variance. That doesn't prevent dimensional collapse. Its eot retrieval fell from 0.520 at step 2,000 to 0.009 at step 3,000.
- **Decorrelation only keeps the rank but not the scale.** Effective rank is 306, the highest of any arm, and retrieval climbs, with small dips, to 0.626 / 0.614. That beats both final stop-gradient read-outs in seed 0 (0.452 / 0.341), with no collapse at any sampled step. But off-mean share is 0.00008, close to λ = 1's 0.00002, and raw cosine is 0.9999 for matched and shuffled alike.
- **The two together give something neither gives alone.** Only the combined run has both a high off-mean share (0.26) and a high rank (222), and only it reaches retrieval of 0.96. **Corrected after review:** these ablations do test the two-term prediction, preliminarily. Variance alone permits redundant dimensions, and decorrelation alone permits tiny variation around a common mean. That's evidence consistent with the two-term account, at one weight and one seed, and not proof of its generality.
- **The retrieval caveat still applies.** TF-IDF is at 0.979 on these pairs and binary × IDF at 0.986. The comparison above is about geometry and discrimination, not understanding.
- **CE (val-unseen; corrected after review to use the matching baseline).** Every penalty arm includes JEPA, so seed-0 ordinary JEPA (1.4120) is the matching baseline. Against it, decorrelation only is +0.0082, both +0.0146 and variance only +0.0171. Against seed-0 E0-paired (1.4209; three-seed range 1.4122–1.4248), they are −0.0007, +0.0056 and +0.0082. So all three give up ordinary JEPA's seed-0 CE advantage, decorrelation only costs least, and all are inside the 0.02 allowance against E0-paired. The interaction (below) is −0.011, meaning the pair costs less than the two penalties' separate costs added up.
- **Probe decrease, corrected after review.** All four penalty conditions include JEPA, so the baseline is seed-0 ordinary JEPA, and the interaction for each metric is both − variance only − decorrelation only + ordinary JEPA. My earlier comparison of each penalty's drop against the E0-paired mean didn't isolate this.

| | ordinary JEPA | both | variance only | decorrelation only | both − JEPA | variance − JEPA | decorrelation − JEPA | interaction |
|---|---|---|---|---|---|---|---|---|
| L4 fut_1 | 3.077 | 2.986 | 3.043 | 3.111 | -0.091 | -0.034 | +0.033 | -0.091 |
| L4 fut_4 | 0.676 | 0.624 | 0.678 | 0.678 | -0.053 | +0.001 | +0.001 | -0.055 |
| **L4 fut_8** | 0.250 | 0.221 | 0.253 | 0.248 | -0.029 | +0.004 | -0.001 | -0.031 |
| L4 fut_16 | 0.075 | 0.068 | 0.079 | 0.074 | -0.006 | +0.004 | -0.000 | -0.010 |
| **L4 to_end** | 0.275 | 0.251 | 0.272 | 0.259 | -0.024 | -0.003 | -0.016 | -0.006 |
| L6 fut_1 | 3.661 | 3.542 | 3.649 | 3.649 | -0.119 | -0.012 | -0.012 | -0.094 |
| L6 fut_4 | 0.720 | 0.673 | 0.715 | 0.716 | -0.046 | -0.005 | -0.004 | -0.038 |
| L6 fut_8 | 0.284 | 0.257 | 0.281 | 0.284 | -0.027 | -0.003 | -0.000 | -0.024 |
| L6 to_end | 0.196 | 0.186 | 0.190 | 0.206 | -0.010 | -0.006 | +0.010 | -0.014 |

  At fut_1 through fut_16, neither penalty moves layer 4 much on its own, except variance only at fut_1 (−0.034) and decorrelation only at fut_1 (+0.033), while the pair is lower, so the decrease is interaction-like there (L4 fut_8 interaction −0.031). `to_end` differs: at layer 4, most of the pair's −0.024 is already present with decorrelation only (−0.016), and the interaction is −0.006. So "neither penalty alone" holds for the future-token probes but not for layer-4 `to_end`. An interaction sums the noise of four runs: with a single-run fut_8 sd of 0.011 (E0-paired seeds), its sd is about 0.022, so −0.031 is about 1.4 sd. One seed doesn't establish it.
- **Contrast set: no arm is above chance.** Embedding accuracy on the 26 exact-inventory stories is 0.423 / 0.500 (variance) and 0.500 / 0.462 (decorrelation), against 0.346 / 0.346 (both). Likelihood is 0.538 and 0.500, against 0.308. The likelihood control still hasn't succeeded. The large margins and the surface-order pattern (after the fact, as before) show up only for the pair: mean absolute margin is 0.172, against 0.0002 and 0.028, and on the eot read-out neither single penalty shows the 7/10 against 2/16 split.

**What this establishes** (one seed, one weight): variance alone doesn't prevent dimensional collapse here, decorrelation alone doesn't prevent concentration, and only the pair avoids both at w = 0.01 while also giving high retrieval. **What it doesn't:**
- that any of these results hold across seeds or weights;
- that the probe interaction is real, since it rests on one seed per condition;
- anything about structure beyond word overlap.

**Gradient norms** (from the per-50-step training logs; the norm is the pre-clip value, clip at 1.0). This is sampled, not a per-step count. Median is 0.41–0.43 in all five runs (E0-paired, ordinary JEPA, both, variance only, decorrelation only). The norm exceeded 1.0 in at most 2 of 344 sampled steps, all within the first 2,000, so in seed 0 the penalties don't appear to work through gradient clipping.

**Next.** Replicate the pair and decorrelation only. Variance only isn't needed for choosing a method, but it's one dramatic seed, so it would need replicating too if the claim becomes that both components are necessary.

## Volume-control replication, seeds 1 and 2: plan (2026-11-10)

**Question:** does the pair's extra retrieval come with a reproducible probe cost, and is decorrelation only the better compromise?

**Configuration** (`runs/011/run_vol_replicate.sh`): both penalties and decorrelation only, weight 0.01, on seeds 1 and 2. Everything else matches the seed-0 runs. Comparators are the matching-seed E0-paired and ordinary-JEPA runs already saved.

**Reported, in this order:**
1. Final CE and the layer-4 fut_8 and to_end probes, including the interaction against ordinary JEPA where variance only exists (seed 0).
2. Final retrieval and its trajectory.
3. Off-mean share and effective rank, kept separate.
4. Gradient norms from the logs (sampled every 50 steps, with no per-step clipping count).

Variance only isn't run on these seeds, so the interaction stays a seed-0 quantity unless it's replicated later.

## Volume-control replication, seeds 1 and 2 (2026-11-10): the pair's probe cost reproduces; decorrelation only keeps fut_8 but not to_end

**Ran:** `runs/011/run_vol_replicate.sh` as planned; all four runs and their measurements finished. Results are in `reports/010-data/` (`vol_w0.01_s{1,2}_full`, `vol_tc0.01_s{1,2}_full`, with the matching diagnostic, probe and contrast files). Seed 0 is the runs above. "±" is the standard error over the three seed-matched differences (2 degrees of freedom), and "(mixed)" marks a difference whose sign isn't the same in all three seeds.

**1. Final CE and probes** (val-unseen CE; probe gains in nats; `to_end` is R² over position-only):

| seed | arm | val-unseen CE | **L4 fut_8** | **L4 to_end** | L4 fut_4 | L6 fut_8 |
|---|---|---|---|---|---|---|
| 0 | E0-paired | 1.4209 | 0.244 | +0.270 | 0.673 | 0.285 |
| 0 | ordinary JEPA | 1.4120 | 0.250 | +0.275 | 0.676 | 0.284 |
| 0 | both penalties | 1.4265 | 0.221 | +0.251 | 0.624 | 0.257 |
| 0 | decorrelation only | 1.4202 | 0.248 | +0.259 | 0.678 | 0.284 |
| 1 | E0-paired | 1.4122 | 0.262 | +0.279 | 0.697 | 0.286 |
| 1 | ordinary JEPA | 1.4163 | 0.260 | +0.280 | 0.692 | 0.285 |
| 1 | both penalties | 1.4287 | 0.227 | +0.249 | 0.625 | 0.263 |
| 1 | decorrelation only | 1.4269 | 0.265 | +0.254 | 0.691 | 0.284 |
| 2 | E0-paired | 1.4248 | 0.262 | +0.283 | 0.691 | 0.286 |
| 2 | ordinary JEPA | 1.4155 | 0.266 | +0.277 | 0.699 | 0.280 |
| 2 | both penalties | 1.4251 | 0.246 | +0.259 | 0.657 | 0.263 |
| 2 | decorrelation only | 1.4213 | 0.261 | +0.266 | 0.696 | 0.286 |

| difference, seed-matched | val-unseen CE | **L4 fut_8** | **L4 to_end** | L4 fut_4 | L6 fut_8 | centered top-1, pred | centered top-1, eot |
|---|---|---|---|---|---|---|---|
| both − ordinary JEPA | +0.0122 ± 0.0015 | -0.027 ± 0.004 | -0.024 ± 0.004 | -0.054 ± 0.008 | -0.022 ± 0.003 | +0.892 ± 0.014 | +0.905 ± 0.032 |
| decorrelation − ordinary JEPA | +0.0082 ± 0.0014 | -0.000 ± 0.003 (mixed) | -0.017 ± 0.004 | -0.001 ± 0.001 (mixed) | +0.002 ± 0.002 (mixed) | +0.571 ± 0.028 | +0.630 ± 0.014 |
| both − decorrelation | +0.0040 ± 0.0013 | -0.027 ± 0.007 | -0.007 ± 0.001 | -0.053 ± 0.008 | -0.024 ± 0.002 | +0.321 ± 0.014 | +0.276 ± 0.046 |
| both − E0-paired | +0.0075 ± 0.0048 | -0.025 ± 0.005 | -0.025 ± 0.003 | -0.051 ± 0.011 | -0.025 ± 0.002 | +0.853 ± 0.014 | +0.796 ± 0.048 |
| decorrelation − E0-paired | +0.0035 ± 0.0057 (mixed) | +0.002 ± 0.002 (mixed) | -0.018 ± 0.004 | +0.002 ± 0.004 (mixed) | -0.001 ± 0.001 (mixed) | +0.532 ± 0.015 | +0.520 ± 0.013 |

**2. Retrieval trajectory** (fixed 1,024 held-out tune pairs, centered top-1, pred / eot):

| step | both, s0 | both, s1 | both, s2 | decorrelation, s0 | decorrelation, s1 | decorrelation, s2 |
|---|---|---|---|---|---|---|
| 300 | 0.69 / 0.68 | 0.68 / 0.68 | 0.70 / 0.69 | 0.21 / 0.22 | 0.27 / 0.29 | 0.29 / 0.28 |
| 800 | 0.98 / 0.97 | 0.96 / 0.96 | 0.96 / 0.96 | 0.46 / 0.46 | 0.41 / 0.40 | 0.42 / 0.40 |
| 2,000 | 0.97 / 0.97 | 0.98 / 0.97 | 0.97 / 0.97 | 0.50 / 0.49 | 0.54 / 0.54 | 0.50 / 0.50 |
| 5,000 | 0.97 / 0.97 | 0.96 / 0.96 | 0.96 / 0.93 | 0.59 / 0.58 | 0.57 / 0.56 | 0.52 / 0.52 |
| 10,000 | 0.96 / 0.96 | 0.95 / 0.90 | 0.95 / 0.92 | 0.58 / 0.59 | 0.61 / 0.62 | 0.58 / 0.57 |
| 15,000 | 0.96 / 0.96 | 0.95 / 0.84 | 0.96 / 0.92 | 0.61 / 0.62 | 0.67 / 0.66 | 0.63 / 0.63 |
| 17,217 (final) | 0.96 / 0.96 | 0.96 / 0.85 | 0.96 / 0.92 | 0.63 / 0.61 | 0.67 / 0.66 | 0.62 / 0.62 |

**3. Geometry and 4. gradient norms at the final checkpoint** (gradient norms are the pre-clip values from the per-50-step log lines, with clipping at 1.0; there's no per-step count):

| seed | arm | centered top-1, pred / eot | off-mean share, story pred | effective rank, story pred / summary | gnorm median, max; samples > 1.0 (of 344) | `train_s` |
|---|---|---|---|---|---|---|
| 0 | E0-paired | n/a / 0.076 | 0.06226 | 5 / 6 | 0.41, 1.16; 2 | 1421 |
| 0 | ordinary JEPA | 0.068 / 0.003 | 0.00002 | 35 / 32 | 0.41, 0.98; 0 | 2890 |
| 0 | both penalties | 0.957 / 0.959 | 0.26273 | 222 / 222 | 0.43, 1.08; 2 | 2930 |
| 0 | decorrelation only | 0.626 / 0.614 | 0.00008 | 306 / 306 | 0.42, 1.04; 2 | 2971 |
| 1 | E0-paired | n/a / 0.135 | 0.06986 | 4 / 5 | 0.41, 0.80; 0 | 1413 |
| 1 | ordinary JEPA | 0.040 / 0.006 | 0.00002 | 30 / 21 | 0.41, 0.93; 0 | 2882 |
| 1 | both penalties | 0.958 / 0.852 | 0.28554 | 221 / 220 | 0.43, 1.27; 1 | 3010 |
| 1 | decorrelation only | 0.665 / 0.662 | 0.00013 | 306 / 307 | 0.43, 1.08; 1 | 3146 |
| 2 | E0-paired | n/a / 0.128 | 0.06620 | 4 / 4 | 0.42, 1.01; 1 | 1404 |
| 2 | ordinary JEPA | 0.092 / 0.002 | 0.00002 | 31 / 28 | 0.42, 1.07; 1 | 2882 |
| 2 | both penalties | 0.961 / 0.916 | 0.27657 | 232 / 233 | 0.43, 1.25; 1 | 3042 |
| 2 | decorrelation only | 0.621 / 0.623 | 0.00015 | 305 / 306 | 0.42, 1.04; 2 | 2978 |

**Contrast set** (TF-IDF ties all 26 exact stories in every seed):

| seed | arm | embedding, exact 26: centered pred / eot | eot groups: right / wrong / split | likelihood, exact 26 | likelihood groups |
|---|---|---|---|---|---|
| 0 | both penalties | 0.346 / 0.346 | 2 / 6 / 5 | 0.308 | 0 / 5 / 8 |
| 0 | decorrelation only | 0.500 / 0.462 | 2 / 3 / 8 | 0.500 | 3 / 3 / 7 |
| 1 | both penalties | 0.385 / 0.423 | 3 / 5 / 5 | 0.385 | 2 / 5 / 6 |
| 1 | decorrelation only | 0.423 / 0.538 | 3 / 2 / 8 | 0.423 | 2 / 4 / 7 |
| 2 | both penalties | 0.500 / 0.423 | 3 / 5 / 5 | 0.500 | 2 / 2 / 9 |
| 2 | decorrelation only | 0.538 / 0.538 | 2 / 1 / 10 | 0.538 | 4 / 3 / 6 |

**Reading.**
- **The pair's extra retrieval comes with a reproducible probe cost.** Against matching-seed ordinary JEPA, layer-4 fut_8 is −0.027 ± 0.004 and to_end −0.024 ± 0.004, both negative in every seed. Layer-4 fut_4 (−0.054) and layer-6 fut_8 (−0.022) go the same way. Against E0-paired, fut_8 is −0.025 and to_end −0.025, the wrong direction for the report 008 criterion.
- **Decorrelation only keeps fut_8 but not to_end.** Against ordinary JEPA, fut_8 is −0.000 ± 0.003 (mixed sign), fut_4 and layer-6 fut_8 are unchanged, but layer-4 to_end is −0.017 ± 0.004 and negative in every seed. So most of the pair's to_end cost is already present with decorrelation only, while its future-token cost isn't, as seed 0 suggested. Against E0-paired, decorrelation only is +0.002 on fut_8 (not resolved) and −0.018 on to_end. Neither arm meets the criterion.
- **CE.** Against ordinary JEPA, the pair costs +0.012 ± 0.0015 and decorrelation only +0.008 ± 0.0014, both in every seed. The pair costs 0.004 ± 0.001 more than decorrelation only. Against E0-paired, the differences are +0.008 and +0.004, with mixed signs for decorrelation only; seed 1's E0-paired is the lowest of the three. Every run is inside the 0.02 allowance.
- **Retrieval.** The pair's pred read-out ends at 0.957–0.961 in every seed. Its eot (no-`[PRED]`) read-out doesn't hold as well in the new seeds: 0.959, 0.852 and 0.916 at the end, after 0.97 in all three seeds at step 2,000. Seed 0's stable eot read-out was the best case. Decorrelation only climbs in every seed, to 0.62–0.67 on both read-outs. Lexical retrieval on the same pairs is 0.98–0.99, so this is discrimination, not understanding.
- **Geometry reproduces exactly.** The pair: off-mean share 0.26–0.29, effective rank 221–232. Decorrelation only: off-mean share 0.0001–0.0002, effective rank 305–306. Ordinary JEPA: 0.00002 or less, rank 30–35.
- **Gradient norms don't separate the arms.** Medians are 0.41–0.43 in every run, and at most 2 of 344 sampled steps exceed the clip in any run, including the E0-paired and ordinary JEPA runs. Clipping doesn't look like part of the explanation, within what sampling can show.
- **Contrast set: no arm or seed is above chance.** Embedding accuracy is 0.35–0.54, and likelihood 0.31–0.54. Description only: the pair's eot read-out has more groups both wrong than both right in all three seeds (6 against 2, 5 against 3, 5 against 3). These are the same 13 groups each time, so the seeds aren't independent evidence.

**The decision this replication was for.**
- **Does the pair's extra retrieval come with a reproducible probe cost?** Yes: about −0.027 on fut_8 and −0.024 on to_end against ordinary JEPA, in all three seeds, plus 0.004 more CE than decorrelation only.
- **Is decorrelation only the better compromise?** It gives up about a third of the pair's retrieval (0.62–0.67 against 0.85–0.96) and doesn't fix concentration. In exchange, it keeps the future-token probes at the ordinary-JEPA level and costs less CE. It still loses to_end, so it's a better compromise but not free.
- **Neither arm improves the representation by report 008's criterion.** Both reduce to_end, and the pair also reduces the future-token probes.

**What's still open:** whether these trade-offs move with the weight (only 0.01 was run); whether variance only's collapse replicates (needed if the claim is that both components are necessary); and what the retained discrimination encodes beyond word overlap, since no positive control exists on the contrast set.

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
