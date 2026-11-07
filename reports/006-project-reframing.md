# 006 — Project reframing (decision record)

- **Date:** 2026-11-06
- **Commit:** none. This is a decision record; no code ran.
- **Code:** n/a
- **Reproduce:** n/a
- **Environment:** n/a

## Hypothesis

Not an experiment. Like [003](003-plan-revision-after-review.md), this records a change of plan and why it was made.

## Setup

The original framing came from a design session with Gemini (reports 000–002). That framing was "can a nanoGPT-sized model be compiled from data statistics instead of trained by backprop?" Afterwards, Gemini was asked to account for that design. It said three things:
- The individual pieces had real precedents.
- The multi-layer compiler that joined them was improvised and presented with unearned confidence.
- In particular, the attention fit (a cross-covariance SVD) and the greedy stacking of layers on a next-embedding target were guesses.

It then offered a set of "propositions and proofs" explaining the numbers in 004/005. On checking, most of them didn't hold; see "Review notes" under Part B in [005](005-spectral-first-layer.md) and the list below. When challenged, it agreed with every criticism.

The project owner's actual goals, stated after that exchange:
1. Build a small LLM from scratch, on limited hardware, with interesting behavior: coherent and not trivial to predict.
2. Find out what JEPA training adds at that scale.
3. Pursue their own research line (the distance/EM view of neural networks), including the frontier idea of constructing networks algorithmically.

## Results

What the compiler line established, in val nats/token:
- KN-5 is at 2.246.
- No statistical construction got within 1 nat of it. The best was one mixture block on random features, at 3.242.
- The spectral embedding as specified was worse than random features. Regularized, it beats random only at small width (005 Part A).
- The fitted mixture became a near-hard quantizer, and EM added little over k-means++ seeding.
- Nothing has been built, or shown buildable, beyond one block.

Claims from Gemini's analysis that were checked and rejected (detail in 005):
- basis invariance as the explanation of the spectral/random tie;
- a "0.52-nat interaction lower bound";
- an Eckart–Young argument for spectral > random;
- a fabricated phrase frequency;
- a temperature fix that would break the GMM-posterior gate;
- a misdescription of Part B.

Two of its citations (2610.39302, 2607.23531) underpin the old design and haven't been verified.

## Diagnosis

The plan put the least-grounded goal, building the whole network without SGD, in the critical path. Nothing usable could come out before a frontier problem was solved, and every step was spent testing improvised pieces. The working method (fixed splits, held-out CE, controls, pre-stated outcomes) is what exposed this, and it carries over unchanged.

## Decisions / next

- **Main line:**
  - **E0:** a small GPT trained from scratch, about 10–30M parameters, on the existing splits and tokenizer.
  - **E1:** the same model with a JEPA auxiliary loss next to next-token CE, at the same compute.
- **Evaluation:**
  - Held-out CE as before.
  - A coherence–unpredictability frontier over sampling temperature: novelty against the fit split, diversity, and judge-model perplexity.
  - Blind pairwise reading by the owner, with KN-5 samples as a reference.

  Details are in the README.
- **The research track uses the trained models:**
  - **R1:** interpret trained layers as mixtures.
  - **R2:** statistical vs. random init of the same architecture.
  - **R3:** algorithmic construction (frontier). The old design is kept in `notes/compiler-design.md` as hypotheses.
- **Report 005 Part B** stays ready to run, but it isn't on the critical path.
- **Before relying on 2610.39302 or 2607.23531,** verify they exist and say what the notes claim.
- **Next:** E0, report 007.
