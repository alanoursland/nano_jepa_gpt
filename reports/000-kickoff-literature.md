# 000 — Project kickoff and literature review

- **Date:** 2026-11-06
- **Commit:** none (no code)

## Question

Can a nanoGPT-sized language model be (a) trained with a JEPA-style latent-prediction objective, and (b) *compiled* layer by layer from data statistics instead of trained end to end by SGD?

## Prior work reviewed

| Work | Relevance |
|---|---|
| LLM-JEPA, Huang, LeCun & Balestriero ([arXiv:2509.14252](https://arxiv.org/abs/2509.14252), ICLR 2026) | Next-token CE + λ·cosine loss between the last-token embeddings of two views. The predictor shares the LM's weights through appended `[PRED]` tokens. Roughly 2× training cost, reduced by "loss dropout". CE weight 0 breaks generation, so the JEPA term acts as a regularizer. Needs naturally multi-view data. Pretraining results are preliminary. |
| LeJEPA / SIGReg, Balestriero & LeCun ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) | Anti-collapse by matching random 1-D projections to N(0,1) with an Epps–Pulley statistic. λ ≈ 0.05; batch ≥ 128. No EMA or stop-gradient. Silent on per-token vs. pooled use. |
| Platonic Representation via JEPAs, Balestriero & LeCun ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302)) | Spectral JEPA optimum Φ(z) = (v₁…v_k)(z)/√p(z), from the top non-trivial eigenvectors of D^{-1/2}ΠD^{-1/2}. Good views (several captions of one image) vs. bad views (same document, as in next-token prediction). Flickr30k as the good-view dataset. |
| NextLat ([arXiv:2511.05963](https://arxiv.org/abs/2511.05963)) | CE + smooth-L1 from an MLP dynamics model to a stop-gradient h_{t+1}, plus a KL term through a frozen head. 57M GPT. More compact latents; large gains on planning tasks. |
| Semformer (EMNLP 2024), Future Summary Prediction | Auxiliary regression of planning-token states onto future latents; 125M models from scratch on OpenWebText. |
| The JEPA Paradox in Language ([arXiv:2607.23531](https://arxiv.org/abs/2607.23531)) | Squared-error latent prediction collapses toward the centroid when text continuations branch. Early warning signs: target variance rises, then effective rank drops. |
| Oursland: [2410.19352](https://arxiv.org/abs/2410.19352), [2502.02103](https://arxiv.org/abs/2502.02103), [2512.24780](https://arxiv.org/abs/2512.24780), [2601.06478](https://arxiv.org/abs/2601.06478) | Linear + \|·\| as Mahalanobis distance; OffsetL2; ∂L/∂d_j = −r_j (gradient descent as implicit EM; attention as query-conditioned responsibilities); decoder-free LSE needs variance and decorrelation volume control. |
| modded-nanogpt | Modern baseline techniques (RoPE, QK-norm, ReLU², Muon). A JEPA gain is only credible against a tuned, compute-matched baseline. |

All arXiv IDs were checked against arxiv.org on this date.

## Decisions

- Score everything on held-out cross-entropy against a compute-matched SGD baseline.
- Treat "explicit EM can replace SGD" and "token embeddings are Platonic" as hypotheses, not consequences of the papers (see the main README).
