# nano_jepa_gpt

**Can a nanoGPT-sized language model be built from data statistics instead of trained by backprop?**

This project tries to *compile* a small transformer (d_model = 256, 4 layers) layer by layer, using only closed-form linear algebra: eigendecomposition, CCA/SVD, explicit EM, and ridge regression. It then asks two questions:

1. How good is the compiled model with **zero** gradient steps?
2. As an initialization, does it make ordinary SGD converge faster than random init, once the compile cost is counted?

Two lines of theory meet here:

| Source | What it actually gives us |
|---|---|
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302)) | **The target coordinate system.** Under a spectral JEPA (squared-error prediction + whitening), the optimal k-dim embedding is Φ(z) = (v₁(z),…,v_k(z)) / √p(z). Here vᵢ are the top non-trivial eigenvectors of K = D^{-1/2} Π D^{-1/2}, and Π is the positive-pair distribution over world states (Prop. 1). The trivial eigenvector v₀ = D^{1/2}𝟙 is excluded. *Good views* are independent observations of one world state, such as two captions of one image. Next-token prediction is a *bad-view* JEPA: its positives are a prefix and its continuation in one document. |
| Oursland, *Interpreting Neural Networks through Mahalanobis Distance* ([arXiv:2410.19352](https://arxiv.org/abs/2410.19352)) | **What a linear layer + activation means.** A linear unit with \|·\| activation can be read as a 1-D Mahalanobis distance to a prototype: W = Λ^{-1/2}Vᵀ, b = −Λ^{-1/2}Vᵀμ. |
| Oursland, *Neural Networks Learn Distance Metrics* ([arXiv:2502.02103](https://arxiv.org/abs/2502.02103)) | Empirical support for distance-based (low = close) representations, and **OffsetL2**, a layer built directly from the Mahalanobis equation. |
| Oursland, *Gradient Descent as Implicit EM in Distance-Based Neural Models* ([arXiv:2512.24780](https://arxiv.org/abs/2512.24780)) | **Why softmax over distances is EM.** For any log-sum-exp objective over distances, ∂L/∂d_j = −r_j, the posterior responsibility. Attention is the query-conditioned case, and cross-entropy is the label-clamped case. |
| Oursland, *Deriving Decoder-Free Sparse Autoencoders from First Principles* ([arXiv:2601.06478](https://arxiv.org/abs/2601.06478)) | **Why LSE models collapse, and how to stop it.** LSE alone collapses, just as a GMM would without its log-determinant term. InfoMax-style variance and decorrelation terms provide the missing volume control. |

The bet: the JEPA theory says *where* the representation should live. The distance/EM theory says *what each weight inside a layer means statistically*. Together they could give a recipe for setting every weight without SGD.

### What the theory does *not* yet license

These are hypotheses for this repo to test. They are not consequences of the papers:

- **"Replace gradient descent with explicit EM."** 2512.24780 shows that gradient descent *performs* implicit EM on LSE objectives. It does not show that greedy, layer-wise explicit EM reaches a solution as good as end-to-end training. Whether it does is experiment E1.
- **"Token embeddings are Platonic."** Theorem 1 of 2610.39302 is about embeddings of *world states* learned from good views. A token co-occurrence graph built inside single sentences is exactly the bad-view kernel the paper criticizes. A good-view kernel needs genuinely multi-view data (Flickr30k / COCO, 5 captions per image), and even then a token-level graph is our extrapolation.
- **"A variance clamp is the volume control of 2601.06478."** A variance floor is a crude stand-in. The paper's mechanism is a variance + decorrelation (InfoMax) term, and in a proper Gaussian likelihood the log-det term does that job.

---

## The four-stage compiler

### Stage 1: token embeddings from a spectral graph

- Build a sparse token-pair matrix A and normalize: K = D^{-1/2} A D^{-1/2}.
- **Good-view kernel (main):** on Flickr30k/COCO, A[u,v] = Σ_scenes Σ_{i≠j} count_u(caption_i)·count_v(caption_j). Tokens are linked when they appear in *different* captions of the *same* image.
- **Bad-view kernel (control):** within-window co-occurrence in single documents (TinyStories). This is classic spectral/LSA word embedding, the thing the good-view kernel should beat.
- Take the top d_model + 1 eigenvectors (`torch.linalg.eigh` for vocab ≲ 10k, `scipy.sparse.linalg.eigsh` / `torch.lobpcg` above that). **Drop the trivial one.** Scale each row by 1/√p(token) per Prop. 1 and verify the claimed whitening numerically. Do **not** row-normalize: that destroys both the eigen-structure and the whitening.

### Stage 2: attention as a conditional mixture

Attention weights are query-conditioned responsibilities r_{t,j} = softmax_j(−‖q_t − k_j‖²) (2512.24780). To set W_Q, W_K without SGD:

- Collect (query-side state, key-side state) pairs, compute **actual CCA**, and set W_Q = Σ_XX^{-1/2} U_k and W_K = Σ_YY^{-1/2} V_k. The distance is then measured in the whitened shared subspace.
- The pairing defines the head. Pairing x_t with x_{t−1} can only produce a previous-token head. To get useful heads, also pair x_t with past states x_j that *predict the target* y_t (for example, weighted by how much x_j reduces ridge error on y_t). Split the top canonical directions across heads.
- W_V / W_O: fit by ridge regression from attended values to the target residual, not the identity.
- Use the same normalization in fit and forward (RMSNorm before each sublayer), or activations drift layer to layer.

### Stage 3: MLP as Mahalanobis mixture prototypes

The K = 4·d_model hidden units are read as prototypes.

- Run explicit EM (diagonal Gaussians, mini-batched, K-means++ init) on the activations entering the MLP.
- **The forward pass must compute the same quantity as the E-step.** Diagonal Gaussian log-likelihoods, *including the log-det term*, are linear in [z, z²]. So they can be written exactly into a Linear layer on squared + raw features, or into an OffsetL2 layer. The alternative is the \|Wz + b\| 1-D distance of 2410.19352, but then EM must fit 1-D projections, not full Gaussians. Pick one model and use it in both places.
- Volume control: variance + decorrelation terms per 2601.06478, plus monitoring of dead prototypes.
- W_out: ridge regression from responsibilities H to the target residual: W_out = (HᵀH + λI)^{-1} HᵀY.

### Stage 4: the output head

Regressing to the *next token's embedding* and decoding by nearest neighbor predicts the conditional *mean* of the possible next tokens. For branching text that mean is often no real token (the centroid problem; see *The JEPA Paradox in Language*, [arXiv:2607.23531](https://arxiv.org/abs/2607.23531)). Instead:

- Fit `lm_head` against the next-token **identity**: ridge to one-hot targets as a closed-form start, then optionally a few L-BFGS steps of softmax regression on the head alone, which is convex.
- The next-embedding (JEPA) target stays as an auxiliary signal for the internal layers. It is not the decoder.

---

## Recipe prototype: what happened when we ran it

The recipe arrived with a ~200-line prototype ([`reference/recipe_prototype.py`](reference/recipe_prototype.py), kept for the record). Run on its built-in 6-sentence demo corpus:

- **It crashes as written.** The demo sentences have 11 and 12 words, so `torch.tensor` fails on ragged lists. `--patch` truncates them to equal length.
- **Latent MSE is not monotonic:** 0.73 → 0.38 → 0.42 → 0.48 → 0.65 over layers 0–4. Only layer 1 helps.
- **Embeddings are not whitened:** the covariance diagonal is ≈0.30 and the trivial eigenvector is kept. The cause is the row-normalization above.
- **47% train next-token accuracy** on a corpus of 6 distinct sentences it was fit on. Generation loops ("the black dog dog mat mat mat mat").
- **The MLP forward pass and the E-step compute different things.** The E-step uses full diagonal Mahalanobis distance. The forward uses \|w·(z−μ)\| along one direction per prototype, with an unrelated temperature.
- **"CCA" is an unwhitened cross-covariance SVD** between x_t and x_{t−1}, and W_V = I.

None of this refutes the idea. It means the prototype doesn't test it yet. The design above fixes each point.

### Second revision ([`reference/recipe_v2.py`](reference/recipe_v2.py))

The revised code doesn't parse as received (a stray indent on one line). It also came with no runner, so we wrote one with diagnostics. Same 6-sentence corpus, truncated to 11 tokens with the vocab built afterward; 3 seeds; all numbers are on the **training set**.

| Claim | Result |
|---|---|
| Exact spectral whitening | ✅ ‖E_p[eeᵀ] − I‖ ≈ 1e-6 (p-weighted). Fragile: a token with no cross-view pairs gets p ≈ 0, so 1/√p blows its row up to norm ≈17, and the global `/std` then shrinks every other row toward 0. |
| Monotone layer-wise MSE | ✅ 1.14 → 0.21 → 0.14 → 0.11 → 0.10. Ridge onto the residual, with 0 in the feasible set, guarantees this, but only on the fit set. |
| Attention over all causal lags | ❌ Attention entropy equals the uniform-causal entropy to 3 decimals: **every head is a prefix mean.** The whitening divides by raw singular values (∝ √N), so ‖q‖ ≈ 0.08 and all distances are ≈ 0. With `--unit-whiten` attention sharpens (entropy 1.51 → 0.83), but accuracy doesn't improve. The CCA pairing (x_t vs. the causal mean of the context) isn't tied to what predicts y_t. |
| EM ≡ forward | ✅ Same function in both, with prototypes active. "Exact GMM" is overstated: no mixing weights π_k, an extra 1/√d temperature, and `log_var` clamped in one place but not the other. |
| It works | ❌ Final next-token accuracy: NN decode 0.65–0.72, ridge→one-hot 0.60–0.68. Memorizers on the **same data**: bigram 0.73, trigram 0.93; ridge on raw [token one-hot, position one-hot] 0.82. The compiled stack does worse than a bigram table. |

Other issues that matter before scaling up:
- The M-step builds an (N, K, D) tensor: at N = 16k tokens, K = 1024, D = 256 that's ~17 GB. Use E[z²] − μ² instead.
- The cross-view graph links tokens at matching *relative positions*, which assumes captions are word-aligned ("the black dog chased" ↔ "a dark hound ran after"). Bag-of-words cross-caption co-occurrence is the principled kernel.
- With disconnected view components, λ = 1 has multiplicity > 1 (5 here), so "drop index 0" drops one arbitrary component indicator rather than *the* trivial vector.

Worth keeping from that round: ridge onto the residual for every sublayer, the p-weighted 1/√p whitening, the log-det term in the responsibilities, and a spectral-density readout P(y|x) ∝ p(y)(1 + Σ_k σ_k f_k(x) g_k(y)) (HaoChen et al.) to try alongside ridge→one-hot.

---

## Experiments

All comparisons use held-out data and report **validation cross-entropy**. Latent MSE on the fit set is a diagnostic only.

| ID | Question | Setup |
|---|---|---|
| E0 | Baseline | nanoGPT, d=256, 4 layers, random init, AdamW, on TinyStories and on Flickr30k captions. Val CE vs. steps and vs. wall-clock. |
| E1 | Compiled, zero backprop | Val CE of the compiled model. A per-layer linear-probe CE shows whether each compiled layer adds information. |
| E2 | Compile → fine-tune | Steps and FLOPs to reach E0's final val CE. **Compile time is counted in the budget.** |
| E3 | Which stage carries it | Ablate each stage back to random init. Compare good-view vs. bad-view embedding kernels. |
| E4 | JEPA auxiliary | During fine-tuning, add a next-embedding latent loss with SIGReg ([LeJEPA](https://arxiv.org/abs/2511.08544)) vs. CE only. |
| E5 | (stretch) Platonic alignment | Mutual-kNN alignment of caption embeddings with a frozen image encoder, as in 2610.39302. |

Diagnostics logged everywhere: effective rank of each layer's activations, prototype usage entropy and dead-prototype count, attention entropy per head, and embedding covariance spectrum.

## Planned layout

```
data.py          # TinyStories / Flickr30k loading + tokenizer (HF datasets)
spectral.py      # Stage 1: good-view / bad-view kernels, eigendecomposition
model.py         # nanoGPT-style model with distance attention + Mahalanobis MLP
compile.py       # Stages 2–4: layer-wise statistical fitting
train.py         # SGD baseline and fine-tuning (E0, E2, E4)
eval.py          # val CE, probes, diagnostics
reference/       # the original recipe prototype, unmodified except --patch
```

## Status

Pre-code. The design is written; the prototype has been evaluated and found broken in the ways listed above. Next step: `data.py` + `spectral.py` + the E0 baseline, so every later number has something honest to compare against.
