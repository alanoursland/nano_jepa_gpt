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

The bet: the JEPA theory says *where* the representation should live. The distance/EM theory says *what each weight inside a layer means statistically*. Together they *motivate an experiment*: setting every weight without SGD. They don't establish that independently fitted layers compose into useful deep computation; that is what we are testing.

### What the theory does *not* yet license

These are hypotheses for this repo to test. They are not consequences of the papers:

- **"Replace gradient descent with explicit EM."** 2512.24780 shows that gradient descent *performs* implicit EM on LSE objectives. It does not show that greedy, layer-wise explicit EM reaches a solution as good as end-to-end training. Whether it does is experiment E1.
- **"Token embeddings are Platonic."** Theorem 1 of 2610.39302 is about embeddings of *world states* learned from good views. A token co-occurrence graph built inside single sentences is a same-document kernel, the kind the paper calls bad views. We haven't derived that it is *the* paper's next-token kernel. A good-view kernel needs genuinely multi-view data (Flickr30k / COCO, 5 captions per image), and even then a token-level graph is our extrapolation.
- **"A variance clamp is the volume control of 2601.06478."** A variance floor is a crude stand-in. The paper's mechanism is a variance + decorrelation (InfoMax) term. Three separate things are needed:
  - the log-det term, which makes Gaussian density comparisons correct but does **not** prevent singular covariances or redundant components;
  - a variance constraint or prior, against singularities;
  - decorrelation, against redundancy.

---

## The four-stage compiler

### Stage 1: token embeddings from a spectral graph

- Build a sparse token-pair matrix A and normalize: K = D^{-1/2} A D^{-1/2}.
- **Good-view kernel (main):** on Flickr30k/COCO, A[u,v] = Σ_scenes Σ_{i≠j} count_u(caption_i)·count_v(caption_j). Tokens are linked when they appear in *different* captions of the *same* image.
- **Bad-view kernel (control):** within-caption window co-occurrence **on the same caption corpus**. Comparing TinyStories to Flickr30k would change domain, size and pairing all at once, so the kernel comparison must hold the corpus fixed. Within-document co-occurrence on TinyStories is still used for the TinyStories LM experiments, where no views exist.
- Take the top eigenvectors (`torch.linalg.eigh` for vocab ≲ 10k, `scipy.sparse.linalg.eigsh` / `torch.lobpcg` above that) and scale each row by 1/√p(token) per Prop. 1. Do **not** row-normalize: that destroys both the eigen-structure and the whitening.
- **p must be the degree measure of the graph actually decomposed.** Smoothing token frequencies independently of the eigenvectors breaks the whitening. Smooth the *graph*, then recompute degrees.
- **Trivial directions:** find connected components explicitly. Either restrict to the giant component (out-of-component tokens get a fallback embedding) or drop *all* component-indicator eigenvectors. A global background/teleport term also connects the graph, but it changes the graph's meaning, and it must be applied implicitly (rank-1 term in the matvec) to keep the graph sparse.
- Verify ‖E_p[eeᵀ] − I‖ numerically every time.

### Stage 2: attention as a conditional mixture

Attention weights are query-conditioned responsibilities r_{t,j} = softmax_j(−‖q_t − k_j‖²) (2512.24780). To set W_Q, W_K without SGD:

- Collect (query-side state, key-side state) pairs, compute **actual CCA**, and set W_Q = Σ_XX^{-1/2} U_k and W_K = Σ_YY^{-1/2} V_k. The distance is then measured in the whitened shared subspace.
- The pairing defines the metric. Fitting it on (x_t, x_{t−1}) pairs doesn't restrict inference to the previous token, since attention still ranges over the whole context. But nothing in that fit is aimed at routing *useful* information. Report 002 showed context-correlation CCA gives no gain even with sharp attention.
- **There is no ridge solution for W_Q, W_K**: attention is nonlinear in them. Target-aware options, roughly in order of how closed-form they are:
  - (a) build target responsibilities over past positions, e.g. r*_{t,j} ∝ how much x_j reduces the ridge error on the residual at t, then fit the metric so the attention weights match r*. That is metric learning, solved iteratively.
  - (b) CCA between x_t and the *future-shifted residual*, as a cheap heuristic.
  - (c) a few gradient steps on W_Q, W_K alone, with everything else fixed, reported as such.
- W_V / W_O: fit by ridge regression from attended values to the target residual, not the identity.
- Use the same normalization in fit and forward (RMSNorm before each sublayer), or activations drift layer to layer.

### Stage 3: MLP as Mahalanobis mixture prototypes

The K = 4·d_model hidden units are read as prototypes.

- Run explicit EM (diagonal Gaussians, mini-batched, K-means++ init) on the activations entering the MLP.
- **The forward pass must compute the same quantity as the E-step.** Diagonal Gaussian log-likelihoods, *including the log-det term*, are linear in [z, z²]. So they can be written exactly into a Linear layer on squared + raw features, or into an OffsetL2 layer. The alternative is the \|Wz + b\| 1-D distance of 2410.19352, but then EM must fit 1-D projections, not full Gaussians. Pick one model and use it in both places.
- Include the log-det term (correct normalization) and mixing weights π_k, with no extra temperature, or the E-step is not a GMM posterior. Add a variance prior/floor against singularities and decorrelation against redundant components (2601.06478). Monitor dead and duplicate prototypes.
- Accumulate M-step sufficient statistics (Σr, Σrz, Σrz²) in minibatches. Never materialize (N, K, D).
- **Gate:** before any performance number is interpreted, a test asserts that the deployed forward pass and the E-step produce identical responsibilities.
- W_out: ridge regression from responsibilities H to the target residual: W_out = (HᵀH + λI)^{-1} HᵀY.

### Stage 4: the output head

Regressing to the *next token's embedding* and decoding by nearest neighbor predicts the conditional *mean* of the possible next tokens. For branching text that mean is often no real token (the centroid problem; see *The JEPA Paradox in Language*, [arXiv:2607.23531](https://arxiv.org/abs/2607.23531)). Instead:

- Fit `lm_head` against the next-token **identity**: ridge to one-hot targets as a closed-form start, then optionally a few L-BFGS steps of softmax regression on the head alone, which is convex.
- Alternative: the spectral conditional density P(y|x) ∝ p(y)(1 + Σ_k σ_k f_k(x) g_k(y)). A truncated expansion can go negative, so count how often it does and report the correction used (clipping + renormalization changes the reconstruction).
- The next-embedding (JEPA) target stays as an auxiliary signal for the internal layers. It is not the decoder.

---

## Development history

Every attempt gets a report in [`reports/`](reports/), with commit, reproduce command, results and diagnosis. So far:

- [000](reports/000-kickoff-literature.md): literature review and framing.
- [001](reports/001-recipe-prototype-v1.md): recipe prototype v1. Crashes as written. When patched, MSE is non-monotone and embeddings aren't whitened.
- [002](reports/002-recipe-prototype-v2.md): recipe prototype v2. Whitening and monotone MSE fixed, but attention is uniform and the model is worse than a bigram table on its own training set.
- [003](reports/003-plan-revision-after-review.md): plan revision after external review. Corrections, accepted and rejected fixes, new baselines and gates.
- [004](reports/004-baseline-set-b.md): baseline set B on TinyStories. KN-5 reaches 2.246 val nats/token. The unregularized spectral embedding is worse than random token features, because its eigenvectors localize on junk tokens; degree regularization brings it level with random. One mixture block adds about 0.09 nats; EM adds little over k-means++ seeding.

Lessons so far: the 6-sentence toy can't discriminate between methods (002). On real data, Stage 1 as specified wastes its dimensions, and Stage 3's EM converges to a near-hard quantizer pinned at the variance floor (004).

---

## Experiments

All comparisons use held-out data and report **validation cross-entropy**. Latent MSE on the fit set is a diagnostic only.

| ID | Question | Setup |
|---|---|---|
| B | Cheap baselines (before anything else) | Fixed, reproducible splits. n-gram (add-k) CE; spectral embedding → ridge/softmax readout with no layers; one internally consistent mixture block + readout. If the compiler can't beat these, nothing above them matters. |
| E0 | External reference | Standard nanoGPT, d=256, 4 layers, random init, AdamW. Val CE vs. steps and vs. wall-clock. |
| E1 | Compiled, zero backprop | Val CE of the compiled model. A per-layer linear-probe CE shows whether each compiled layer adds information. **Time and memory measured per stage.** No throughput claims before measurement. |
| E2 | Compile → fine-tune (**the decisive test**) | Statistical vs. random init of the **same custom architecture**, then the same SGD. Steps and FLOPs to reach a fixed val CE, compile time included. E0 is context only; comparing different architectures confounds construction with architecture. |
| E3 | Which stage carries it | Ablate each stage back to random init. Good-view vs. bad-view kernels **on the same caption corpus**. |
| E4 | JEPA auxiliary | During fine-tuning, add a next-embedding latent loss with SIGReg ([LeJEPA](https://arxiv.org/abs/2511.08544)) vs. CE only. |
| E5 | (stretch) Platonic alignment | Mutual-kNN alignment of caption embeddings with a frozen image encoder, as in 2610.39302. |

Diagnostics logged everywhere: effective rank of each layer's activations, prototype usage entropy and dead-prototype count, attention entropy per head, and embedding covariance spectrum.

## Layout

```
data.py          # TinyStories splits (fit / tune / val) + BPE-4096 tokenizer, cached under data/
ngram.py         # add-k and interpolated Kneser-Ney n-grams (baseline B1)
spectral.py      # Stage 1: window co-occurrence kernel, (regularized) eigendecomposition
model.py         # Stage 3: diagonal-GMM block whose forward is Linear([z², z]); explicit EM
readout.py       # softmax readouts on fixed features
baselines.py     # baseline set B runner (report 004)
tests/           # gate: forward == E-step == GMM posterior; n-gram normalization
reference/       # recipe prototypes as received (+ minimal fixes, diagnostics)
reports/         # one report per attempt: the development history
```

Planned: `compile.py` (Stages 2–4), `train.py` (E0, E2, E4), `eval.py` (probes, diagnostics). Flickr30k loading is planned for the good-view kernel.

## Status

Baseline set B is done (report 004). Next: E0 (nanoGPT reference on the same splits, tokenizer and metric). Before compiled-model numbers mean anything, Stage 1 needs regularization plus a random-embedding control, and Stage 3 needs volume control beyond a variance floor.
