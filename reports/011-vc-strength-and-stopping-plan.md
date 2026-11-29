# 011 - VC strength and stopping conditions

- Date: 2026-11-10
- Status: superseded before launch by [report 012](012-pos0-eot-and-future-span-distjepa.md) (diagnostic on report 010's saved checkpoints showed the replicated combined-VC probe cost was a `tok[0] == EOT` mode-switch rather than VC strength or missing stopping hinges; design kept as record, not launched).
- Context: report 010 cosine LLM-JEPA experiments. This experiment precedes the planned distance-head experiment and does not replace it.

## Question

Does the replicated probe cost of combined variance/decorrelation control come from its strength, or from continuing to reward geometry after an adequate representation has been reached?

The current evidence establishes neither gradient domination nor objective incompatibility. Total gradient norms do not separate the losses. Retrieval on the existing story-summary pairs is largely solvable by lexical baselines. Geometric improvement is not a claim of semantic improvement.

## Comparisons fixed before new results

Keep the existing d384_l6 model, paired stream, CE and pair RNGs, 64 JEPA pairs per step, cosine alignment weight 1, closing-EOT readout, both-view gradients (no stop-gradient), optimizer, precision, and full-epoch learning-rate schedule. Normalize each readout to unit length before computing VC, in float32, as before. Average the penalties across the two views separately; do not concatenate their batches.

| Arm | Variance weight | Decorrelation weight | Penalty |
|---|---:|---:|---|
| Existing reference | 0.01 | 0.01 | Original log variance and correlation |
| New weak VC | 0.001 | 0.001 | Original |
| New very weak VC | 0.0001 | 0.0001 | Original |
| New stopping VC | 0.01 | 0.01 | Hinges defined below |

Use existing ordinary JEPA, E0-paired, and decorrelation-only results as additional controls. Primary comparison for recovering probe performance is ordinary JEPA; E0-paired remains the test of useful improvement over CE alone. Stop-gradient is contextual only.

Reuse seed-0 reference checkpoints if source, data, schedule and scoring provenance match. Any material implementation difference requires a matched reference rerun. A short equivalence check must verify that the original-penalty code path is unchanged. Do not promise bit-identical training under nondeterministic kernels.

## Stopping penalty

For a view with n=64 unit-length embeddings in d=384 dimensions, let v_j be the unbiased sample variance and R the sample correlation, using the existing epsilon=1e-12.

    v_min = 0.10 / d = 0.0002604166667
    L_var_stop = mean_j max(0, log((v_min + eps)/(v_j + eps)))
    C = sum_{i != j} R_ij^2 / d
    C_max = 7.0
    L_corr_stop = max(0, C - C_max)

Use a linear hinge, with zero subgradient at the boundary. Above a variance violation, its derivative matches the original negative-log-variance derivative; when correlation exceeds C_max, its derivative matches the original correlation derivative. Thus this intervention removes pressure when satisfied without also introducing a different active-region gradient formula. No schedules, gradient-ratio controllers, whitening, or new heads.

The variance threshold is an explicit choice: one tenth of the population isotropic unit-sphere coordinate variance. If every coordinate meets it, total sample variance is at least 0.1. Since sum(v_j)=n/(n-1)*(1-||mean(z)||^2), this corresponds to off-mean share at least 0.09844 in that batch. It is feasible, below the combined full-run off-mean shares of 0.26-0.29, and not a theorem about sufficient semantic capacity.

For this correlation reduction, the independent-coordinate sampling reference is approximately (d-1)/(n-1)=6.079. The rank lower bound is d/(n-1)-1=5.095, for nonzero variances and negligible epsilon. These are different quantities. C_max=7 is a declared modest margin above the reference, not a statistical confidence bound or a universal noise floor. Unit normalization and non-Gaussian data affect calibration. Finite batches may cross the threshold repeatedly even at stable population geometry.

Do not retune thresholds after viewing probe or retrieval results. Any later threshold sensitivity test is a separate experiment. Exact constant representations can have zero variance gradient despite high penalty; this is prevention, not a guaranteed recovery method from exact collapse.

## Before training

1. Test zero hinge gradients in satisfied regions, agreement with original gradients in violated regions, per-coordinate activation of the variance hinge, finite float32 behavior, and averaging of views. Test values away from and at the hinge boundary.
2. On saved seed-0 reference snapshots at 300, 800, 2000, 5000, 10000 and final, replay a fixed panel of 32 training-pair minibatches using a separate diagnostic RNG. Record the proposed hinges and their active fractions without updating parameters. Preserve all training RNG states. This panel is descriptive; it does not select thresholds.
3. Check fresh-seed initialization and a short training smoke run for numerical validity. Record changes required for correctness; do not optimize evaluation results during the smoke run.

## Training and measurements

Run all three new arms from step zero for the same full epoch, seed 0. Save at 300, 800, 2000, 5000, 10000, 15000 and final. Do not decide from step 2000 alone: previous arms changed behavior later. No automatic sleep action is part of this plan.

At every existing loss-log interval record original unhinged statistics as well as optimized penalties: variance quantiles, fraction of coordinates below v_min, off-mean share, C, each hinge's activity, and weighted penalty values. Keep source and target values separately before averaging.

At the saved checkpoints, record component gradient norms and pairwise cosines on the same predeclared diagnostic minibatches. Use CE, weighted JEPA, weighted variance, and weighted correlation separately. Primary parameter group: the final transformer block shared by the objectives. Record cancellation and the auxiliary-sum norm relative to CE. Treat absent gradients as zero; report undefined cosines explicitly. Use the same CE diagnostic tokens across arms. This diagnoses raw gradient pressure, not Adam's attributed update or proof of causality. Do not compare CE only at a JEPA-specific hidden state: the CE and JEPA forward passes differ.

Replay diagnostics outside the timed training loop where practical. Do not step the optimizer or accumulate diagnostic gradients into training. Save diagnostic batch identifiers, checkpoint hashes and source/config hashes.

Evaluate fixed held-out tune pairs at each snapshot with the existing scorer and calibration protocol. Report predictor and no-predictor readouts separately, centered retrieval, off-mean share, effective rank, and original-token readout as secondary. Keep the lexical baseline visible. Compute final report-008 probes with the established protocol and final CE splits. Tune drives subsequent selection; val is not a fresh confirmatory set after the prior experiments. The existing contrast development set is secondary, with no established positive control. Do not create a new semantic success claim from it.

## Decisions and replication

Use final checkpoints as the primary outcomes; show complete sampled trajectories. Do not select the best checkpoint. Seed 0 is exploratory and cannot establish recovery or noninferiority.

- Lower fixed weights preserving geometry/retrieval while recovering probes support excessive pressure as a contributor. They do not establish gradient swamping by themselves.
- Stopping VC preserving geometry while improving probes over original VC supports the stopping-condition hypothesis. If it behaves like weaker VC, the mechanism remains ambiguous because both reduce cumulative pressure.
- Frequent violations or collapse under stopping VC suggest the chosen protection is insufficient. This does not reject all stopping penalties.
- Reduced pressure with persistent probe cost leaves pairing content, probe accessibility and other mechanisms open; it does not prove that no controller or schedule could help.
- If stopping VC is promising, a later one-hinge-at-a-time ablation can identify which stopping condition mattered. Do not launch that grid now.

For seed-0 triage, use Pareto comparisons over final tune CE, the two primary layer-4 probes, both readout retrieval scores, and geometry. Advance the nondominated new arm(s), at most two, that improve both primary probes relative to original VC while retaining both readouts' retrieval above ordinary JEPA and satisfying the existing +0.02 CE allowance relative to E0-paired. If more than two qualify, choose the highest worse-of-two probe improvement, then lower CE. This is a selection rule, not statistical evidence or a semantic criterion. If none qualify, stop and inspect diagnostics rather than force a winner.

Replicate selected configurations on seeds 1 and 2 without tuning. Compare seed-matched differences to the existing three-seed controls. Report recovery from the VC cost separately from actually beating E0-paired. Apply report 008's original two-probe, three-seed criterion for claims of better representations; failure to detect a difference is not proof of equivalence. Formal noninferiority requires a separately chosen margin.

## Budget and deliverables

Three new full training runs are roughly 2.5-3 hours on the prior hardware, plus evaluations and gradient diagnostics; this is an estimate, not a measured runtime. Up to one reference rerun may be needed for provenance. Replication is conditional and additional.

Deliver exact configurations, source/data hashes, checkpoint provenance, raw diagnostics, final paired-comparison tables and trajectories. Report training time separately from diagnostic overhead. No equal-compute advantage claim without an equal-compute CE control.
