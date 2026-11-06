# CLAUDE.md

Read `README.md` (design, experiment plan) and `reports/` (history, newest last) before doing anything. Report 003 records corrections to earlier claims. Don't reintroduce them.

## Environment (primary dev machine)

- Windows. Repo at `E:\Projects\nano_jepa_gpt`. Anaconda at `C:\Users\alano\anaconda3`.
- GPU: RTX 3080 Ti, 12 GB (Ampere: bf16 and TF32 are fine; fp64 is slow).
- Use a dedicated conda env, not `base`:
  ```
  conda create -n nanojepa python=3.12 -y
  conda activate nanojepa
  # CUDA build of torch: use the command from https://pytorch.org/get-started/locally/
  pip install datasets tokenizers numpy scipy pytest
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```
- One branch only: `claude/quirky-johnson-1x0rn6`. Commit and push there.
- Windows specifics:
  - Guard entry points with `if __name__ == "__main__":`.
  - Default DataLoader `num_workers=0`.
  - Don't rely on `torch.compile` (Triton support on Windows is unreliable).
  - Use `pathlib`, not hard-coded separators.
- Code must also run on CPU (`--device cpu`) for quick checks.

## Working rules

1. **Every attempt gets a report** in `reports/NNN-name.md` using the template in `reports/README.md`, plus a row in the index. Reports are never rewritten; later reports correct earlier ones and link back.
2. **Held-out cross-entropy (nats/token) is the metric.** Fit-set MSE and train accuracy are diagnostics only. Say which split every number comes from.
3. **Baselines first.** No compiled-model result is reported without set B next to it (n-gram, spectral → readout with no layers, single mixture block).
4. **Gate:** a test (`pytest`) asserting that EM E-step responsibilities equal deployed-forward responsibilities must pass before any compiled-model number is interpreted.
5. **Same-architecture comparisons.** Statistical init vs. random init of the *same* model is the decisive comparison. Standard nanoGPT is context only.
6. **Measure, don't estimate.** Time and peak memory per compile stage are reported. No throughput claims without measurement.
7. **Numerics:** accumulate ridge/EM sufficient statistics in float64. Do eigensolves in float64 on CPU when the matrix is ≤ ~10k. Never materialize (N, K, D) tensors.
8. **Reproducibility:** every report records commit, exact command, seeds, device, torch/CUDA versions, and whether deterministic mode was on.
9. **Claims from external reviewers (Gemini, ChatGPT) or from papers are hypotheses** until tested here. Verify citations before relying on them.

## Data

- TinyStories (`roneneldan/TinyStories`, HF) for LM experiments. Use the official validation split as held-out.
- Flickr30k captions (5 per image) for good-view vs. bad-view kernel comparisons. Both kernels go on the **same** caption corpus.
- Cache downloads under `data/` (gitignored).
