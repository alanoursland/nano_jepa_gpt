"""Lexical baseline for llmjepa_diag.py (report 010): retrieval by token overlap alone, no model.

  python llmjepa_lexical.py --split tune      # -> runs/011/lexical_<split>.json, copied to reports/010-data/

The same 1,024 pairs as the diagnostic. Each story and summary is a bag of BPE tokens, weighted by
TF-IDF (document frequencies from those 2,048 texts; the summary's "\\nSummary:" prefix counts, but
is in every summary, so it adds nothing). Scored raw and batch-centered, as in the diagnostic.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

import data
from llmjepa import eligible_pairs
from llmjepa_diag import K, N_PAIRS, PAIR_SEED, retrieval

ROOT = Path(__file__).resolve().parent


def bags(stream, lo, hi, rows, V):
    X = np.zeros((len(rows), V), np.float32)
    for i, r in enumerate(rows):
        np.add.at(X[i], stream[lo[r]:hi[r]].astype(np.int64), 1)
    return X


def main():
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "tune"
    d, V = data.tok_dir(4096), 4096
    stream, pairs = np.load(d / f"{split}_paired.npy"), dict(np.load(d / f"{split}_pairs.npz"))
    ok = eligible_pairs(pairs, len(stream), K, 512, end=True)
    ok = ok[pairs["unseen"][ok] & pairs["summary_unseen"][ok]]
    rows = ok[np.random.default_rng(PAIR_SEED).choice(len(ok), N_PAIRS, replace=False)]
    S = bags(stream, pairs["story_lo"], pairs["story_hi"], rows, V)
    M = bags(stream, pairs["sum_lo"], pairs["sum_hi"], rows, V)
    df = ((S > 0).sum(0) + (M > 0).sum(0)).astype(np.float32)
    idf = np.log((2 * N_PAIRS + 1) / (df + 1)) + 1
    out = {"split": split, "n_pairs": N_PAIRS, "pair_seed": PAIR_SEED}
    for name, (A, B) in {"tfidf": (S * idf, M * idf), "binary_idf": ((S > 0) * idf, (M > 0) * idf)}.items():
        P, Q = torch.from_numpy(np.asarray(A, np.float32)), torch.from_numpy(np.asarray(B, np.float32))
        out[name] = {"raw": retrieval(P, Q), "centered": retrieval(P - P.mean(0), Q - Q.mean(0))}
    print(json.dumps(out, indent=1))
    path = ROOT / "runs" / "011" / f"lexical_{split}.json"
    path.write_text(json.dumps(out, indent=1))
    shutil.copy(path, ROOT / "reports" / "010-data" / path.name)


if __name__ == "__main__":
    main()
