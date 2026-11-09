"""LLM-JEPA embedding diagnostics (report 010; no training): concentration and pair discrimination.

  python llmjepa_diag.py --out diag_v3 pilot_pairedauxnone:end pilot_llmjepa_end_l1 ...
      # -> runs/011/<out>.json, copied to reports/010-data/<out>.json
  python llmjepa_diag.py --split val --out diag_val ...     # held-out pairs (instruct.py --prepare val)

Each argument is a checkpoint in runs/011, optionally ":end" or ":last" for the [PRED] read-out.
A JEPA checkpoint defaults to its own training read-out (`--jepa-read`; "last" for runs from
before the flag existed); a checkpoint without a JEPA term must name one.

On 1,024 pairs (fixed sample) of --split: fit (the default) samples training pairs; tune or val
samples held-out pairs: the story has no exact copy in fit (`unseen`) and the summary's tokens
occur as no fit summary (`summary_unseen`). For three story read-outs:
- "pred": EOT + story + [PRED] x k (+ EOT), read as in training. A checkpoint without a JEPA term
  has no trained [PRED] embeddings; it gets ones initialized like a fresh run's with a fixed seed
  (PRED_SEED). That baseline is a random read-out, not a trained one.
- "eot": EOT + story + EOT, no [PRED], read at the closing EOT. The same for every checkpoint.
- "last": the story's own last token.
The summary is read at its closing EOT ("end") or its last token ("last"), matching the pred read-out.
Reported: raw and batch-centered cosine for matched vs shuffled pairs; the share of the average
squared norm off the batch mean; effective rank of the centered embeddings; and retrieval: does
each story embedding rank its own summary first among the 1,024 (chance 1/1024), raw and centered.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from gpt import GPT, GPTConfig
from llmjepa import PredTokens, batch_views, eligible_pairs

ROOT = Path(__file__).resolve().parent
K, N_PAIRS, PAIR_SEED, PRED_SEED = 2, 1024, 5, 1234


def stats(X):
    Xc = X - X.mean(0, keepdim=True)
    s = torch.linalg.svdvals(Xc)
    p = s**2 / (s**2).sum()
    return {"off_mean_share_of_avg_sq_norm": (Xc.norm(dim=1)**2).mean().item() / (X.norm(dim=1)**2).mean().item(),
            "top1_var_share": p[0].item(), "top10_var_share": p[:10].sum().item(),
            "eff_rank_centered": torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()}


def retrieval(P, Q):
    """Rank of each row's own summary among all candidates. Ties count against it (a wrong candidate
    scoring equal to the right one ranks ahead), so identical embeddings score 0, not 1."""
    S = F.normalize(P, dim=1) @ F.normalize(Q, dim=1).T
    diag = S.diag()[:, None]
    rank = (S >= diag).sum(1) - 1  # minus the row's own summary
    return {"top1": (rank == 0).float().mean().item(), "top10": (rank < 10).float().mean().item(),
            "median_rank": rank.float().median().item()}


def compare(P, Q):
    cos = lambda a, b: F.cosine_similarity(a, b, -1).mean().item()
    perm = torch.roll(torch.arange(len(P), device=P.device), 1)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    return {"raw_cos": {"matched": cos(P, Q), "shuffled": cos(P, Q[perm])},
            "centered_cos": {"matched": cos(Pc, Qc), "shuffled": cos(Pc, Qc[perm])},
            "story_stats": stats(P), "retrieval_raw": retrieval(P, Q), "retrieval_centered": retrieval(Pc, Qc)}


@torch.no_grad()
def embed(m, pred, stream, pairs, rows, k, end):
    """(story at the [PRED] read-out, story at its last token, summary) for each row."""
    P, L, Q = [], [], []
    for a in range(0, len(rows), 128):
        S, ls, M, lm = (torch.from_numpy(x).cuda() for x in batch_views(stream, pairs, rows[a:a + 128], k, end))
        emb = m.tok(S)
        if k:
            slot = torch.arange(S.shape[1], device="cuda")[None] - ls[:, None]
            emb = torch.where(((slot >= 0) & (slot < k))[..., None], pred.weight[slot.clamp(0, k - 1)], emb)
        _, h = m(S, return_hidden=True, embeds=emb)
        _, hs = m(M, return_hidden=True)
        ar = torch.arange(S.shape[0], device="cuda")
        P.append(h[ar, ls + k - 1 + end].float()); L.append(h[ar, ls - 1].float()); Q.append(hs[ar, lm - 1 + end].float())
    return torch.cat(P), torch.cat(L), torch.cat(Q)


def main():
    argv = sys.argv[1:]
    out_name, split = "diag", "fit"
    while argv[:1] in (["--out"], ["--split"]):
        if argv[0] == "--out":
            out_name = argv[1]
        else:
            split = argv[1]
        argv = argv[2:]
    d = data.tok_dir(4096)
    stream, pairs = np.load(d / f"{split}_paired.npy"), dict(np.load(d / f"{split}_pairs.npz"))
    ok = eligible_pairs(pairs, len(stream), K, 512, end=True)  # the stricter filter, so every read-out uses the same pairs
    if split != "fit":
        ok = ok[pairs["unseen"][ok] & pairs["summary_unseen"][ok]]  # held out: neither story nor summary occurs in fit
    rows = ok[np.random.default_rng(PAIR_SEED).choice(len(ok), N_PAIRS, replace=False)]
    out = {"settings": {"k": K, "n_pairs": N_PAIRS, "pair_seed": PAIR_SEED, "pred_seed_for_untrained": PRED_SEED,
                        "split": split, "eligible_pairs": int(len(ok)),
                        "pairs": "fit (training) pairs, not held out" if split == "fit" else
                                 f"{split} pairs whose story and summary occur nowhere in fit (held out)"}}
    for spec in argv:
        name, _, read = spec.partition(":")
        ck = torch.load(ROOT / "runs" / "011" / f"{name}.pt", map_location="cuda")
        m = GPT(GPTConfig(**ck["cfg"])).cuda().eval()
        m.load_state_dict(ck["model"])
        trained = "aux" in ck
        if not read:
            assert trained, f"{name} has no JEPA term: name a read-out, {name}:end or {name}:last"
            read = ck["args"].get("jepa_read", "last")
        end = read == "end"
        torch.manual_seed(PRED_SEED)
        pred = PredTokens(384, K).cuda()
        if trained:
            pred.load_state_dict(ck["aux"])
        P, L, Q = embed(m, pred, stream, pairs, rows, K, end)
        E, _, Q_end = embed(m, pred, stream, pairs, rows, 0, True)  # no [PRED]: EOT + story + EOT
        r = {"read": read, "pred_trained": trained, "summary_stats": stats(Q),
             "pred": compare(P, Q), "last": compare(L, Q), "eot": compare(E, Q_end)}
        out[f"{name}:{read}"] = r
        print(f"{name}:{read}", json.dumps(r, indent=1), flush=True)
    path = ROOT / "runs" / "011" / f"{out_name}.json"
    path.write_text(json.dumps(out, indent=1))
    (ROOT / "reports" / "010-data").mkdir(exist_ok=True)
    shutil.copy(path, ROOT / "reports" / "010-data" / path.name)


if __name__ == "__main__":
    main()
