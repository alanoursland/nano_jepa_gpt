"""Representation probe suite (report 008, step 1): what is linearly decodable from each layer.

  python probes.py --models d384_l6 d512_l8 --random-init d384_l6     # -> runs/008/probes[_tag].json

Stories come from the fit split (probe training) and from the val stories that have no
exact copy in fit (probe scoring; data.load_unseen), each run alone
from its leading EOT. Up to --per-story positions per story are sampled; the activation at
position t has read tokens 0..t. Layer 0 is the token + position embedding, layer L the
residual stream after block L. Labels, all automatic from the text (invalid -> -1):
  fut_k      token at t + k (k = 1, 2, 4, 8, 16), inside the story incl. its closing EOT
  last_name  most recent of NAMES in tokens 1..t (index len(NAMES) = none yet)
  next_name  the next NAMES mention after t (positions with one only)
  returns    does last_name appear again after t (positions with a last_name only; in a story
             cut by --max-len, "not again" is unresolved and invalid)
  to_end     log(tokens left until the closing EOT)            [regression, R^2]; also
             scored by a ridge on one-hot absolute position alone (to_end_position_only),
             because position plus the story-length distribution already predicts it
  ending     last sentence has more happy than sad words (1) or fewer (0); ties invalid.
             Only positions before the last sentence starts, of stories not cut by
             --max-len, so the prefix never contains the words that define the label
Classification probes are softmax-linear on standardized activations (full-batch Adam,
weight decay fixed per probe in FIXED_WD, or picked on a 20%
split of the training positions with --sweep-wd); scored by held-out CE, its
gain over the label prior, and accuracy. Regression probes are ridge, scored by R^2.
Also per layer: effective rank of the activations, and linear CKA between models.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from baselines import env_info
from gpt import GPT, GPTConfig

V = 4096
ROOT = Path(__file__).resolve().parent
NAMES = ["Lily", "Ben", "Tom", "Timmy", "Tim", "Max", "Sam", "Anna", "Jack", "Mia",
         "Lucy", "Sue", "Spot", "Bob", "Jane", "Sarah", "John", "Joe", "Sally", "Benny"]
HAPPY = {"happy", "smiled", "smile", "laughed", "love", "loved", "fun", "glad", "proud", "joy",
         "hugged", "friends", "together", "best", "great", "safe", "thanked", "excited"}
SAD = {"sad", "cried", "cry", "hurt", "sorry", "angry", "scared", "lost", "broke", "broken",
       "never", "alone", "bad", "upset", "died", "gone", "mad"}
FUT_K = [1, 2, 4, 8, 16]
# weight decay per probe, as selected on E0 (report 008); fixed so every model gets the same probe capacity
# (fut_8: 1e-3 was picked at the peak layer of both trained models; 1e-2 only in early layers)
FIXED_WD = {"fut_1": 1e-3, "fut_2": 1e-3, "fut_4": 1e-3, "fut_8": 1e-3, "fut_16": 1e-2,
            "last_name": 1e-3, "next_name": 1e-3, "returns": 1e-2, "ending": 1e-2}


def stories(stream, n, max_len):
    """First n stories of a stream as [EOT, ..., EOT] int64 arrays, cut to max_len tokens."""
    b = np.flatnonzero(stream == data.EOT_ID)
    out = []
    for a, z in zip(b[:-1], b[1:]):
        if z - a >= 8:
            out.append(stream[a:min(z + 1, a + max_len)].astype(np.int64))
        if len(out) == n:
            break
    return out


def ending_label(text):
    last = [s for s in re.split(r"[.!?]", text) if s.strip()]
    if not last:
        return -1
    w = re.findall(r"[a-z]+", last[-1].lower())
    h, s = sum(x in HAPPY for x in w), sum(x in SAD for x in w)
    return 1 if h > s else 0 if s > h else -1


def last_sentence_start(s, punct_ids):
    """Index of the first token of the story's last sentence (s[0] = EOT, s[-1] = EOT)."""
    ends = np.flatnonzero(np.isin(s[1:-1], punct_ids)) + 1
    if len(ends) and ends[-1] >= len(s) - 3:  # the story ends with its own punctuation (+ quote)
        ends = ends[:-1]
    return int(ends[-1]) + 1 if len(ends) else 1


def labels(s, pos, name_ids, ending, punct_ids):
    """Labels for positions pos of one story s (s[0] = EOT; s ends with EOT unless cut)."""
    n, N = len(s), len(name_ids)
    nm = np.full(n, -1)
    for j, t in enumerate(name_ids):
        nm[s == t] = j
    last, cur = np.full(n, N), N
    for i in range(n):
        if nm[i] >= 0:
            cur = nm[i]
        last[i] = cur
    nxt, upcoming = np.full(n, -1), -1
    again = np.full(n, -1)
    later = set()
    for i in range(n - 1, -1, -1):
        nxt[i] = upcoming
        again[i] = int(last[i] in later) if last[i] < N else -1
        if nm[i] >= 0:
            upcoming = nm[i]
            later.add(nm[i])
    closed = s[-1] == data.EOT_ID
    out = {f"fut_{k}": np.array([s[t + k] if t + k < n else -1 for t in pos]) for k in FUT_K}
    out["last_name"] = last[pos]
    out["next_name"] = nxt[pos]
    out["returns"] = again[pos] if closed else np.where(again[pos] == 1, 1, -1)  # cut story: "never again" is unknown
    out["to_end"] = np.log(n - 1 - pos) if closed else np.full(len(pos), np.nan)
    out["ending"] = np.where(pos < last_sentence_start(s, punct_ids), ending, -1) if closed else np.full(len(pos), -1)
    out["position"] = pos  # not probes: the input of the position-only baseline,
    out["story"] = np.zeros(len(pos), dtype=np.int64)  # and the story id (set in collect)
    return out


@torch.no_grad()
def residuals(model, idx):
    """[layer 0 = embeddings, then after each block], each (B, T, d), fp32."""
    x = model.tok(idx) + model.pos(torch.arange(idx.shape[1], device=idx.device))
    out = [x]
    for b in model.blocks:
        x = b(x)
        out.append(x)
    return out


def collect(model, sts, per_story, dev, rng, name_ids, punct_ids, decode, batch=64):
    """Activations (layers, N, d) at sampled positions, plus label arrays."""
    acts, labs = [], {}
    model.eval()
    for a in range(0, len(sts), batch):
        chunk = sts[a:a + batch]
        L = max(len(s) for s in chunk)
        idx = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, s in enumerate(chunk):
            idx[i, :len(s)] = torch.from_numpy(s)
        R = residuals(model, idx.to(dev))
        rows, cols = [], []
        for i, s in enumerate(chunk):
            pos = np.sort(rng.choice(np.arange(1, len(s) - 1), min(per_story, len(s) - 2), replace=False))
            rows += [i] * len(pos)
            cols += pos.tolist()
            lab = labels(s, pos, name_ids, ending_label(decode(s)), punct_ids)
            lab["story"] += a + i
            for k, v in lab.items():
                labs.setdefault(k, []).append(v)
        r, c = torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)
        acts.append(torch.stack([h[r, c] for h in R]).float().cpu())
    return torch.cat(acts, 1), {k: np.concatenate(v) for k, v in labs.items()}


def fit_softmax(Xtr, ytr, Xte, yte, C, dev, groups, wds=(1e-3, 1e-2, 1e-1, 1.0), steps=300, lr=1e-2):
    """Softmax-linear probe; wd picked on 20% of the training *stories* (groups). Held-out metrics."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = ((Xtr - mu) / sd).to(dev), ((Xte - mu) / sd).to(dev)
    ytr, yte = torch.from_numpy(ytr).to(dev), torch.from_numpy(yte).to(dev)
    held = np.random.default_rng(0).permutation(np.unique(groups))[: len(np.unique(groups)) // 5]
    in_va = torch.from_numpy(np.isin(groups, held)).to(dev)
    va, tr = torch.nonzero(in_va)[:, 0], torch.nonzero(~in_va)[:, 0]

    def train(X, y, wd):
        W = torch.zeros(X.shape[1], C, device=dev, requires_grad=True)
        b = torch.zeros(C, device=dev, requires_grad=True)
        with torch.no_grad():  # start at the label prior
            b += torch.log(torch.bincount(y, minlength=C).float() + 1)
        opt = torch.optim.Adam([W, b], lr=lr)
        for _ in range(steps):
            loss = F.cross_entropy(X @ W + b, y) + wd * (W ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return W.detach(), b.detach()

    def split_ce(wd):
        W, b = train(Xtr[tr], ytr[tr], wd)
        return F.cross_entropy(Xtr[va] @ W + b, ytr[va]).item()

    best = wds[0] if len(wds) == 1 else min(wds, key=split_ce)
    W, b = train(Xtr, ytr, best)
    logits = Xte @ W + b
    prior = torch.bincount(ytr, minlength=C).float() + 1
    prior_ce = F.cross_entropy(torch.log(prior / prior.sum()).expand(len(yte), -1), yte).item()
    ce = F.cross_entropy(logits, yte).item()
    return {"ce": ce, "prior_ce": prior_ce, "gain": prior_ce - ce,
            "acc": (logits.argmax(1) == yte).float().mean().item(), "wd": best, "n_test": len(yte)}


def fit_ridge(Xtr, ytr, Xte, yte, lams=(1e-2, 1, 1e2, 1e4)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = ((Xtr - mu) / sd).double(), ((Xte - mu) / sd).double()
    ym = ytr.mean()
    y, yt = torch.from_numpy(ytr - ym), torch.from_numpy(yte - ym)
    n = len(A) // 5

    def solve(X, t, lam):
        return torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype), X.T @ t)

    def r2(X, t, w):
        return 1 - ((X @ w - t) ** 2).sum().item() / ((t - t.mean()) ** 2).sum().item()

    best = max(lams, key=lambda l: r2(A[:n], y[:n], solve(A[n:], y[n:], l)))
    return {"r2": r2(B, yt, solve(A, y, best)), "lam": best, "n_test": len(yte)}


def effective_rank(X):
    s = torch.linalg.svdvals((X - X.mean(0)).double())
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-30)).sum()))


def linear_cka(X, Y):
    X, Y = (X - X.mean(0)).double(), (Y - Y.mean(0)).double()
    return float((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def load(name, dev, ckpt_dir, random_init=False):
    ck = torch.load(ckpt_dir / f"{name}.pt", map_location=dev)
    torch.manual_seed(0)
    m = GPT(GPTConfig(**ck["cfg"])).to(dev)
    if not random_init:
        m.load_state_dict(ck["model"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["d384_l6", "d512_l8"])
    ap.add_argument("--random-init", nargs="*", default=["d384_l6"], help="shapes to probe untrained")
    ap.add_argument("--n-train", type=int, default=6000, help="fit stories")
    ap.add_argument("--n-test", type=int, default=3000, help="val stories not in fit")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "runs" / "007"))
    ap.add_argument("--per-story", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep-wd", action="store_true", help="pick weight decay per probe (report 008 E0 run) instead of FIXED_WD")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    torch.backends.cuda.matmul.allow_tf32 = False  # probes: plain fp32
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    name_ids = [bpe.token_to_id("Ġ" + n) for n in NAMES]
    assert all(i is not None for i in name_ids), "every name must be one token"
    decode = lambda ids: bpe.decode([int(t) for t in ids if t != data.EOT_ID])
    punct_ids = np.array([i for i in range(V) if re.search(r"[.!?]", bpe.decode([i]))])
    t_start = time.perf_counter()
    tr_st = stories(data.load_tokens("fit", V), args.n_train, args.max_len)
    te_st = stories(data.load_unseen("val", V)[0], args.n_test, args.max_len)
    systems = [(m, False) for m in args.models] + [(m, True) for m in args.random_init]
    out = {"env": env_info(dev), "args": vars(args), "names": NAMES, "results": {}}
    path = ROOT / "runs" / "008" / f"probes{'_' + args.tag if args.tag else ''}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    acts = {}
    for name, rnd in systems:
        key = f"{name}{'_random' if rnd else ''}"
        model = load(name, dev, Path(args.ckpt_dir), rnd)
        t0 = time.perf_counter()
        # same seed for every system: identical positions, so CKA compares like with like
        Xtr, ltr = collect(model, tr_st, args.per_story, dev, np.random.default_rng(args.seed), name_ids, punct_ids, decode)
        Xte, lte = collect(model, te_st, args.per_story, dev, np.random.default_rng(args.seed + 1), name_ids, punct_ids, decode)
        ptr, pte = ltr.pop("position"), lte.pop("position")
        gtr, _ = ltr.pop("story"), lte.pop("story")
        if "to_end_position_only" not in out:  # same positions for every system: compute once
            onehot = lambda q: F.one_hot(torch.from_numpy(q.astype(np.int64)), args.max_len).float()
            mtr, mte = ~np.isnan(ltr["to_end"]), ~np.isnan(lte["to_end"])
            out["to_end_position_only"] = fit_ridge(onehot(ptr[mtr]), ltr["to_end"][mtr], onehot(pte[mte]), lte["to_end"][mte])
            print("to_end, position only:", out["to_end_position_only"], flush=True)
        print(f"{key}: activations {tuple(Xtr.shape)} / {tuple(Xte.shape)} in {time.perf_counter() - t0:.0f}s", flush=True)
        acts[key] = Xte
        res = {}
        for layer in range(Xtr.shape[0]):
            r = {"eff_rank": effective_rank(Xte[layer])}
            for k in ltr:
                mtr, mte = (~np.isnan(ltr[k]), ~np.isnan(lte[k])) if k == "to_end" else (ltr[k] >= 0, lte[k] >= 0)
                if k == "to_end":
                    r[k] = fit_ridge(Xtr[layer][mtr], ltr[k][mtr], Xte[layer][mte], lte[k][mte])
                else:
                    C = V if k.startswith("fut_") else len(NAMES) + 1 if k == "last_name" else len(NAMES) if k == "next_name" else 2
                    wds = {} if args.sweep_wd else {"wds": (FIXED_WD[k],)}
                    r[k] = fit_softmax(Xtr[layer][mtr], ltr[k][mtr].astype(np.int64),
                                       Xte[layer][mte], lte[k][mte].astype(np.int64), C, dev, gtr[mtr], **wds)
            res[layer] = r
            print(f"  L{layer} " + " ".join(f"{k}={v['gain']:.3f}" if "gain" in v else f"{k}={v['r2']:.3f}"
                                           for k, v in r.items() if isinstance(v, dict))
                  + f" erank={r['eff_rank']:.1f}", flush=True)
        out["results"][key] = res
        path.write_text(json.dumps(out, indent=1, default=float))  # partial results survive a crash
        out["label_counts_test"] = {k: int((~np.isnan(v)).sum() if k == "to_end" else (v >= 0).sum()) for k, v in lte.items()}
        del model
    trained = [m for m, rnd in systems if not rnd]
    if len(trained) >= 2:
        a, b = acts[trained[0]], acts[trained[1]]
        out["cka"] = {"pair": trained[:2], "matrix": [[linear_cka(a[i], b[j]) for j in range(b.shape[0])] for i in range(a.shape[0])]}
    out["total_s"] = time.perf_counter() - t_start
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
