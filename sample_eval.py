"""Sampling evaluation (report 007): coherence vs. unpredictability over temperature.

  python sample_eval.py --models d512_l8 d384_l6 --kn     # samples + metrics -> runs/007/samples[_tag].json(l)
  python sample_eval.py --score-votes runs/007/blind/votes.txt

Prompts are the first --prompt-tokens tokens of randomly chosen val stories that have no exact
copy in fit (--prompt-split val reproduces report 007, which drew from all of val); the rest of each
story is the "real" system, scored like any sample. Every system continues every prompt once,
until EOT or --max-len total tokens. Per system:
  novelty_n    fraction of the continuation's token n-grams that never occur in fit
  distinct_n   unique / total n-grams over all of the system's continuations (diversity)
  rep_4        within one continuation, fraction of 4-grams that repeat an earlier one (mean)
  judge_<name> judge NLL of the continuation text given the prompt text, nats per byte
Coherence is read off the judges (and the blind reading); unpredictability off novelty/diversity.

Blind pairs (--blind N): runs/007/blind/pairs.md shows N pairs of continuations of the same
prompt from two different systems as A/B in random order; key.json holds the answer. Write
one line per pair to votes.txt, "<pair> A", "<pair> B" or "<pair> =", then --score-votes.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F

import data
from baselines import env_info
from gpt import GPT, GPTConfig

V = 4096
RUN_DIR = Path(__file__).resolve().parent / "runs" / "007"
JUDGES = {"ts33m": str(Path(__file__).resolve().parent / "data" / "judges" / "TinyStories-33M"), "gpt2": "gpt2"}
MULT = np.uint64(6364136223846793005)


def gram_hashes(tok, n):
    """64-bit hash of every length-n window of tok (exact for n <= 5, else collisions ~ 1e-11)."""
    tok = np.asarray(tok)
    if len(tok) < n:
        return np.zeros(0, np.uint64)
    h = np.zeros(len(tok) - n + 1, np.uint64)
    for i in range(n):
        h = h * MULT + tok[i:len(tok) - n + 1 + i].astype(np.uint64) + np.uint64(1)
    return h


def found_in(stream, queries, n, chunk=50_000_000):
    """For each hash in the sorted unique array `queries`, whether that n-gram occurs in stream."""
    hit = np.zeros(len(queries), bool)
    if len(queries) == 0:
        return hit
    for a in range(0, len(stream) - n + 1, chunk):
        h = gram_hashes(stream[a:a + chunk + n - 1], n)
        i = np.minimum(np.searchsorted(queries, h), len(queries) - 1)
        hit[i[queries[i] == h]] = True
    return hit


def cont_grams(prompt, cont, n):
    """Hashes of n-grams that end inside the continuation and contain no EOT."""
    full = np.concatenate([prompt, cont]).astype(np.int64)
    if len(full) < n:
        return np.zeros(0, np.uint64)
    h = gram_hashes(full, n)
    ends = np.arange(n - 1, len(full))
    eot = np.convolve(full == data.EOT_ID, np.ones(n, int), "valid") > 0
    return h[(ends >= len(prompt)) & ~eot]


def distinct(conts, n):
    g = np.concatenate([gram_hashes(c, n) for c in conts if len(c) >= n] or [np.zeros(0, np.uint64)])
    return len(np.unique(g)) / max(1, len(g))


def rep(cont, n=4):
    g = gram_hashes(cont, n)
    return 1 - len(np.unique(g)) / len(g) if len(g) else 0.0


def pick_prompts(val, n_prompts, p_tok, seed):
    bounds = np.flatnonzero(val == data.EOT_ID)
    stories = [(a + 1, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a - 1 >= p_tok + 20]
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.choice(len(stories), n_prompts, replace=False):
        a, b = stories[i]
        out.append((np.concatenate([[data.EOT_ID], val[a:a + p_tok]]).astype(np.int64),
                    np.concatenate([val[a + p_tok:b], [data.EOT_ID]]).astype(np.int64)))
    return out


def cut(row, eot):
    """Continuation up to and including the first EOT; (tokens, finished)."""
    k = np.flatnonzero(row == eot)
    return (row[:k[0] + 1], True) if len(k) else (row, False)


def sample_gpt(name, prompts, temps, max_len, dev, seed):
    ck = torch.load(RUN_DIR / f"{name}.pt", map_location=dev)
    model = GPT(GPTConfig(**ck["cfg"])).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    idx = torch.from_numpy(np.stack([p for p, _ in prompts])).to(dev)
    out = {}
    for T in temps:
        g = torch.Generator(device=dev).manual_seed(seed)
        t0 = time.perf_counter()
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            gen = model.generate(idx, max_len - idx.shape[1], temperature=T, eot_id=data.EOT_ID, generator=g)
        out[f"{name}@{T:g}"] = [cut(r, data.EOT_ID) for r in gen[:, idx.shape[1]:].cpu().numpy()]
        print(f"{name}@{T:g} {time.perf_counter() - t0:.1f}s", flush=True)
    del model
    return out, ck["step"]


def sample_kn(fit, prompts, temps, max_len, seed, order=5):
    from ngram import NGram
    t0 = time.perf_counter()
    lm = NGram(fit, V, order)
    print(f"KN-{order} counts {time.perf_counter() - t0:.0f}s", flush=True)
    out = {}
    for T in temps:
        rng, t0 = np.random.default_rng(seed), time.perf_counter()
        seq = np.stack([p for p, _ in prompts])
        done = np.zeros(len(seq), bool)
        for _ in range(max_len - seq.shape[1]):
            lp = lm.kn_next_logprob(seq[:, -(order - 1):]) / T
            nxt = np.argmax(lp + rng.gumbel(size=lp.shape), axis=1)  # Gumbel-max = sampling
            seq = np.concatenate([seq, nxt[:, None]], axis=1)
            done |= nxt == data.EOT_ID
            if done.all():
                break
        out[f"kn{order}@{T:g}"] = [cut(r, data.EOT_ID) for r in seq[:, len(prompts[0][0]):]]
        print(f"kn{order}@{T:g} {time.perf_counter() - t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def judge_nll(judge, prompt_texts, cont_texts, dev):
    """Per sample: judge NLL (nats) of the continuation given '<eos>' + prompt, and its bytes.

    prompt + continuation is tokenized as one string (separate tokenization made 92 of 1,700
    sequences in report 007 differ from the joint one). Scored are the tokens that start at or
    after the prompt's end; bytes are those of the text those tokens cover, so a token that
    straddles the boundary or text cut at the judge's context limit isn't counted.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGES[judge])
    m = AutoModelForCausalLM.from_pretrained(JUDGES[judge]).to(dev).eval()
    max_ctx = getattr(m.config, "max_position_embeddings", None) or m.config.n_positions
    nll, nbytes = [], []
    for p, c in zip(prompt_texts, cont_texts):
        text = p + c
        enc = tok(text, return_offsets_mapping=True)
        ids, offs = [tok.eos_token_id] + enc.input_ids[:max_ctx - 1], enc.offset_mapping[:max_ctx - 1]
        lp = F.log_softmax(m(torch.tensor([ids], device=dev)).logits[0, :-1].float(), -1)
        tgt = torch.tensor(ids[1:], device=dev)
        tok_nll = -lp[torch.arange(len(tgt)), tgt]
        keep = [i for i, (a, _) in enumerate(offs) if a >= len(p)]
        nll.append(tok_nll[keep].sum().item() if keep else 0.0)
        nbytes.append(len(text[offs[keep[0]][0]:offs[keep[-1]][1]].encode("utf-8")) if keep else 0)
    del m
    return nll, nbytes


def write_blind(n_pairs, systems, samples, prompts, decode, seed):
    rng = np.random.default_rng(seed + 1)
    d = RUN_DIR / "blind"
    d.mkdir(exist_ok=True)
    md, key = ["# Blind pairs\n", "Which continuation is better (coherent and not predictable)? "
               "In votes.txt write one line per pair: `<pair> A`, `<pair> B` or `<pair> =`.\n"], {}
    for k in range(1, n_pairs + 1):
        i = int(rng.integers(len(prompts)))
        s1, s2 = rng.choice(systems, 2, replace=False)
        key[k] = {"A": str(s1), "B": str(s2), "prompt": i}
        md.append(f"## Pair {k}\n\n**Prompt:** {decode(prompts[i][0][1:])}\n")
        for lab, s in [("A", s1), ("B", s2)]:
            md.append(f"**{lab}:** ...{decode(samples[s][i][0])}\n")
    (d / "pairs.md").write_text("\n".join(md), encoding="utf-8")
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print("wrote", d / "pairs.md", flush=True)


def score_votes(path):
    key = json.loads((Path(path).parent / "key.json").read_text())
    tally = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        k, v = line.split()
        a, b = key[k]["A"], key[k]["B"]
        for s in (a, b):
            tally.setdefault(s, {"win": 0, "loss": 0, "tie": 0})
        if v == "=":
            tally[a]["tie"] += 1
            tally[b]["tie"] += 1
        else:
            w, l = (a, b) if v.upper() == "A" else (b, a)
            tally[w]["win"] += 1
            tally[l]["loss"] += 1
    for s, t in sorted(tally.items(), key=lambda x: -(x[1]["win"] + 0.5 * x[1]["tie"]) / max(1, sum(x[1].values()))):
        n = sum(t.values())
        print(f"{s:16s} n={n:3d} score={(t['win'] + 0.5 * t['tie']) / n:.2f} {t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["d512_l8"])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.3])
    ap.add_argument("--kn", action="store_true", help="also sample KN-5 (counts take ~3 min, 14 GB)")
    ap.add_argument("--kn-temps", type=float, nargs="+", default=[0.7, 1.0])
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--prompt-split", choices=["val_unseen", "val"], default="val_unseen",
                    help="val reproduces report 007")
    ap.add_argument("--prompt-tokens", type=int, default=12)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--novelty-n", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--judges", nargs="*", default=list(JUDGES))
    ap.add_argument("--blind", type=int, default=40, help="number of blind pairs (0 = none)")
    ap.add_argument("--blind-systems", nargs="*", default=["real", "d512_l8@0.8", "d512_l8@1", "kn5@1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--score-votes")
    args = ap.parse_args()
    if args.score_votes:
        return score_votes(args.score_votes)
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(data.tok_dir(V) / "tokenizer.json"))
    decode = lambda ids: bpe.decode([int(t) for t in ids if t != data.EOT_ID])
    torch.backends.cuda.matmul.allow_tf32 = True
    t_start = time.perf_counter()
    fit = data.load_tokens("fit", V)
    # report 007 used all of val; 34 of its 100 prompts' stories are exact copies of fit stories
    val = data.load_unseen("val", V)[0] if args.prompt_split == "val_unseen" else data.load_tokens("val", V)
    prompts = pick_prompts(val, args.n_prompts, args.prompt_tokens, args.seed)
    samples = {"real": [(c, True) for _, c in prompts]}
    steps = {}
    for name in args.models:
        s, steps[name] = sample_gpt(name, prompts, args.temps, args.max_len, args.device, args.seed)
        samples |= s
    if args.kn:
        samples |= sample_kn(fit, prompts, args.kn_temps, args.max_len, args.seed)

    t0 = time.perf_counter()
    queries = {n: np.unique(np.concatenate([cont_grams(p, c, n) for s in samples.values()
                                            for (p, _), (c, _) in zip(prompts, s)])) for n in args.novelty_n}
    seen = {n: found_in(fit, q, n) for n, q in queries.items()}
    print(f"novelty pass {time.perf_counter() - t0:.0f}s", flush=True)
    p_text = [decode(p[1:]) for p, _ in prompts]
    c_text = {s: [decode(c) for c, _ in v] for s, v in samples.items()}
    names = list(samples)
    judged, judged_bytes = {}, {}
    for j in args.judges:
        t0 = time.perf_counter()
        flat, fb = judge_nll(j, p_text * len(names), [t for s in names for t in c_text[s]], args.device)
        judged[j] = {s: flat[k * len(prompts):(k + 1) * len(prompts)] for k, s in enumerate(names)}
        judged_bytes[j] = {s: fb[k * len(prompts):(k + 1) * len(prompts)] for k, s in enumerate(names)}
        print(f"judge {j} {time.perf_counter() - t0:.0f}s", flush=True)

    table, rows = {}, []
    for s in names:
        conts = [c[:-1] if fin else c for c, fin in samples[s]]  # drop the EOT
        r = {"finished": float(np.mean([f for _, f in samples[s]])), "mean_tokens": float(np.mean([len(c) for c in conts]))}
        for n in args.novelty_n:
            g = [cont_grams(p, c, n) for (p, _), c in zip(prompts, conts)]
            allg = np.concatenate(g)
            r[f"novelty_{n}"] = float(1 - seen[n][np.searchsorted(queries[n], allg)].mean()) if len(allg) else None
        r |= {f"distinct_{n}": distinct(conts, n) for n in (1, 2, 4)}
        r["rep_4"] = float(np.mean([rep(c) for c in conts]))
        for j in args.judges:
            r[f"judge_{j}_nats_byte"] = sum(judged[j][s]) / max(1, sum(judged_bytes[j][s]))
        table[s] = r
        for k, ((c, fin), t) in enumerate(zip(samples[s], c_text[s])):
            rows.append({"system": s, "prompt": k, "finished": fin, "tokens": c.tolist(), "text": t,
                         **{f"judge_{j}_nll": judged[j][s][k] for j in args.judges}})
    cols = list(next(iter(table.values())))
    print("system".ljust(16) + " ".join(c[:14].rjust(14) for c in cols))
    for s, r in table.items():
        print(s.ljust(16) + " ".join(f"{v:14.4f}" for v in r.values()))

    tag = f"_{args.tag}" if args.tag else ""
    with open(RUN_DIR / f"samples{tag}.jsonl", "w", encoding="utf-8") as f:
        for k, t in enumerate(p_text):
            f.write(json.dumps({"system": "prompt", "prompt": k, "text": t}) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    out = {"env": env_info(args.device), "args": vars(args), "checkpoint_steps": steps,
           "n_novelty_queries": {n: int(len(q)) for n, q in queries.items()}, "table": table,
           "total_s": time.perf_counter() - t_start}
    (RUN_DIR / f"samples{tag}.json").write_text(json.dumps(out, indent=2, default=float))
    if args.blind:
        write_blind(args.blind, [s for s in args.blind_systems if s in samples], samples, prompts, decode, args.seed)


if __name__ == "__main__":
    main()
