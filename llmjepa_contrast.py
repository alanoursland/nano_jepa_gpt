"""Exploratory contrast set for report 010: paired stories whose two candidate summaries share their words.

  python llmjepa_contrast.py --check    # inventories and lengths; writes the review file; scores nothing
  python llmjepa_contrast.py --score    # -> runs/011/contrast_scores_v0.json, copied to reports/010-data/
  python llmjepa_contrast.py --loglik   # -> runs/011/contrast_loglik_v0.json, copied to reports/010-data/
  python llmjepa_contrast.py --score --out tag --ckpts a b   # other checkpoints; --ckpts last

Reads reports/010-data/contrast_v0.json. Each group has summaries a and b and stories a and b, where
story x's correct summary is summary x. --check compares the two summaries' word and BPE token
inventories, with the "\\nSummary: " prefix used in training, and renders contrast_v0_review.md.

--score, with the rules fixed before any result was seen (report 010):
- Each story is compared with its group's two summaries, a then b. The margin is the cosine with the
  correct summary minus the cosine with the incorrect one, in float64.
- Raw cosine, and centered cosine with means from the fixed 1,024 held-out tune pairs of
  llmjepa_diag.py, one mean per model, view and read-out. Never centered within a question.
- An exact tie gets half credit and is counted. Not the pessimistic convention of retrieval ranks.
- Reported for all 30 stories, the 26 in token-identical groups, the 4 in near-match groups, and each
  category. A group is both-correct only if both its stories have margin > 0; the stories are paired
  observations, and a fixed preference for one candidate can't get both.
- A development set: identical token inventories are not identical token sequences, and opposing
  first-mention order defeats only that one shortcut.

--loglik, a candidate positive control: the summed log-probability of each candidate's tokens,
through its terminating EOT, given EOT + story + "\\nSummary:". As in training, the space after the
colon belongs to the candidate's first token. Margins, ties, categories and groups as above; also
per candidate token, as a sensitivity check for the near-match stories, whose lengths differ.
"""
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import data
from gpt import GPT, GPTConfig
from instruct import SUMMARY_PREFIX
from llmjepa import PredTokens, eligible_pairs
from llmjepa_diag import K, N_PAIRS, PAIR_SEED, PRED_SEED, embed
from llmjepa_lexical import bags

ROOT = Path(__file__).resolve().parent
SET = ROOT / "reports" / "010-data" / "contrast_v0.json"
SET_SHA256 = "fd57a1e9502588b461394ceab2a4a8646d6e15818c02cbbd31af29b0671f49fc"  # the reviewed file
CHECKPOINTS = ["e0paired_s0_traj@2000", "llmjepa_l1_s0_traj@2000", "llmjepa_sg_l1_s0@2000", "vol_w0.01_s0@2000"]
LOGLIK_CHECKPOINTS = {
    "step_2000": (2000, [f"{a}@2000" for a in ("e0paired_s0_traj", "e0paired_s1", "e0paired_s2", "llmjepa_l1_s0_traj", "llmjepa_l1_s1", "llmjepa_l1_s2",
                                               "llmjepa_sg_l1_s0", "llmjepa_sg_l1_s1", "llmjepa_sg_l1_s2", "vol_w0.01_s0")]),
    "full_epoch": (17217, [f"{a}_s{s}" for a in ("e0paired", "llmjepa_l1", "llmjepa_sg_l1") for s in range(3)]),
}
WORD = re.compile(r"[A-Za-z']+")


def diff(x, y):
    """The items in x beyond y and in y beyond x, as sorted lists; both empty means the same inventory."""
    return sorted((x - y).elements()), sorted((y - x).elements())


def inventories(g, tok):
    a, b = g["summaries"]["a"], g["summaries"]["b"]
    t = lambda s: Counter(tok.encode(SUMMARY_PREFIX + s).tokens)
    return {"words": diff(Counter(WORD.findall(a)), Counter(WORD.findall(b))), "tokens": diff(t(a), t(b))}


def lengths(g, tok):
    return {x: len(tok.encode(g["stories"][x]).ids) for x in "ab"}


def describe(pair):
    return "identical" if pair == ([], []) else f"differs: a has {pair[0] or 'nothing extra'}, b has {pair[1] or 'nothing extra'}"


def render(s, tok):
    out = [f"# Contrast set {s['version']}", "",
           "Generated from `contrast_v0.json` by `llmjepa_contrast.py --check`.", "",
           "Story (a)'s correct summary is (a), and story (b)'s correct summary is (b), so always preferring one candidate gets exactly half of a group.", "",
           "`Story order` says whether the name or event mentioned first in the story is also first in the correct summary. Where it opposes, copying the story's surface order picks the wrong summary.", ""]
    for g in s["groups"]:
        inv, n = inventories(g, tok), lengths(g, tok)
        out += [f"## {g['id']} ({g['category']})", "", f"**Distinction:** {g['distinction']}.", "",
                f"**Story order:** {g['story_order']}. **Summary words:** {describe(inv['words'])}. **Summary tokens:** {describe(inv['tokens'])}.", ""]
        for x in "ab":
            y = "b" if x == "a" else "a"
            out += [f"**Story ({x})** ({n[x]} tokens): {g['stories'][x]}", "",
                    f"- Correct: {g['summaries'][x]}", f"- Incorrect: {g['summaries'][y]}", f"- Why incorrect: {g['wrong_because'][x]}", ""]
        out += [f"**Flag:** {f}" for f in g["flags"]] + ([""] if g["flags"] else [])
    return "\n".join(out)


def mini_stream(groups, tok):
    """A stream in the layout of *_paired.npy: row 2g is group g's story a with summary a, row 2g + 1 story b with summary b."""
    ids, p = [0], {k: [] for k in ("story_lo", "story_hi", "sum_lo", "sum_hi")}
    for g in groups:
        for x in "ab":
            for lo, hi, text in (("story_lo", "story_hi", g["stories"][x]), ("sum_lo", "sum_hi", SUMMARY_PREFIX + g["summaries"][x])):
                p[lo].append(len(ids))
                ids += tok.encode(text).ids
                p[hi].append(len(ids))
                ids.append(0)
    return np.array(ids, np.int64), {k: np.array(v) for k, v in p.items()}


def cosines(P, Q, mp=0.0, mq=0.0):
    """(cosine with the correct summary, cosine with the group's other summary) per story, after subtracting fixed means."""
    P, Q = F.normalize(P.double() - mp, dim=1), F.normalize(Q.double() - mq, dim=1)
    i = torch.arange(len(P))
    return (P[i] * Q[i]).sum(1), (P[i] * Q[i ^ 1]).sum(1)


def subset(m, idx):
    m = m[idx]
    return {"n": len(m), "accuracy": ((m > 0).double() + 0.5 * (m == 0).double()).mean().item(),
            "ties": int((m == 0).sum()), "mean_margin": m.mean().item()}


def group_outcomes(m, idx):
    """Over groups g: both stories correct, both incorrect, or split (one correct, or any tie)."""
    a, b = (m[[2 * g + j for g in idx]] for j in (0, 1))
    both, neither = int(((a > 0) & (b > 0)).sum()), int(((a < 0) & (b < 0)).sum())
    return {"n_groups": len(idx), "both_correct": both, "both_incorrect": neither, "split_or_tied": len(idx) - both - neither}


def summarize(correct, wrong, groups, exact):
    m, out = correct - wrong, {}
    g_all = list(range(len(groups)))
    named = {"all": g_all, "exact": [g for g in g_all if exact[g]], "near": [g for g in g_all if not exact[g]]}
    for c in dict.fromkeys(g["category"] for g in groups):
        named[c] = [g for g in g_all if groups[g]["category"] == c]
    for name, gs in named.items():
        out[name] = {**subset(m, [i for g in gs for i in (2 * g, 2 * g + 1)]), **group_outcomes(m, gs)}
    margins = {f"{g['id']}{x}": m[2 * n + j].item() for n, g in enumerate(groups) for j, x in enumerate("ab")}
    out["margins"], out["errors"] = margins, {k: v for k, v in margins.items() if v <= 0}
    return out


def candidate_ids(summary, tok):
    """The tokens after "\\nSummary:" plus the terminating EOT; the following space is part of the first token."""
    head, ids = tok.encode(SUMMARY_PREFIX.rstrip(" ")).ids, tok.encode(SUMMARY_PREFIX + summary).ids
    assert ids[:len(head)] == head, summary
    return ids[len(head):] + [0]


@torch.no_grad()
def continuation_logprob(m, context, cand):
    """Summed log-probability of cand given context, each token predicted from everything before it."""
    device = next(m.parameters()).device
    x = torch.tensor([context + cand[:-1]], device=device)
    lp = F.log_softmax(m(x)[0, len(context) - 1:].double(), -1)
    return lp.gather(1, torch.tensor(cand, device=device)[:, None]).sum().item()


def loglik_scores(m, groups, exact, tok):
    head, sc, sw, nc, nw = tok.encode(SUMMARY_PREFIX.rstrip(" ")).ids, [], [], [], []
    for g, same in zip(groups, exact):
        cand = {x: candidate_ids(g["summaries"][x], tok) for x in "ab"}
        assert not same or len(cand["a"]) == len(cand["b"]), g["id"]
        for x, y in ("ab", "ba"):
            context = [0] + tok.encode(g["stories"][x]).ids + head
            sc.append(continuation_logprob(m, context, cand[x])), sw.append(continuation_logprob(m, context, cand[y]))
            nc.append(len(cand[x])), nw.append(len(cand[y]))
    sc, sw, nc, nw = (torch.tensor(v, dtype=torch.float64) for v in (sc, sw, nc, nw))
    return {"sum": summarize(sc, sw, groups, exact), "per_token": summarize(sc / nc, sw / nw, groups, exact)}


def loglik(s, tok, checkpoints=LOGLIK_CHECKPOINTS):
    assert hashlib.sha256(SET.read_bytes()).hexdigest() == SET_SHA256, "contrast_v0.json differs from the reviewed file"
    groups = s["groups"]
    exact = [inventories(g, tok)["tokens"] == ([], []) for g in groups]
    out = {"settings": {"set_sha256": SET_SHA256, "checkpoints": checkpoints, "n_exact_groups": sum(exact),
                        "context": 'EOT + story + "\\nSummary:"', "continuation": "candidate tokens + EOT"}}
    for duration, (step, names) in checkpoints.items():
        for name in names:
            ck = torch.load(ROOT / "runs" / "011" / f"{name}.pt", map_location="cpu", weights_only=False)
            assert ck["step"] == step, (name, ck["step"])
            m = GPT(GPTConfig(**ck["cfg"])).to(0).eval()
            m.load_state_dict(ck["model"])
            out[f"{duration}/{name}"] = loglik_scores(m, groups, exact, tok)
    return out


def score(s, tok, checkpoints=CHECKPOINTS):
    assert hashlib.sha256(SET.read_bytes()).hexdigest() == SET_SHA256, "contrast_v0.json differs from the reviewed file"
    groups = s["groups"]
    exact = [inventories(g, tok)["tokens"] == ([], []) for g in groups]
    stream, pairs = mini_stream(groups, tok)
    rows = np.arange(2 * len(groups))
    d = data.tok_dir(4096)
    cal_stream, cal_pairs = np.load(d / "tune_paired.npy"), dict(np.load(d / "tune_pairs.npz"))
    ok = eligible_pairs(cal_pairs, len(cal_stream), K, 512, end=True)
    ok = ok[cal_pairs["unseen"][ok] & cal_pairs["summary_unseen"][ok]]
    cal = ok[np.random.default_rng(PAIR_SEED).choice(len(ok), N_PAIRS, replace=False)]
    out = {"settings": {"set_sha256": SET_SHA256, "checkpoints": checkpoints, "n_exact_groups": sum(exact),
                        "calibration": f"tune, {N_PAIRS} held-out pairs, seed {PAIR_SEED}"}}

    def both(P, Q, mp, mq):
        return {"raw": summarize(*cosines(P, Q), groups, exact), "centered": summarize(*cosines(P, Q, mp, mq), groups, exact)}

    S, M = bags(cal_stream, cal_pairs["story_lo"], cal_pairs["story_hi"], cal, 4096), bags(cal_stream, cal_pairs["sum_lo"], cal_pairs["sum_hi"], cal, 4096)
    idf = np.log((2 * N_PAIRS + 1) / ((S > 0).sum(0) + (M > 0).sum(0) + 1)) + 1
    tens = lambda X: torch.from_numpy(np.asarray(X * idf, np.float64))
    P, Q = (tens(bags(stream, pairs[lo], pairs[hi], rows, 4096)) for lo, hi in (("story_lo", "story_hi"), ("sum_lo", "sum_hi")))
    out["tfidf"] = both(P, Q, tens(S).mean(0), tens(M).mean(0))

    for name in checkpoints:
        ck = torch.load(ROOT / "runs" / "011" / f"{name}.pt", map_location="cpu", weights_only=False)
        m = GPT(GPTConfig(**ck["cfg"])).to(0).eval()
        m.load_state_dict(ck["model"])
        trained = "aux" in ck
        assert not trained or ck["args"].get("jepa_read") == "end", name
        torch.manual_seed(PRED_SEED)
        pred = PredTokens(384, K).to(0)
        if trained:
            pred.load_state_dict(ck["aux"])
        views = lambda st, pr, r: (lambda a, b: (a[0].cpu().double(), b[0].cpu().double(), b[2].cpu().double()))(embed(m, pred, st, pr, r, K, True), embed(m, pred, st, pr, r, 0, True))
        Pc, Ec, Qc = views(cal_stream, cal_pairs, cal)
        P, E, Q = views(stream, pairs, rows)
        out[name] = {"pred_trained": trained, "pred": both(P, Q, Pc.mean(0), Qc.mean(0)), "eot": both(E, Q, Ec.mean(0), Qc.mean(0))}
    return out


def main():
    s = json.loads(SET.read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(data.tok_dir(4096) / "tokenizer.json"))
    if "--score" in sys.argv or "--loglik" in sys.argv:
        is_score = "--score" in sys.argv
        names = sys.argv[sys.argv.index("--ckpts") + 1:] if "--ckpts" in sys.argv else None  # full-epoch names; must come last
        suffix = "_" + sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ""
        if is_score:
            out = score(s, tok, names) if names else score(s, tok)
        else:
            out = loglik(s, tok, {"full_epoch": (17217, names)}) if names else loglik(s, tok)
        path = ROOT / "runs" / "011" / f"contrast_{'scores' if is_score else 'loglik'}_v0{suffix}.json"
        path.write_text(json.dumps(out, indent=1))
        shutil.copy(path, ROOT / "reports" / "010-data" / path.name)
        print("wrote", path)
        return
    assert "--check" in sys.argv, "use --check, --score or --loglik"
    ids = [g["id"] for g in s["groups"]]
    assert len(set(ids)) == len(ids)
    for g in s["groups"]:
        assert g["summaries"]["a"] != g["summaries"]["b"] and g["stories"]["a"] != g["stories"]["b"], g["id"]
        inv, n = inventories(g, tok), lengths(g, tok)
        print(f"{g['id']:3s} {g['story_order']:8s} tokens {n['a']:3d}/{n['b']:3d} | words {describe(inv['words'])} | tokens {describe(inv['tokens'])}")
    print(len(ids), "groups,", 2 * len(ids), "stories;", sum(g["story_order"] == "opposes" for g in s["groups"]), "groups oppose the story's order")
    (SET.parent / "contrast_v0_review.md").write_text(render(s, tok), encoding="utf-8")


if __name__ == "__main__":
    main()
