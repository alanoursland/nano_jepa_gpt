"""TinyStoriesInstruct (roneneldan/TinyStoriesInstruct): parse records and match them to our splits.

  python instruct.py              # -> runs/011/coverage.json
  python instruct.py --prepare    # -> data/tok4096/fit_paired.npy, fit_pairs.npz (report 010)
  python instruct.py --prepare tune val    # held-out pairs for alignment evaluation

Files: data/instruct/TinyStories-Instruct-{train,valid}.txt, downloaded from the HF repo. Records
are separated by EOT; each is a set of "Name: value" fields in varying order (Features, Words,
Random sentence, Summary, Story). Story is multi-line and runs until the next field line or the
end of the record. Some records have no Story (instruction-only fragments); they are counted.
"""
import argparse
import collections
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

import data

ROOT = Path(__file__).resolve().parent
FILES = {"train": data.DATA_DIR / "instruct" / "TinyStories-Instruct-train.txt",
         "valid": data.DATA_DIR / "instruct" / "TinyStories-Instruct-valid.txt"}
FIELDS = ["Features", "Words", "Random sentence", "Summary", "Story"]
FIELD_RE = re.compile(r"^(Features|Words|Random sentence|Summary|Story):[ ]?(.*)$")


def parse_record(text):
    """{field: value}, plus "_order": the field names in order. Lines before the first field go to "_pre"."""
    rec, order, cur = {}, [], "_pre"
    buf = collections.defaultdict(list)
    for line in text.split("\n"):
        m = FIELD_RE.match(line)
        if m:
            cur = m.group(1)
            order.append(cur)
            if m.group(2):
                buf[cur].append(m.group(2))
        else:
            buf[cur].append(line)
    for k, v in buf.items():
        s = "\n".join(v).strip()
        if s:
            rec[k] = s
    rec["_order"] = order
    return rec


def records(split):
    text = FILES[split].read_text(encoding="utf-8")
    for chunk in text.split(data.EOT):
        if chunk.strip():
            yield parse_record(chunk)


def key(story):
    """Exact-match key: whitespace-normalized story text."""
    return hashlib.sha1(" ".join(story.split()).encode("utf-8")).hexdigest()


SUMMARY_PREFIX = "\nSummary: "


def prepare_paired(split="fit", vocab_size=4096):
    """The paired stream of one of our splits: its token stream with "\\nSummary: <summary>" after
    every story that has one (93% of fit). Story tokens are copied from <split>.npy, so they are
    exactly E0's; only the summary part is tokenized (on its own, so the boundary can't merge into
    story tokens).

    <split>_pairs.npz holds, per paired story, offsets into the paired stream: story tokens are
    stream[story_lo:story_hi] (stream[story_lo - 1] is the EOT before it) and the summary part is
    stream[sum_lo:sum_hi]. A story's summary comes from any instruct record (train or valid file)
    with the same story text; the first record wins if there are several. For tune and val there is
    also `unseen`: True if the story has no exact copy in fit (`data.unseen_mask`), and
    `summary_unseen`: True if the summary's token sequence occurs as no fit pair's summary. Held-out
    alignment is evaluated on pairs with both (`held_out`), since fit trains on its summaries.
    """
    from tokenizers import Tokenizer
    d = data.tok_dir(vocab_size)
    t0 = time.perf_counter()
    summary = {}
    for f in ["train", "valid"]:
        for rec in records(f):
            if "Story" in rec and "Summary" in rec:
                summary.setdefault(key(rec["Story"]), rec["Summary"])
    texts = data.load_split_texts(split)
    fit = data.load_tokens(split, vocab_size)
    bounds = data.story_bounds(fit)
    assert len(bounds) == len(texts)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    which = [i for i, t in enumerate(texts) if key(t) in summary]
    sum_ids = {}
    for a in range(0, len(which), 20_000):
        chunk = which[a:a + 20_000]
        for i, enc in zip(chunk, tok.encode_batch([SUMMARY_PREFIX + summary[key(texts[i])] for i in chunk])):
            sum_ids[i] = np.array(enc.ids, dtype=np.uint16)
    parts, pos = [np.zeros(1, np.uint16)], 1
    cols = {k: [] for k in ["story_lo", "story_hi", "sum_lo", "sum_hi"]}
    unseen = data.unseen_mask(split, vocab_size) if split != "fit" else None
    if unseen is not None:
        assert len(unseen) == len(bounds)
        cols["unseen"], cols["summary_unseen"] = [], []
        fs, fp = np.load(d / "fit_paired.npy"), np.load(d / "fit_pairs.npz")
        fit_summaries = {fs[a:b].tobytes() for a, b in zip(fp["sum_lo"], fp["sum_hi"])}
    for i, (lo, hi) in enumerate(bounds):
        parts.append(fit[lo:hi])
        s_lo, s_hi = pos, pos + hi - lo
        pos = s_hi
        if i in sum_ids:
            parts.append(sum_ids[i])
            for k, v in zip(["story_lo", "story_hi", "sum_lo", "sum_hi"], [s_lo, s_hi, pos, pos + len(sum_ids[i])]):
                cols[k].append(v)
            if unseen is not None:
                cols["unseen"].append(bool(unseen[i]))
                cols["summary_unseen"].append(sum_ids[i].tobytes() not in fit_summaries)
            pos += len(sum_ids[i])
        parts.append(np.zeros(1, np.uint16))
        pos += 1
    stream = np.concatenate(parts)
    assert stream.size == pos
    np.save(d / f"{split}_paired.npy", stream)
    np.savez(d / f"{split}_pairs.npz", **{k: np.array(v, dtype=bool if "unseen" in k else np.int64) for k, v in cols.items()})
    info = {f"{split}_stories": len(bounds), "paired_stories": len(which), f"{split}_tokens": int(fit.size),
            "paired_tokens": int(stream.size), "summary_tokens": int(sum(len(v) for v in sum_ids.values())),
            "prepare_s": time.perf_counter() - t0}
    if unseen is not None:
        held = [a and b for a, b in zip(cols["unseen"], cols["summary_unseen"])]
        info |= {"unseen_stories": int(unseen.sum()), "paired_unseen_stories": int(sum(cols["unseen"])),
                 "paired_summary_unseen": int(sum(cols["summary_unseen"])), "held_out_pairs": int(sum(held))}
    (d / f"{split}_paired_meta.json").write_text(json.dumps(info, indent=1))
    print(info)
    return info


def main():
    ours = {name: {key(s) for s in data.load_split_texts(name)} for name in ["fit", "tune", "val"]}
    out = {"our_split_sizes": {k: len(v) for k, v in ours.items()}, "instruct": {}}
    for split in ["valid", "train"]:
        n, fields, orders, match, dup = 0, collections.Counter(), collections.Counter(), collections.Counter(), 0
        seen = set()
        summary_after_story = 0
        for rec in records(split):
            n += 1
            fields.update(k for k in rec if not k.startswith("_"))
            orders[" > ".join(rec["_order"])] += 1
            if "Story" not in rec:
                continue
            o = rec["_order"]
            if "Summary" in o and o.index("Summary") > o.index("Story"):
                summary_after_story += 1
            k = key(rec["Story"])
            dup += k in seen
            seen.add(k)
            hits = [name for name, s in ours.items() if k in s]
            match["+".join(hits) or "none"] += 1
        out["instruct"][split] = {"records": n, "with_field": dict(fields), "summary_after_story": summary_after_story,
                                  "duplicate_stories": dup, "matches_our_split": dict(match),
                                  "top_orders": orders.most_common(12)}
        print(split, json.dumps(out["instruct"][split], indent=1), flush=True)
    d = ROOT / "runs" / "011"
    d.mkdir(parents=True, exist_ok=True)
    (d / "coverage.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", nargs="*", default=None, help="splits to pair (default: fit)")
    a = ap.parse_args()
    if a.prepare is not None:
        for split in a.prepare or ["fit"]:
            prepare_paired(split)
    else:
        main()
