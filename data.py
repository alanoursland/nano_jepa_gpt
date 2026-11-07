"""TinyStories loading, BPE tokenizer, fixed splits, cached token streams.

Splits (fixed, deterministic):
  fit  = HF train[0 : N - n_tune]      (everything is fit on this)
  tune = HF train[N - n_tune : N]      (all hyperparameter choices)
  val  = HF validation (official)      (reported numbers only)

Each split is one token stream: EOT s_1 EOT s_2 ... EOT s_n EOT.
Every position after the first is a prediction target, so EOT (end of story)
is predicted too. Contexts may contain EOT; that is how "start of story" is seen.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
HF_CACHE = DATA_DIR / "hf"
EOT = "<|endoftext|>"
EOT_ID = 0


def tok_dir(vocab_size):
    return DATA_DIR / f"tok{vocab_size}"


def load_split_texts(split, n_tune=20_000):
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", cache_dir=str(HF_CACHE))
    if split == "val":
        return ds["validation"]["text"]
    train = ds["train"]
    n = len(train)
    if split == "fit":
        return train.select(range(0, n - n_tune))["text"]
    if split == "tune":
        return train.select(range(n - n_tune, n))["text"]
    raise ValueError(split)


def train_tokenizer(texts, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator((t.strip() for t in texts), trainer=trainer, length=len(texts))
    assert tok.token_to_id(EOT) == EOT_ID
    return tok


def encode_stream(tok, texts, batch=20_000):
    parts = []
    n_bytes = 0
    for i in range(0, len(texts), batch):
        chunk = [t.strip() for t in texts[i:i + batch]]
        n_bytes += sum(len(t.encode("utf-8")) for t in chunk)
        for enc in tok.encode_batch(chunk):
            parts.append(np.array([EOT_ID] + enc.ids, dtype=np.uint16))
    parts.append(np.array([EOT_ID], dtype=np.uint16))
    return np.concatenate(parts), n_bytes


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def prepare(vocab_size=4096, n_tune=20_000):
    d = tok_dir(vocab_size)
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    from tokenizers import Tokenizer
    meta = {"vocab_size": vocab_size, "n_tune": n_tune, "splits": {}}
    t0 = time.perf_counter()
    fit_texts = load_split_texts("fit", n_tune)
    tok_path = d / "tokenizer.json"
    if not tok_path.exists():
        train_tokenizer(fit_texts, vocab_size).save(str(tok_path))
    meta["tokenizer_train_s"] = time.perf_counter() - t0
    meta["tokenizer_sha"] = file_sha(tok_path)
    tok = Tokenizer.from_file(str(tok_path))
    for split in ["fit", "tune", "val"]:
        t0 = time.perf_counter()
        texts = fit_texts if split == "fit" else load_split_texts(split, n_tune)
        ids, n_bytes = encode_stream(tok, texts)
        np.save(d / f"{split}.npy", ids)
        meta["splits"][split] = {"stories": len(texts), "tokens": int(ids.size),
                                 "targets": int(ids.size - 1), "text_bytes": n_bytes,
                                 "encode_s": time.perf_counter() - t0}
        print(split, meta["splits"][split], flush=True)
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_tokens(split, vocab_size=4096):
    return np.load(tok_dir(vocab_size) / f"{split}.npy")


def load_meta(vocab_size=4096):
    return json.loads((tok_dir(vocab_size) / "meta.json").read_text())


def story_bounds(stream):
    """(start, end) of every story: stream[start:end] is its tokens, stream[end] its closing EOT."""
    b = np.flatnonzero(stream == EOT_ID)
    return [(a + 1, z) for a, z in zip(b[:-1], b[1:])]


def unseen_mask(split, vocab_size=4096):
    """Per story of `split`: True if its exact token sequence never occurs as a story in fit.

    About 30% of val (and 28% of tune) stories are exact copies of fit stories (report 008).
    """
    path = tok_dir(vocab_size) / f"{split}_unseen_mask.npy"
    if path.exists():
        return np.load(path)
    key = lambda s, a, z: hashlib.blake2b(s[a:z].tobytes(), digest_size=12).digest()
    fit = load_tokens("fit", vocab_size)
    seen = {key(fit, a, z) for a, z in story_bounds(fit)}
    s = load_tokens(split, vocab_size)
    mask = np.array([key(s, a, z) not in seen for a, z in story_bounds(s)])
    np.save(path, mask)
    return mask


def load_unseen(split, vocab_size=4096):
    """Token stream of the stories of `split` that are not in fit (EOT s_1 EOT ... EOT), and its text bytes."""
    s, mask = load_tokens(split, vocab_size), unseen_mask(split, vocab_size)
    keep = [b for b, m in zip(story_bounds(s), mask) if m]
    stream = np.concatenate([np.zeros(1, s.dtype)] + [s[a:z + 1] for a, z in keep])
    meta_path = tok_dir(vocab_size) / f"{split}_unseen_meta.json"
    if not meta_path.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_dir(vocab_size) / "tokenizer.json"))
        n_bytes = sum(len(tok.decode(s[a:z].tolist()).encode("utf-8")) for a, z in keep)
        meta_path.write_text(json.dumps({"stories": len(keep), "tokens": int(stream.size),
                                         "targets": int(stream.size - 1), "text_bytes": n_bytes}))
    return stream, json.loads(meta_path.read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--n-tune", type=int, default=20_000)
    args = ap.parse_args()
    print(json.dumps(prepare(args.vocab_size, args.n_tune), indent=2))
