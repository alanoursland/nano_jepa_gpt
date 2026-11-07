import numpy as np

from sample_eval import cont_grams, found_in, gram_hashes


def test_found_in_matches_brute_force_across_chunks():
    rng = np.random.default_rng(0)
    stream = rng.integers(0, 5, size=3000).astype(np.uint16)
    for n in [2, 4, 8]:
        grams = {tuple(stream[i:i + n]) for i in range(len(stream) - n + 1)}
        cand = [tuple(rng.integers(0, 5, size=n)) for _ in range(300)] + list(grams)[:50]
        h = np.array([gram_hashes(np.array(c), n)[0] for c in cand], np.uint64)
        q, inv = np.unique(h, return_inverse=True)
        hit = found_in(stream, q, n, chunk=97)  # small chunks: n-grams straddling chunk edges
        assert all(hit[inv[k]] == (c in grams) for k, c in enumerate(cand))


def test_cont_grams_only_inside_continuation_and_without_eot():
    prompt, cont = np.array([0, 5, 6, 7]), np.array([8, 9, 0])
    got = cont_grams(prompt, cont, 3)
    want = [gram_hashes(np.array(g), 3)[0] for g in [(6, 7, 8), (7, 8, 9)]]  # (8, 9, 0) has EOT
    assert list(got) == want
    assert len(cont_grams(prompt, np.array([0]), 8)) == 0
