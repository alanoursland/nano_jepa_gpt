import numpy as np
import torch

from llmjepa_contrast import candidate_ids, continuation_logprob, cosines, mini_stream, summarize


class Tok:
    def encode(self, text):
        return type("E", (), {"ids": [len(w) + 1 for w in text.split()]})()


GROUPS = [{"id": "A", "category": "x", "summaries": {"a": "b c", "b": "c b"}, "stories": {"a": "dd e", "b": "e dd"}},
          {"id": "B", "category": "y", "summaries": {"a": "b", "b": "c c"}, "stories": {"a": "f", "b": "ff"}}]


def result(margins):
    m = torch.tensor(margins, dtype=torch.float64)
    return summarize(m, torch.zeros_like(m), GROUPS, [True, False])


def test_tie_gets_half_credit_and_is_counted():
    r = result([0.0, 0.0, 1.0, -1.0])
    assert r["exact"]["accuracy"] == 0.5 and r["exact"]["ties"] == 2
    assert r["all"]["ties"] == 2 and r["all"]["accuracy"] == 0.5


def test_group_outcomes():
    r = result([1.0, 2.0, -1.0, -2.0])
    assert (r["exact"]["both_correct"], r["exact"]["both_incorrect"], r["exact"]["split_or_tied"]) == (1, 0, 0)
    assert (r["near"]["both_correct"], r["near"]["both_incorrect"], r["near"]["split_or_tied"]) == (0, 1, 0)
    assert result([1.0, -1.0, 0.0, 1.0])["all"]["split_or_tied"] == 2  # a fixed preference never gets both


def test_errors_named_and_categories_kept_apart():
    r = result([1.0, -1.0, 0.0, 1.0])
    assert set(r["errors"]) == {"Ab", "Ba"} and r["errors"]["Ba"] == 0.0
    assert r["x"]["n"] == 2 and r["y"]["n"] == 2


def test_cosines_use_the_group_partner_and_fixed_means():
    P = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    Q = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    c, w = cosines(P, Q)
    assert c.tolist() == [1.0, 0.0] and w.tolist() == [1.0, 0.0]
    mean = torch.tensor([1.0, 1.0], dtype=torch.float64)
    A = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    c, w = cosines(A, A, mean, mean)  # the given means, not the two candidates' own
    assert c.tolist() == [1.0, 1.0] and w.tolist() == [0.0, 0.0]


def test_identical_candidates_tie_exactly():
    P, Q = torch.rand(2, 8), torch.rand(1, 8).repeat(2, 1)
    c, w = cosines(P, Q)
    assert (c - w).eq(0).all()


def test_every_margin_is_kept():
    r = result([1.0, -1.0, 0.0, 2.0])
    assert r["margins"] == {"Aa": 1.0, "Ab": -1.0, "Ba": 0.0, "Bb": 2.0}


class Successor(torch.nn.Module):
    """Predicts token x + 1 at every position."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (-20 * torch.ones(*x.shape, 16)).scatter(2, (x + 1)[..., None], 20.0)


def test_continuation_scores_only_the_candidate_with_the_right_alignment():
    m = Successor()
    assert abs(continuation_logprob(m, [1, 2], [3, 4, 5])) < 1e-9  # every candidate token is predicted
    assert abs(continuation_logprob(m, [9, 8, 2], [3])) < 1e-9     # the context's own tokens aren't scored
    assert continuation_logprob(m, [1, 2], [3, 9, 5]) < -35        # one wrong token, then 9's own successor misses too
    assert continuation_logprob(m, [1, 2], [2]) < -35              # off by one would score this as right


def test_candidate_ids_end_at_eot_and_drop_the_shared_prefix():
    class T:
        def encode(self, text):
            ids = {"\nSummary:": [7, 8], "\nSummary: x y": [7, 8, 3, 4]}[text]
            return type("E", (), {"ids": ids})()
    assert candidate_ids("x y", T()) == [3, 4, 0]


def test_mini_stream_layout():
    s, p = mini_stream(GROUPS, Tok())
    assert len(p["story_lo"]) == 4 and (s[p["story_lo"] - 1] == 0).all() and (s[p["story_hi"]] == 0).all()
    assert (s[p["sum_hi"]] == 0).all()
    assert s[p["story_lo"][0]:p["story_hi"][0]].tolist() == [3, 2]
    assert isinstance(s, np.ndarray)
