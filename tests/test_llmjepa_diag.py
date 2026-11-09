import torch

from llmjepa_diag import retrieval


def test_retrieval_ties_count_against():
    same = torch.ones(5, 4)
    assert retrieval(same, same)["top1"] == 0.0  # every candidate ties: no row ranks its own first
    eye = torch.eye(5)
    r = retrieval(eye, eye)
    assert r["top1"] == 1.0 and r["median_rank"] == 0.0


def test_retrieval_ranks():
    Q = torch.eye(3)
    P = torch.tensor([[1.0, 0, 0], [1.0, 0.1, 0], [0, 0, 1.0]])  # row 1 is closer to summary 0 than its own
    r = retrieval(P, Q)
    assert abs(r["top1"] - 2 / 3) < 1e-6 and r["top10"] == 1.0
