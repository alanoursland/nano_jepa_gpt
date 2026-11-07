import numpy as np
import torch

from gpt import GPT, GPTConfig
from probes import ending_label, labels, linear_cka, effective_rank, residuals


def test_labels_on_a_hand_made_story():
    # names: id 5 = name 0, id 6 = name 1; EOT = 0
    s = np.array([0, 5, 9, 6, 9, 9, 5, 9, 0])
    pos = np.arange(1, 8)
    lab = labels(s, pos, [5, 6], ending=1)
    assert lab["fut_1"].tolist() == s[2:9].tolist()
    assert lab["fut_2"].tolist() == [6, 9, 9, 5, 9, 0, -1]
    assert lab["last_name"].tolist() == [0, 0, 1, 1, 1, 0, 0]
    assert lab["next_name"].tolist() == [1, 1, 0, 0, 0, -1, -1]
    # does the most recent name appear again after t?
    assert lab["returns"].tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert np.allclose(lab["to_end"], np.log(8 - pos))
    assert lab["ending"].tolist() == [1] * 7


def test_ending_label():
    assert ending_label("They played. Everyone was happy and smiled.") == 1
    assert ending_label("They played. Tom was sad and cried.") == 0
    assert ending_label("They played. The end.") == -1


def test_residuals_feed_the_head_like_forward():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=2, d_model=16)).eval()
    idx = torch.randint(0, 11, (2, 8))
    R = residuals(m, idx)
    assert len(R) == 3
    with torch.no_grad():
        assert torch.allclose(m.head(m.ln_f(R[-1])), m(idx), atol=1e-6)


def test_cka_and_effective_rank():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 8, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(8, 8, generator=g))
    assert abs(linear_cka(X, X @ Q * 3) - 1) < 1e-9  # invariant to rotation and scale
    assert linear_cka(X, torch.randn(2000, 8, generator=g)) < 0.05
    assert effective_rank(X) > 7.5
    assert effective_rank(X[:, :1] @ torch.ones(1, 8)) < 1.01
