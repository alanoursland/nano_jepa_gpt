import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import data
from gpt import GPT, GPTConfig
from interpretability.behavior import baselines, continuation_logprobs, group_bootstrap
from interpretability.tasks import AGENTS, CONTAINERS, NOUNS, OBJECTS, PREPS, agreement_items, location_items


def test_task_words_are_single_tokens():
    bpe = Tokenizer.from_file(str(data.tok_dir(4096) / "tokenizer.json"))
    words = [w for pair in NOUNS for w in pair] + CONTAINERS + OBJECTS + AGENTS + ["was", "were"]
    words += [w for p in PREPS for w in p.split()]
    assert all(len(bpe.encode(" " + w).ids) == 1 for w in words), [w for w in words if len(bpe.encode(" " + w).ids) != 1]


def test_agreement_design_is_balanced():
    items = agreement_items(40)
    assert len(items) == 160
    for cell in ["S_S", "S_P", "P_S", "P_P"]:
        assert sum(it.cell == cell for it in items) == 40
    for it in items:
        assert it.correct == (" was" if it.cell[0] == "S" else " were") and it.foil != it.correct
    b = baselines(items)
    assert b["agreement/nearest_noun"] == 0.5 and b["agreement/nearest_noun_conflict"] == 0.0
    assert b["agreement/always_was"] == 0.5


def test_location_design_counterbalances_recency_and_identity():
    items = location_items(10)
    assert len(items) == 6 * 10 * 2 * 2
    first4 = [it for it in items if it.meta["level"] not in ("other_object", "failed_move")]
    assert baselines(first4)["location/last_mentioned"] == 0.5
    for it in items:
        assert it.correct.strip() in it.prefix and it.foil.strip() in it.prefix
    # recency: the container mentioned last before the query is the answer exactly when the flag says so
    for it in items:
        story = it.prefix.split(" Now the")[0].split(" Later,")[0]
        pos = {c: story.rfind(" " + c) for c in (it.correct.strip(), it.foil.strip())}
        assert (pos[it.correct.strip()] > pos[it.foil.strip()]) == it.meta["recency_on_answer"], it.prefix
    # each answer container is also the foil equally often within a group (identity swap)
    for g in {it.group for it in items}:
        grp = [it for it in items if it.group == g and it.meta["form"] == "fact"]
        assert {grp[0].correct, grp[0].foil} == {grp[1].correct, grp[1].foil} and grp[0].correct != grp[1].correct


def test_continuation_logprobs_match_manual():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=11, block_size=16, n_layer=1, n_head=1, d_model=8)).eval()
    seqs = [([0, 3, 4], [5]), ([0, 1], [2, 7]), ([0, 9, 9, 9, 9], [1, 1, 1])]
    got = continuation_logprobs(m, seqs, "cpu", batch=2)
    for (p, c), g in zip(seqs, got):
        lp = F.log_softmax(m(torch.tensor([p + c])), -1)[0]
        want = sum(lp[len(p) - 1 + j, c[j]].item() for j in range(len(c)))
        assert abs(g - want) < 1e-5


def test_group_bootstrap_resamples_groups():
    v = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)
    g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    mean, lo, hi = group_bootstrap(v, g, n_boot=500)
    assert mean == 0.5 and lo == 0.0 and hi == 1.0  # two groups: every resample is all-0, all-1, or half


def test_location_shortcuts():
    """Last placement solves the first four levels; the two added levels defeat it."""
    from interpretability.behavior import shortcuts
    items = location_items(10)
    acc = lambda lv, k: np.mean([shortcuts(it)[k] == it.correct for it in items if it.meta["level"] == lv])
    for lv in ["place", "move", "move_filler", "two_moves"]:
        assert acc(lv, "last_placement") == 1.0
    for k in ["last_mentioned", "last_placement"]:
        assert acc("other_object", k) == 0.0 and acc("failed_move", k) == 0.0
    assert acc("other_object", "last_placement_of_object") == 1.0
    assert acc("failed_move", "last_placement_of_object") == 0.0
    assert acc("failed_move", "first_placement_of_object") == 1.0 and acc("move", "first_placement_of_object") == 0.0
