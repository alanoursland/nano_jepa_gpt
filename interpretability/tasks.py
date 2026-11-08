"""Templated contrast tasks for the hook-free behavior screen (plan, Phase 0; report 009).

Each item is a prefix plus a correct and a foil continuation. Items come in groups: the
variants of one scenario (number crossings, swapped answer identities). Uncertainty is
computed over groups, never over items, and a group never straddles a split.

Every word used here is a single token in the BPE-4096 tokenizer (checked in tests), so the
first screen compares single-token continuations.
"""
import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

# singular/plural pairs that are both single tokens with a leading space
NOUNS = [("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("tree", "trees"), ("flower", "flowers"),
         ("ball", "balls"), ("toy", "toys"), ("box", "boxes"), ("friend", "friends"), ("boy", "boys"),
         ("car", "cars"), ("duck", "ducks"), ("star", "stars"), ("book", "books"), ("house", "houses"),
         ("rock", "rocks"), ("apple", "apples"), ("hat", "hats")]
PREAMBLES = ["", "Once upon a time, there was a park.", "It was a sunny day.", "One day, Lily went outside."]
PREPS = ["near", "by", "behind", "under", "with", "next to"]

CONTAINERS = ["box", "bag", "basket", "cup", "jar", "bowl", "bucket", "pocket"]
OBJECTS = ["ball", "doll", "book", "apple", "key", "hat", "kite", "toy"]
AGENTS = ["Lily", "Tom", "Ben", "Mia", "Sam", "Anna", "Max", "Lucy"]
FILLER = " The sun was shining outside. A little bird sang a happy song."
QUERIES = {"fact": " Now the {o} was in the",
           "search": " Later, {x} wanted the {o}, so {x} looked in the"}


@dataclass
class Item:
    task: str
    group: str        # scenario id: uncertainty and splits are over groups
    cell: str         # design cell, e.g. "S_P" (subject singular, distractor plural) or a location level
    prefix: str       # text before the scored continuation (the model sees EOT + prefix)
    correct: str      # continuation, with its leading space
    foil: str
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def agreement_items(n_groups=50, seed=0, preambles=PREAMBLES, preps=PREPS):
    """'The dog(s) near the tree(s)' -> ' was' / ' were'. Each group: one subject/distractor
    noun pair, preamble and preposition, in all four number crossings (S_S, S_P, P_S, P_P).
    Restricting preambles/preps (e.g. [""] and one-token prepositions) gives token-aligned
    variants for patching."""
    rng = np.random.default_rng(seed)
    PREAMBLES, PREPS = preambles, preps
    families = list(itertools.product(range(len(PREAMBLES)), range(len(PREPS))))
    items = []
    for g in range(n_groups):
        pre, prep = families[g % len(families)]
        s, d = rng.choice(len(NOUNS), 2, replace=False)
        for sn, dn in itertools.product("SP", "SP"):
            subj, dist = NOUNS[s][sn == "P"], NOUNS[d][dn == "P"]
            text = f"The {subj} {PREPS[prep]} the {dist}"
            prefix = f"{PREAMBLES[pre]} {text}".strip()
            right, wrong = (" was", " were") if sn == "S" else (" were", " was")
            items.append(Item("agreement", f"agr{g:03d}", f"{sn}_{dn}", prefix, right, wrong,
                              {"subject": subj, "distractor": dist, "prep": PREPS[prep], "preamble": pre,
                               "conflict": sn != dn, "nearest_noun_says": " was" if dn == "S" else " were"}))
    return items


def location_items(n_groups=25, seed=0):
    """Where is the object now? Four levels (place, move, move + filler, two moves), two query
    forms (a factual continuation and a search by the same person who moved it).

    Within a group the answer and foil containers are swapped (2 items per query form), and the
    phrasing alternates across groups so the last-mentioned container is the answer in half the
    items and the foil in the other half (a recency shortcut scores 50%).

    Every move in those four levels ends in a "put ... in the X" (or "moved it to") naming the
    answer, so "last placement" solves them all (report 009 correction). Two levels where the
    last placement and the last mention are both the foil:
      other_object  after the move, a different object is put in the old container
      failed_move   the move is only considered and the object is explicitly left untouched
                    ("wanted to put ... but the X was too small, so ... left the O where it was")
    They are generated after the first four, so the earlier items are unchanged.
    """
    rng = np.random.default_rng(seed)
    items = []
    for level in ["place", "move", "move_filler", "two_moves", "other_object", "failed_move"]:
        for g in range(n_groups):
            x = AGENTS[rng.integers(len(AGENTS))]
            o = OBJECTS[rng.integers(len(OBJECTS))]
            cs = [CONTAINERS[i] for i in rng.choice(len(CONTAINERS), 3, replace=False)]
            recency_on_answer = g % 2 == 0
            if level in ("other_object", "failed_move"):
                o2 = OBJECTS[(OBJECTS.index(o) + 1 + rng.integers(len(OBJECTS) - 1)) % len(OBJECTS)]
                recency_on_answer = False  # by design: the last mention and last placement are the foil
            for swap in (False, True):
                a, b, c = (cs[1], cs[0], cs[2]) if swap and level != "two_moves" else \
                          (cs[0], cs[2], cs[1]) if swap else cs
                if level == "place":
                    story = f"{x} had a {a} and a {b}."
                    story += f" {x} put the {o} in the {a}." if recency_on_answer else f" {x} put the {o} in the {a}, not in the {b}."
                    answer, foil = a, b
                elif level in ("move", "move_filler"):
                    story = f"{x} had a {a} and a {b}. {x} put the {o} in the {a}."
                    story += f" Then {x} took the {o} out and put it in the {b}." if recency_on_answer else \
                             f" Then {x} put the {o} in the {b} instead of the {a}."
                    story += FILLER if level == "move_filler" else ""
                    answer, foil = b, a
                elif level == "other_object":  # o: a -> b, then o2 goes into a
                    story = f"{x} had a {a} and a {b}. {x} put the {o} in the {a}."
                    story += f" Then {x} took the {o} out and put it in the {b}." if g % 2 == 0 else \
                             f" Then {x} put the {o} in the {b} instead of the {a}."
                    story += f" After that, {x} put the {o2} in the {a}."
                    answer, foil = b, a
                elif level == "failed_move":  # o stays in a; the move to b is only attempted
                    story = f"{x} had a {a} and a {b}. {x} put the {o} in the {a}."
                    # the object is never picked up, so it can only still be in a
                    story += f" Then {x} wanted to put the {o} in the {b}, but the {b} was too small, so {x} left the {o} where it was." if g % 2 == 0 else \
                             f" Then {x} was going to put the {o} in the {b}, but it was too small for the {o}, so {x} did not move the {o}."
                    answer, foil = a, b
                else:  # two moves: a -> b -> c, foil is the previous location b
                    story = f"{x} had a {a}, a {b} and a {c}. {x} put the {o} in the {a}. Then {x} moved it to the {b}."
                    story += f" After that, {x} took the {o} out and put it in the {c}." if recency_on_answer else \
                             f" After that, {x} put the {o} in the {c} instead of the {b}."
                    answer, foil = c, b
                for form, q in QUERIES.items():
                    items.append(Item("location", f"loc_{level}_{g:03d}", f"{level}/{form}", story + q.format(x=x, o=o),
                                      " " + answer, " " + foil,
                                      {"level": level, "form": form, "recency_on_answer": recency_on_answer,
                                       "agent": x, "object": o, "swap": swap}))
    return items
