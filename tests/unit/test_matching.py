"""Tests for match credit and one-to-one assignment (match_v1)."""

import numpy as np

from nep_eval.diffs import Block
from nep_eval.matching import (
    MATCH_VERSION,
    content_credit,
    lcs_length,
    match_blocks,
    match_credit,
    max_one_to_one,
)


def lcs_reference(a: str, b: str) -> int:
    """Pure-Python dynamic-programming LCS length, used as a cross-check."""
    row = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if ca == cb else max(row[j], row[j - 1])
            prev = cur
    return row[-1]


def test_lcs_matches_reference() -> None:
    """rapidfuzz LCS length equals the reference on hand-picked pairs."""
    pairs = [
        ("", ""),
        ("abc", ""),
        ("abcbdab", "bdcaba"),
        ("aaa", "aa"),
        ("df.head()\n", "df.tail()\n"),
    ]
    for a, b in pairs:
        assert lcs_length(a, b) == lcs_reference(a, b)
    assert lcs_length("abcbdab", "bdcaba") == 4


def test_content_credit_hand_values() -> None:
    """Empty-payload rules and one hand-computed ratio."""
    assert content_credit("", "") == 1.0
    assert content_credit("a", "") == 0.0
    assert content_credit("abcd", "abce") == 2 * 3 / 8


def test_match_credit_factors() -> None:
    """Each factor of q = L * C * O can zero or scale the credit."""
    same = Block("replace", 1, 2, "x\n")
    assert match_credit(same, same) == 1.0
    assert match_credit(Block("delete", 1, 2, "x\n"), Block("replace", 1, 2, "x\n")) == 0.0
    assert match_credit(Block("delete", 1, 3, "x\n"), Block("delete", 1, 2, "x\n")) == 0.0
    near = match_credit(Block("replace", 1, 2, "abcd\n"), Block("replace", 1, 2, "abce\n"))
    assert near == 2 * 4 / 10


def test_assignment_beats_greedy() -> None:
    """The optimal total (1.5) beats the greedy pick of 0.9 (total 0.9)."""
    total, pairs = max_one_to_one(np.array([[0.9, 0.8], [0.7, 0.0]]))
    assert total == 1.5
    assert {(p, r) for p, r, _ in pairs} == {(0, 1), (1, 0)}


def test_empty_sets() -> None:
    """An empty side gives zero total and no pairs."""
    assert match_blocks([], [Block("insert", 0, 0, "a\n")]) == (0.0, [])


def test_match_blocks_and_version() -> None:
    """Pairs are (pred_index, ref_index, q), sorted by pred_index, q > 0 only."""
    pred = [Block("insert", 5, 5, "a\n"), Block("insert", 2, 2, "b\n")]
    ref = [Block("insert", 2, 2, "b\n")]
    total, pairs = match_blocks(pred, ref)
    assert total == 1.0
    assert pairs == [(1, 0, 1.0)]
    assert MATCH_VERSION == "match_v1"
