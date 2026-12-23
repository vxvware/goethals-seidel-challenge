"""Doubling a quadruple of any length, checked by the verifier."""

import random

import pytest

from tools.construct_even_general import board_quadruples, doubling, entry, plan
from verify.gs_verify import paf, validate_rows


@pytest.fixture(scope="module")
def board():
    return board_quadruples()


@pytest.mark.parametrize("m", range(2, 13))
def test_doubling_doubles_the_sum_at_even_shifts_and_cancels_it_at_odd_shifts(m):
    # The identity behind the construction holds for any four sequences, complementary or not.
    rng = random.Random(m)
    for _ in range(20):
        q = tuple(tuple(rng.choice((1, -1)) for _ in range(m)) for _ in range(4))
        before = [sum(values) for values in zip(*(paf(x) for x in q), strict=True)]
        after = [sum(values) for values in zip(*(paf(x) for x in doubling(q)), strict=True)]
        assert after[::2] == [2 * v for v in before]
        assert not any(after[1::2])


def test_doubling_twice_gives_a_quadruple_of_four_times_the_length(board):
    _, q = board[47]
    twice = doubling(doubling(q))
    assert len(twice[0]) == 188 and validate_rows([list(x) for x in twice], 188)
    with pytest.raises(ValueError):
        validate_rows([list(x) for x in (*twice[:3], twice[0])], 188)


def test_every_even_length_with_a_quadruple_at_its_odd_part_is_reached(board):
    odd = {n: q for n, q in board.items() if n % 2}
    steps, missing = plan(odd, 300)
    assert missing == [n for n in range(2, 301, 2) if n // (n & -n) not in odd]
    assert sorted([n for n, *_ in steps] + missing) == list(range(2, 301, 2))
    ids = {n: ident for n, (ident, _) in odd.items()} | {n: ident for n, ident, *_ in steps}
    assert all(base == ids[n // 2] for n, _, base, _ in steps)


def test_a_generated_entry_names_the_quadruple_it_doubles(board):
    steps, _ = plan({n: q for n, q in board.items() if n == 47}, 94)
    (step,) = steps
    doc = entry(step, "2026-12-23")
    assert doc["id"] == step[1] and doc["n"] == 94
    assert board[47][0] in doc["discovered_by"][0] and board[47][0] in doc["notes"]
