"""A sort whose tiebreak runs against its key (the order of an index whose last column runs the
other way) pages by the expanded keyset form and orders both columns as the index does."""

from __future__ import annotations

import pytest

from src.db.queries.keyset import (
    Direction,
    SortKey,
    before_clause,
    before_segments,
    keyset_clause,
    order_by,
    sort_spec,
)


def _spec(way: Direction):
    return sort_spec(
        f'x:{way}',
        [SortKey('s.v', 'real', way, nullable=True)],
        tiebreak='s.item_key',
        tiebreak_kind='bigint',
        opposite=True,
    )


def test_the_tiebreak_runs_against_the_key() -> None:
    desc, asc = _spec('desc'), _spec('asc')
    assert [k.direction for k in desc.keys] == ['desc', 'asc']
    assert [k.direction for k in asc.keys] == ['asc', 'desc']
    assert order_by(desc) == 'ORDER BY s.v DESC, s.item_key ASC'
    assert order_by(asc, reverse=True) == 'ORDER BY s.v DESC, s.item_key ASC'
    assert order_by(desc, 'n') == 'ORDER BY s.item_key ASC'


@pytest.mark.parametrize(('way', 'key_op', 'tie_op'), [('desc', '<', '>'), ('asc', '>', '<')])
def test_the_keyset_is_one_row_comparison_per_run(way: Direction, key_op: str, tie_op: str) -> None:
    sql = keyset_clause(_spec(way), [0.5, 7]).sql
    assert sql == (
        f's.v IS NOT NULL AND ((s.v {key_op} CAST(:ks0 AS real)) OR '
        f'(s.v = CAST(:ks0 AS real) AND s.item_key {tie_op} CAST(:ks1 AS bigint)))'
    )
    assert keyset_clause(_spec(way), [None, 7], 'n').sql == (
        f's.v IS NULL AND s.item_key {tie_op} CAST(:ks1 AS bigint)'
    )


def test_the_rows_before_a_row_use_the_opposite_operators() -> None:
    assert before_clause(_spec('desc'), [0.5, 7]).sql == (
        's.v IS NOT NULL AND ((s.v > CAST(:ks0 AS real)) OR '
        '(s.v = CAST(:ks0 AS real) AND s.item_key < CAST(:ks1 AS bigint)))'
    )


def test_the_row_before_one_with_a_missing_key_is_read_one_segment_at_a_time() -> None:
    """No ORDER BY carries a NULL expression (the index's column order must stay the ordering): a
    row with its key missing is preceded by a missing-key row, else by the end of the present rows."""
    spec = _spec('desc')
    assert [seg for seg, _ in before_segments(spec, [0.5, 7])] == ['v']
    segments = before_segments(spec, [None, 7])
    assert [seg for seg, _ in segments] == ['n', 'v']
    assert segments[0][1].sql == 's.v IS NULL AND s.item_key < CAST(:ks1 AS bigint)'
    assert segments[1][1].sql == 's.v IS NOT NULL'
    assert order_by(spec, 'n', reverse=True) == 'ORDER BY s.item_key DESC'
    assert order_by(spec, 'v', reverse=True) == 'ORDER BY s.v ASC, s.item_key DESC'
