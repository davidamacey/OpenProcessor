"""``src.db.params``: how many rows one statement may carry under the wire protocol's parameter limit."""

from __future__ import annotations

import pytest

from src.db import params


def test_the_limit_is_the_wire_protocols() -> None:
    assert params.PARAM_LIMIT == 65_535


@pytest.mark.parametrize(
    ('columns', 'cap', 'expected'),
    [
        (1, None, 65_535),
        (3, None, 21_845),
        (16, None, 4_095),
        (19, None, 3_449),
        (65_535, None, 1),
        (3, 1_000, 1_000),
        (16, 100_000, 4_095),
    ],
)
def test_rows_per_statement_fits_the_limit_and_the_cap(
    columns: int, cap: int | None, expected: int
) -> None:
    rows = params.rows_per_statement(columns, cap)
    assert rows == expected
    assert rows * columns <= params.PARAM_LIMIT


@pytest.mark.parametrize(('columns', 'cap'), [(0, None), (-1, None), (3, 0), (65_536, None)])
def test_rows_per_statement_refuses_what_cannot_be_sent(columns: int, cap: int | None) -> None:
    with pytest.raises(ValueError, match=r'at least one|exceed'):
        params.rows_per_statement(columns, cap)


def test_chunked_keeps_order_and_every_item() -> None:
    items = list(range(10))
    chunks = list(params.chunked(items, 3, cap=4))
    assert chunks == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_chunked_never_exceeds_the_limit() -> None:
    items = list(range(params.PARAM_LIMIT // 5 * 2 + 1))
    chunks = list(params.chunked(items, 5))
    assert [len(c) for c in chunks] == [params.PARAM_LIMIT // 5] * 2 + [1]
    assert all(len(c) * 5 <= params.PARAM_LIMIT for c in chunks)


def test_chunked_of_nothing_yields_nothing() -> None:
    assert list(params.chunked([], 3)) == []


def test_chunked_rows_reads_the_columns_from_the_rows() -> None:
    rows = [{'a': n, 'b': n, 'c': n} for n in range(21_846)]
    assert [len(c) for c in params.chunked_rows(rows)] == [21_845, 1]
    assert [len(c) for c in params.chunked_rows(rows, cap=10_000)] == [10_000, 10_000, 1_846]
    assert list(params.chunked_rows([])) == []
