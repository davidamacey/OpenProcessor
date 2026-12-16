"""A core page is a keyset walk, never an ``OFFSET`` (the duplicate groups of ``/query/duplicates``)."""

from __future__ import annotations

import asyncio

import pytest

from src.core.exceptions import RequestRejectedError
from src.services import core_paging


def test_the_walk_reads_page_n_by_keys_after_the_last_row_of_the_one_before() -> None:
    rows = list(range(100))
    asked: list[tuple[int | None, int]] = []

    async def fetch(after: int | None, limit: int) -> list[int]:
        asked.append((after, limit))
        start = 0 if after is None else after + 1
        return rows[start : start + limit]

    page = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=3, size=10))
    assert page == list(range(30, 40))
    assert asked == [(None, 30), (29, 10)]


def test_the_walk_chunks_a_deep_page_and_an_end_of_list_is_empty() -> None:
    asked: list[int] = []

    async def fetch(after: int | None, limit: int) -> list[int]:
        asked.append(limit)
        start = 0 if after is None else after + 1
        return list(range(start, min(start + limit, 5000)))

    deep = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=9, size=100))
    assert deep == list(range(900, 1000))
    assert asked == [900, 100]
    asked.clear()
    past = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=60, size=100))
    assert past == []
    assert max(asked) == core_paging.WALK_CHUNK


def test_a_walk_beyond_the_depth_cap_is_refused_before_any_read() -> None:
    async def fetch(_after: None, _limit: int) -> list[int]:
        raise AssertionError('no read')

    with pytest.raises(RequestRejectedError):
        asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=101, size=100))
