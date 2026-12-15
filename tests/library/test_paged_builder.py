"""The act's builder is made once per chunk, in ascending key order (lane GF's act path relies on it)."""

from __future__ import annotations

import asyncio
from typing import Any

from src.services.library.metadata import edits
from src.services.record import human
from tests._fake_args import fake_session


def test_a_builder_is_made_once_per_chunk_in_ascending_key_order() -> None:
    loaded: list[list[int]] = []

    async def load(_session: Any, page: list[int]) -> list[int]:
        loaded.append(page)
        return page

    make = edits.paged_builder_for(list(range(2500, 0, -1)), load, lambda _loaded, _page, _op: [])

    async def run() -> None:
        for _ in range(4):
            await make(fake_session(), 'op')

    asyncio.run(run())
    assert [(p[0], p[-1], len(p)) for p in loaded[:3]] == [
        (1, human.CHUNK, human.CHUNK),
        (human.CHUNK + 1, 2 * human.CHUNK, human.CHUNK),
        (2 * human.CHUNK + 1, 2500, 500),
    ]
    assert loaded[3] == []
