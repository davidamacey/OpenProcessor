"""``rows_for_pairs``: the rows of boxes a route picked itself (the FP matcher's scored list, a
cluster card's representatives), read from the record in one read. The statements are the database
tests' (``tests/db/test_region_pair_rows.py``); this file scripts them and holds the row rules.
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest

from curation.crops_route_fakes import record
from src.services.curation import region_box_page


PROJECT = uuid.UUID(int=77)


class _Reads:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *present: int) -> None:
        self.key_asks: list[list[uuid.UUID]] = []
        self.record_asks: list[list[int]] = []
        self.present = {uuid.UUID(int=n): n for n in present}

        @contextlib.asynccontextmanager
        async def tx(_session: Any, _project: Any) -> Any:
            yield

        async def keys(_session: Any, _project: Any, crops: list[uuid.UUID]) -> list[int]:
            self.key_asks.append(list(crops))
            return [self.present[c] for c in crops if c in self.present]

        async def records(_session: Any, item_keys: list[int]) -> list[Any]:
            self.record_asks.append(list(item_keys))
            return [record(k) for k in item_keys]

        monkeypatch.setattr(region_box_page, 'project_tx', tx)
        monkeypatch.setattr(region_box_page, 'ids_to_item_keys', keys)
        monkeypatch.setattr(region_box_page, 'load_item_records', records)


def _crop(n: int) -> str:
    """The wire form of crop id ``n``."""
    return uuid.UUID(int=n).hex


@pytest.mark.asyncio
async def test_each_pair_is_a_row_in_the_order_given_with_its_own_row_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(monkeypatch, 1, 2)

    rows = await region_box_page.rows_for_pairs(
        object(),  # type: ignore[arg-type]
        PROJECT,
        [
            (_crop(2), 'b2', {'d': 0.1}),
            (_crop(1), 'b1', {'d': 0.2}),
            (_crop(2), 'b9', {'d': 0.3}),
        ],
    )

    assert [(r['crop_id'], r['region_box_id'], r['d']) for r in rows] == [
        (_crop(2), 'b2', 0.1),
        (_crop(1), 'b1', 0.2),
        (_crop(2), 'b9', 0.3),
    ]
    assert rows[0]['row_key'] == f'{_crop(2)}#b2'
    # one read for every pair, however many boxes an item has
    assert len(reads.key_asks) == len(reads.record_asks) == 1
    assert reads.key_asks[0] == [uuid.UUID(int=2), uuid.UUID(int=1)]


@pytest.mark.asyncio
async def test_an_item_that_no_longer_exists_yields_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    _Reads(monkeypatch, 1)

    rows = await region_box_page.rows_for_pairs(
        object(),  # type: ignore[arg-type]
        PROJECT,
        [(_crop(5), 'b1', {}), (_crop(1), 'b1', {})],
    )

    assert [r['crop_id'] for r in rows] == [_crop(1)]


@pytest.mark.asyncio
async def test_an_id_that_is_not_a_crop_id_yields_no_row_and_no_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(monkeypatch, 1)

    rows = await region_box_page.rows_for_pairs(
        object(),  # type: ignore[arg-type]
        PROJECT,
        # the wire form is 32 hex digits; the dashed form of the same uuid is not a crop id
        [('not-a-uuid', 'b1', {}), (str(uuid.UUID(int=1)), 'b1', {})],
    )

    assert rows == []
    assert reads.key_asks == []


@pytest.mark.asyncio
async def test_no_pairs_is_no_read(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _Reads(monkeypatch)

    assert await region_box_page.rows_for_pairs(object(), PROJECT, []) == []  # type: ignore[arg-type]
    assert reads.key_asks == []
