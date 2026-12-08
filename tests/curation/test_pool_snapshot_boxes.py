"""The region-box clustering pool comes from the box stream: box keys sorted, vectors follow."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src.db.repos.vector_stream import BoxVectorBlock
from src.services.curation.clustering import pool_snapshot


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
A, B = uuid.UUID(int=1), uuid.UUID(int=2)


@dataclass
class _Space:
    vector_table: str = 'vec.box'
    dim: int = 2


def _patch(
    monkeypatch: pytest.MonkeyPatch, blocks: list[BoxVectorBlock], *, space: bool = True
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def get_space(_s: Any, _p: Any, _t: Any) -> _Space | None:
        return _Space() if space else None

    async def stream(_s: Any, _p: Any, **kw: Any) -> AsyncIterator[BoxVectorBlock]:
        seen.update(kw)
        for block in blocks:
            yield block

    monkeypatch.setattr(pool_snapshot, 'get_primary_space', get_space)
    monkeypatch.setattr(pool_snapshot, 'stream_box_vectors', stream)
    return seen


@pytest.mark.asyncio
async def test_boxes_are_keyed_by_their_box_key_and_sorted_with_their_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The partition's memberships are written by subject key, so the pool hands the fit box keys."""
    block = BoxVectorBlock(
        [3, 1, 2],
        [B, A, A],
        ['b1', 'b2', 'b1'],
        np.array([[2, 0], [1, 1], [0, 3]], dtype=np.float32),
    )
    seen = _patch(monkeypatch, [block])
    keys, matrix = await pool_snapshot.snapshot_boxes(cast('Any', None), PROJECT)
    assert keys == [1, 2, 3]
    np.testing.assert_array_equal(matrix, np.array([[1, 1], [0, 3], [2, 0]], dtype=np.float32))
    assert tuple(seen['states']) == pool_snapshot.GOOD_BOX_STATES
    assert seen['table'] == 'vec.box'


@pytest.mark.asyncio
async def test_no_boxes_is_an_empty_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [])
    keys, matrix = await pool_snapshot.snapshot_boxes(cast('Any', None), PROJECT)
    assert keys == []
    assert matrix.shape == (0, 0)


@pytest.mark.asyncio
async def test_a_project_without_a_box_space_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [], space=False)
    with pytest.raises(LookupError, match='box embedding space'):
        await pool_snapshot.snapshot_boxes(cast('Any', None), PROJECT)
