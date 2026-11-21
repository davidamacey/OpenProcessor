"""The item pool comes from the vector stream: sorted by wire id, exact vectors, unit rows for the fetch."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src.db.repos.vector_stream import VectorBlock
from src.services.curation.clustering import pool_snapshot, residual_fetch


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()


@dataclass
class _Space:
    vector_table: str = 'vec.item'
    dim: int = 3


def _patch(
    monkeypatch: pytest.MonkeyPatch, blocks: list[VectorBlock], *, space: bool = True
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def get_space(_s: Any, _p: Any, _t: Any) -> _Space | None:
        return _Space() if space else None

    async def stream(_s: Any, _p: Any, **kw: Any) -> AsyncIterator[VectorBlock]:
        seen.update(kw)
        for block in blocks:
            yield block

    monkeypatch.setattr(pool_snapshot, 'get_primary_space', get_space)
    monkeypatch.setattr(pool_snapshot, 'stream_item_vectors', stream)
    return seen


def _blocks(order: list[int]) -> list[VectorBlock]:
    """One block per item; the wire id of item ``n`` is ``UUID(int=n)`` and its vector ``[n, 1, 0]``."""
    return [
        VectorBlock([n], [uuid.UUID(int=n)], np.array([[n, 1, 0]], dtype=np.float32)) for n in order
    ]


@pytest.mark.asyncio
async def test_the_pool_is_sorted_by_id_with_the_exact_float32_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _patch(monkeypatch, _blocks([5, 2, 9, 1]))
    ids, matrix = await pool_snapshot.snapshot_items(cast('Any', None), PROJECT)
    assert ids == [str(uuid.UUID(int=n)) for n in (1, 2, 5, 9)]
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix[:, 0], np.array([1, 2, 5, 9], dtype=np.float32))
    assert seen['table'] == 'vec.item'
    assert 'NOT s.class_validated' in seen['where']
    assert 'NOT s.holdout' not in seen['where']


@pytest.mark.asyncio
async def test_two_arrival_orders_give_the_same_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, _blocks([3, 1, 2]))
    first = await pool_snapshot.snapshot_items(cast('Any', None), PROJECT)
    _patch(monkeypatch, _blocks([2, 3, 1]))
    second = await pool_snapshot.snapshot_items(cast('Any', None), PROJECT)
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])


@pytest.mark.asyncio
async def test_an_empty_pool_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [])
    ids, matrix = await pool_snapshot.snapshot_items(cast('Any', None), PROJECT)
    assert ids == []
    assert matrix.shape == (0, 0)


@pytest.mark.asyncio
async def test_a_project_without_an_item_space_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [], space=False)
    with pytest.raises(LookupError, match='item embedding space'):
        await pool_snapshot.snapshot_items(cast('Any', None), PROJECT)


@pytest.mark.asyncio
async def test_the_holdout_flag_reaches_the_statement(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch(monkeypatch, _blocks([1]))
    await pool_snapshot.snapshot_items(cast('Any', None), PROJECT, exclude_holdout=True)
    assert 'NOT s.holdout' in seen['where']


@pytest.mark.asyncio
async def test_the_residual_fetch_returns_unit_rows_in_id_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _blocks([4, 2]))
    ids, matrix = await residual_fetch.fetch_residual_embeddings(cast('Any', None), PROJECT)
    assert ids == [str(uuid.UUID(int=2)), str(uuid.UUID(int=4))]
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(matrix[0], np.array([2, 1, 0]) / np.sqrt(5), atol=1e-6)


@pytest.mark.asyncio
async def test_the_residual_fetch_of_nothing_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [])
    ids, matrix = await residual_fetch.fetch_residual_embeddings(cast('Any', None), PROJECT)
    assert ids == []
    assert matrix.shape == (0, 0)


@pytest.mark.asyncio
async def test_the_run_pool_is_keyed_by_item_key_with_the_same_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cluster run writes memberships by subject key: the same pool, keyed by item key."""
    _patch(monkeypatch, _blocks([3, 1, 2]))
    keys, matrix = await pool_snapshot.snapshot_item_keys(cast('Any', None), PROJECT)
    assert keys == [1, 2, 3]
    np.testing.assert_array_equal(
        matrix, np.array([[1, 1, 0], [2, 1, 0], [3, 1, 0]], dtype=np.float32)
    )
