"""A person's box edit keeps per-box vectors in step: the boxes with no vector at their item's
revision are embedded once the edit has committed; a failure leaves them pending, never fails the edit.

The reads and the write of the vector tables are ``tests/db/test_region_box_edits.py`` (pending the
wave run); here the engine, the encoder guard and those two steps are stood in for.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.core.exceptions import EngineUnavailableError
from src.db.repos.reindex_reads import ReadDoc
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services.curation import region_box_refresh as refresh


def _doc(key: int, photo: str, bbox: tuple[float, ...], sha: str | None = 'ab') -> ReadDoc:
    return ReadDoc(key, bbox, 3, photo, 10, 'imo', sha)


class _World:
    """The record's missing boxes and what the engine and the store were asked."""

    def __init__(self, docs: list[ReadDoc]) -> None:
        self.docs = docs
        self.engine_calls: list[tuple[str, list[Any]]] = []
        self.stored: dict[int, tuple[tuple[float, ...], list[float]]] = {}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World([])
    space = SimpleNamespace(space_key='s')

    async def missing(_ids: list[str]) -> tuple[Any, list[ReadDoc]]:
        return space, w.docs

    async def embed_on_gpu(_route: Any, photo: Any, boxes: Any, *, frame: bool) -> Any:
        assert frame is False
        w.engine_calls.append((photo.key, [tuple(b) for b in boxes]))
        return SimpleNamespace(boxes=np.ones((len(boxes), 2)))

    async def store(_space: Any, embedded: Any) -> int:
        w.stored.update(embedded)
        return len(embedded)

    async def encoder_ok(*_targets: Any) -> None:
        return None

    monkeypatch.setattr(refresh, '_missing', missing)
    monkeypatch.setattr(refresh, '_store', store)
    monkeypatch.setattr(refresh, 'embed_on_gpu', embed_on_gpu)
    monkeypatch.setattr(refresh, 'app_embed_route', lambda: object())
    monkeypatch.setattr(refresh, 'require_encoder_for', encoder_ok)
    return w


@pytest.mark.asyncio
async def test_nothing_named_is_nothing_to_do(world: _World) -> None:
    assert await refresh.refresh_box_embeddings([]) == {'embedded': 0, 'pending': 0}


@pytest.mark.asyncio
async def test_missing_boxes_are_embedded_one_engine_call_per_photo(world: _World) -> None:
    world.docs = [
        _doc(1, 'p1', (0.1, 0.1, 0.3, 0.3)),
        _doc(2, 'p1', (0.5, 0.5, 0.8, 0.8)),
        _doc(3, 'p2', (0.2, 0.2, 0.4, 0.4)),
    ]
    assert await refresh.refresh_box_embeddings(['c1', 'c2']) == {'embedded': 3, 'pending': 0}
    assert sorted(world.engine_calls) == [
        ('p1', [(0.1, 0.1, 0.3, 0.3), (0.5, 0.5, 0.8, 0.8)]),
        ('p2', [(0.2, 0.2, 0.4, 0.4)]),
    ]
    assert world.stored[1][0] == (0.1, 0.1, 0.3, 0.3)  # the geometry each vector was computed from


@pytest.mark.asyncio
async def test_a_box_with_no_missing_vector_is_left_alone(world: _World) -> None:
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 0, 'pending': 0}
    assert world.engine_calls == []


@pytest.mark.asyncio
async def test_without_an_engine_the_boxes_are_pending(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.docs = [_doc(1, 'p1', (0.1, 0.1, 0.3, 0.3))]
    monkeypatch.setattr(refresh, 'app_embed_route', lambda: None)
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 0, 'pending': 1}


@pytest.mark.asyncio
async def test_an_engine_failure_never_fails_the_edit(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.docs = [_doc(1, 'p1', (0.1, 0.1, 0.3, 0.3)), _doc(2, 'p2', (0.2, 0.2, 0.4, 0.4))]

    async def down(*_a: Any, **_k: Any) -> Any:
        raise EngineUnavailableError('engine busy')

    monkeypatch.setattr(refresh, 'embed_on_gpu', down)
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 0, 'pending': 2}
    assert world.stored == {}


@pytest.mark.asyncio
async def test_a_photo_the_front_has_not_hashed_yet_stays_pending(world: _World) -> None:
    world.docs = [
        _doc(1, 'p1', (0.1, 0.1, 0.3, 0.3), sha=None),
        _doc(2, 'p2', (0.2, 0.2, 0.4, 0.4)),
    ]
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 1, 'pending': 1}


@pytest.mark.asyncio
async def test_a_project_of_another_encoder_leaves_the_boxes_pending(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.docs = [_doc(1, 'p1', (0.1, 0.1, 0.3, 0.3))]

    async def refused(*_t: Any) -> None:
        raise EmbeddingSpaceError('encoder_mismatch', 'another encoder', status=409)

    monkeypatch.setattr(refresh, 'require_encoder_for', refused)
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 0, 'pending': 1}
    assert world.engine_calls == []


@pytest.mark.asyncio
async def test_a_box_that_moved_while_the_engine_ran_is_not_counted_embedded(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.docs = [_doc(1, 'p1', (0.1, 0.1, 0.3, 0.3)), _doc(2, 'p1', (0.5, 0.5, 0.8, 0.8))]

    async def store_one(_space: Any, embedded: Any) -> int:
        return len(embedded) - 1  # the store skipped the box that no longer has this geometry

    monkeypatch.setattr(refresh, '_store', store_one)
    assert await refresh.refresh_box_embeddings(['c1']) == {'embedded': 1, 'pending': 1}
