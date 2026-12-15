"""``GET /assist/loops/{loop}/nodes/{path}/members``: each member id comes with its served thumbnail
(the content cache key of its photo and the digest of its box); the SQL is held by
``tests/db/test_photo_reads.py``."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import photo_reads
from src.db.repos.assist_loop_record import NodeRow
from src.services.curation.assist_loop import views
from tests._fake_args import fake_as, fake_session


RUN = uuid.UUID(int=1)
HERE = uuid.UUID(int=5).hex
GONE = uuid.UUID(int=6).hex


class _Snapshots:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        pass

    async def read_ids(self, _key: str) -> list[str]:
        return [HERE, GONE]


@pytest.mark.asyncio
async def test_members_serve_their_thumbnail_with_the_content_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[list[str]] = []

    async def pictures(_s: Any, _p: Any, ids: Any) -> dict[str, Any]:
        asked.append(list(ids))
        return {HERE: photo_reads.CropPicture('abcdefabcdef', 3)}

    @asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    monkeypatch.setattr(views, 'SnapshotStore', _Snapshots)
    monkeypatch.setattr(views.photo_reads, 'crop_pictures', pictures)
    monkeypatch.setattr(views, 'project_tx', tx)
    monkeypatch.setattr(views, 'current_project_id', lambda: uuid.UUID(int=9))
    monkeypatch.setattr(views, 'project_api_base', lambda: '/p')

    node = SimpleNamespace(level=1, snapshot_storage_key='k')
    page = await views.member_page(
        fake_session(object()),
        fake_as(NodeRow, node),
        RUN,
        'slug',
        '0.1',
        cursor=None,
        limit=10,
    )

    assert asked == [[HERE, GONE]], 'one read for the whole page'
    assert page.crop_ids == [HERE, GONE]
    assert page.thumbnail_urls == [f'/p/crops/{HERE}/thumbnail?v=3&c=abcdefabcdef', None]
