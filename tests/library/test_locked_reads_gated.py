"""Two more readers that name a photo by its id are gated like the file routes (chapter 13, fix2).

``photos/by_content/{id}`` answers the absent shape for a locked photo while the folder is shut, and the inline
embed of an item does not read a locked photo's file for a session that has not opened the folder.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fixtures.job_rows import sql

from src.db.repos import library_photo_reads as reads, photo_reads
from src.db.session import async_session_factory, project_tx
from src.domain.account_records import SessionRecord
from src.schemas.curation.library_organise import LibrarySelection
from src.services.accounts import locked_access
from src.services.curation import item_embed_inline
from src.services.library import annotations as photo_acts, photo_detail
from src.services.near_duplicates.content_key import content_image_id
from tests._fake_args import fake_session


def _session(*, open_folder: bool) -> SessionRecord:
    now = dt.datetime.now(dt.UTC)
    return SessionRecord(
        session_key=1,
        id=uuid.uuid4(),
        user_key=1,
        auth_method='password',
        created_at=now,
        last_seen_at=now,
        idle_expires_at=now + dt.timedelta(days=1),
        expires_at=now + dt.timedelta(days=30),
        reauth_at=None,
        elevated_at=now if open_folder else None,
        elevated_until=now + dt.timedelta(minutes=10) if open_folder else None,
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='user',
        is_owner=False,
        state='active',
    )


@pytest.mark.parametrize(('folder', 'asked'), [(None, False), (False, False), (True, True)])
def test_a_locked_photo_is_present_by_content_only_while_the_folder_is_open(
    monkeypatch: pytest.MonkeyPatch, folder: bool | None, asked: bool
) -> None:
    seen: list[bool] = []

    async def present(_s: Any, _p: Any, _id: Any, *, include_locked: bool) -> bool:
        seen.append(include_locked)
        return True

    monkeypatch.setattr(reads, 'image_present', present)
    record = None if folder is None else _session(open_folder=folder)
    with locked_access.bound(record):
        found = asyncio.run(
            photo_detail.library_holds(fake_session(), uuid.uuid4(), uuid.UUID(int=3).hex)
        )
    assert found is True
    assert seen == [asked]


def test_the_presence_probe_names_the_locked_state_only_for_a_shut_folder() -> None:
    shut = ' '.join(str(reads.IMAGE_PRESENT_UNLOCKED_SQL).split())
    assert 'locked' in shut
    assert 'locked' not in str(reads.IMAGE_PRESENT_SQL)


def _crop(*, locked: bool) -> photo_reads.CropSource:
    photo = photo_reads.PhotoSource(
        photo_key=7,
        image_id=uuid.uuid4().hex,
        storage_key='store/aa/bb',
        size_bytes=10,
        imohash='00',
        content_sha256='ab' * 32,
        width=4,
        height=3,
        locked=locked,
    )
    return photo_reads.CropSource(photo, 1, (0.1, 0.1, 0.5, 0.5), None, None)


def _stub_embed(monkeypatch: pytest.MonkeyPatch, crop: photo_reads.CropSource) -> AsyncMock:
    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    engine = AsyncMock(return_value=[0.5])
    monkeypatch.setattr(item_embed_inline, 'app_embed_route', lambda: SimpleNamespace())
    monkeypatch.setattr(item_embed_inline, 'require_encoder_for', AsyncMock())
    monkeypatch.setattr(item_embed_inline, 'async_session_factory', lambda: lambda: _Plain())
    monkeypatch.setattr(item_embed_inline, 'project_tx', tx)
    monkeypatch.setattr(item_embed_inline, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(item_embed_inline, 'crop_source', AsyncMock(return_value=crop))
    monkeypatch.setattr(item_embed_inline, '_has_vector', AsyncMock(return_value=False))
    monkeypatch.setattr(item_embed_inline, '_vector_of', engine)
    monkeypatch.setattr(item_embed_inline, '_store', AsyncMock(return_value='stored'))
    return engine


class _Plain:
    async def __aenter__(self) -> _Plain:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def test_the_inline_embed_does_not_read_a_locked_photo_for_a_shut_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _stub_embed(monkeypatch, _crop(locked=True))
    with locked_access.bound(_session(open_folder=False)):
        outcome = asyncio.run(item_embed_inline.embed_item_inline(uuid.uuid4().hex))
    assert outcome.state == 'deferred'
    engine.assert_not_awaited()


def test_the_inline_embed_reads_a_locked_photo_once_the_folder_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _stub_embed(monkeypatch, _crop(locked=True))
    monkeypatch.setattr(locked_access, 'extend', AsyncMock())
    with locked_access.bound(_session(open_folder=True)):
        asyncio.run(item_embed_inline.embed_item_inline(uuid.uuid4().hex))
    engine.assert_awaited_once()


def test_the_inline_embed_of_an_ordinary_photo_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _stub_embed(monkeypatch, _crop(locked=False))
    asyncio.run(item_embed_inline.embed_item_inline(uuid.uuid4().hex))
    engine.assert_awaited_once()


# --- the database tier (pending the wave run: ``-m db``) ------------------------------------------


async def _holds(world: dict[str, Any], image_id: str) -> bool:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        return await photo_detail.library_holds(session, world['project'], image_id)


def _give_the_content_id(world: dict[str, Any], photo_key: int) -> str:
    """The photo carries the id its bytes derive, as ingest gives it: the library holds a photo by content
    only under that id (``library_holds``), and the seeded ids are random."""
    ((imohash,),) = sql(world['pg'], 'SELECT imohash FROM photos WHERE photo_key = %s', photo_key)
    image_id = content_image_id(bytes(imohash).hex())
    sql(
        world['pg'],
        'UPDATE photos SET image_id = %s::uuid WHERE photo_key = %s',
        image_id,
        photo_key,
    )
    return image_id


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_locked_photo_is_absent_by_content_until_the_folder_is_open(
    world: dict[str, Any],
) -> None:
    image_id = _give_the_content_id(world, world['keys'][3])
    assert await _holds(world, image_id) is True
    await photo_acts.run_photo_act(
        world['project'],
        photo_acts.lock_act(value=True),
        LibrarySelection(image_ids=[image_id]),
        dry=False,
    )
    assert await _holds(world, image_id) is False
    with locked_access.bound(_session(open_folder=True)):
        assert await _holds(world, image_id) is True
