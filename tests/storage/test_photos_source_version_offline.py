"""The photo repository's source-version writes with no database: what a statement says and what a call sends.

``tests/db/test_photo_refresh_plans.py`` reads the plans of the same statements (pending the wave run).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import photos
from src.db.repos.photos import (
    SET_SOURCE_VERSIONS_SQL,
    SET_UNSET_SOURCE_VERSIONS_SQL,
    SET_VERSIONS_OF_CONTENT_SQL,
    NewPhoto,
    lock_imohashes,
    lock_storage_keys,
    set_source_versions,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')


class _Session:
    """Records each statement and its parameters; a write reports ``rowcount`` rows."""

    def __init__(self, rowcount: int = 0) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.rowcount = rowcount

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((str(statement), params or {}))
        return SimpleNamespace(rowcount=self.rowcount)


def _db(session: _Session) -> AsyncSession:
    return cast('AsyncSession', session)


def _new(**more: Any) -> NewPhoto:
    return NewPhoto(
        image_id='a' * 32,
        imohash=b'\x01' * 16,
        content_sha256=b'\x02' * 32,
        storage_key='source/a/b.jpg',
        size_bytes=3,
        width=2,
        height=2,
        frame=1,
        decode_route='jpeg',
        source='folder',
        **more,
    )


def test_a_new_photo_carries_its_source_version_and_defaults_to_unknown() -> None:
    assert photos._values(PROJECT, _new())['source_version'] is None
    assert photos._values(PROJECT, _new(source_version='5:3'))['source_version'] == '5:3'


@pytest.mark.asyncio
async def test_the_versions_are_one_set_statement_and_the_last_version_of_a_photo_wins() -> None:
    session = _Session(rowcount=2)

    changed = await set_source_versions(_db(session), PROJECT, [(7, '1:1'), (9, '2:2'), (7, '3:3')])

    assert changed == 2
    ((text, params),) = session.calls
    assert text == str(SET_SOURCE_VERSIONS_SQL)
    assert (params['keys'], params['versions']) == ([7, 9], ['3:3', '2:2'])


@pytest.mark.asyncio
async def test_the_backfill_form_writes_only_where_the_version_is_unknown() -> None:
    session = _Session(rowcount=1)

    await set_source_versions(_db(session), PROJECT, [(7, '1:1')], only_unset=True)

    assert session.calls[0][0] == str(SET_UNSET_SOURCE_VERSIONS_SQL)
    assert 'source_version IS NULL' in session.calls[0][0]
    assert 'source_version IS NULL' not in str(SET_SOURCE_VERSIONS_SQL)


@pytest.mark.asyncio
async def test_no_versions_send_nothing() -> None:
    session = _Session()
    assert await set_source_versions(_db(session), PROJECT, []) == 0
    assert session.calls == []


def test_a_version_write_touches_nothing_but_the_version_and_only_where_it_differs() -> None:
    text = str(SET_SOURCE_VERSIONS_SQL)
    assert 'SET source_version = v.version' in text
    assert 'IS DISTINCT FROM v.version' in text
    assert 'photo_key = v.photo_key' in text
    assert 'p.project_id = :project' in text


@pytest.mark.asyncio
async def test_the_storage_key_locks_are_one_sorted_statement_that_never_meets_an_imohash_lock() -> (
    None
):
    keys = _Session()
    await lock_storage_keys(_db(keys), PROJECT, ['source/a/1.jpg', 'source/a/2.jpg'])
    hashes = _Session()
    await lock_imohashes(_db(hashes), PROJECT, ['source/a/1.jpg', 'source/a/2.jpg'])

    assert len(keys.calls) == 1, 'one statement for every key'
    sent = keys.calls[0][1]['keys']
    assert sent == [f'storagekey:{PROJECT}:source/a/1.jpg', f'storagekey:{PROJECT}:source/a/2.jpg']
    assert not set(sent) & set(hashes.calls[0][1]['keys'])
    assert 'pg_advisory_xact_lock' in keys.calls[0][0]
    assert 'ORDER BY n' in keys.calls[0][0], 'taken in the order given'


@pytest.mark.asyncio
async def test_no_storage_keys_send_nothing() -> None:
    session = _Session()
    await lock_storage_keys(_db(session), PROJECT, [])
    assert session.calls == []


@pytest.mark.asyncio
async def test_the_arrays_of_a_version_write_are_in_photo_key_order() -> None:
    session = _Session(rowcount=3)

    await set_source_versions(_db(session), PROJECT, [(9, '9:9'), (3, '3:3'), (7, '7:7')])

    params = session.calls[0][1]
    assert (params['keys'], params['versions']) == ([3, 7, 9], ['3:3', '7:7', '9:9'])


@pytest.mark.asyncio
async def test_a_touch_writes_a_photo_only_while_it_holds_the_bytes_that_were_read() -> None:
    session = _Session(rowcount=2)
    sha_a, sha_b = b'\x0a' * 32, b'\x0b' * 32

    await set_source_versions(
        _db(session), PROJECT, [(9, '9:9'), (3, '3:3')], of_content={9: sha_b, 3: sha_a}
    )

    ((text, params),) = session.calls
    assert text == str(SET_VERSIONS_OF_CONTENT_SQL)
    assert 'p.content_sha256 = v.sha' in text
    assert (params['keys'], params['shas']) == ([3, 9], [sha_a, sha_b]), (
        'each guard follows its photo'
    )
