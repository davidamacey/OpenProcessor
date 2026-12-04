"""The health job's conditional writes with no database: a finding or a check stamp is written only for a photo
whose content is still the one the batch read.

``tests/db/test_photo_refresh_plans.py`` reads their plans; ``tests/library/test_changed_file_same_photo.py`` runs the
race against PostgreSQL (both pending the wave run).
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import library_health as health
from src.db.repos.library_health import NewFinding


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')
JOB = uuid.UUID('00000000-0000-0000-0000-0000000000bb')
H7, H9 = b'\x07' * 32, b'\x09' * 32


class _Session:
    def __init__(self, rowcount: int = 1) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.rowcount = rowcount

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.calls.append((statement, params))
        return SimpleNamespace(rowcount=self.rowcount)


def _db(session: _Session) -> AsyncSession:
    return cast('AsyncSession', session)


def _finding(photo_key: int | None, kind: str = 'checksum_mismatch') -> NewFinding:
    return NewFinding(kind, f'source/a/{photo_key}.jpg', photo_key, {'found': 'ab'})


@pytest.mark.asyncio
async def test_a_finding_is_written_only_for_the_photos_the_batch_read_and_with_the_hash_it_read() -> (
    None
):
    session = _Session(rowcount=2)

    written = await health.upsert_findings_if_current(
        _db(session),
        PROJECT,
        JOB,
        [_finding(9), _finding(7), _finding(5), _finding(None)],
        {7: H7, 9: H9},
    )

    assert written == 2
    ((statement, params),) = session.calls
    assert statement is health.H3_UPSERT_IF_CURRENT_SQL
    assert params['photo_keys'] == [9, 7], (
        'a photo the batch did not read, and a finding with no photo, are left out'
    )
    assert (params['exp_keys'], params['exp_hashes']) == ([7, 9], [H7, H9])
    assert [json.loads(d) for d in params['details']] == [{'found': 'ab'}, {'found': 'ab'}]
    assert (params['project'], params['job']) == (PROJECT, JOB)


@pytest.mark.asyncio
async def test_a_finding_for_no_photo_the_batch_read_sends_nothing() -> None:
    session = _Session()
    assert (
        await health.upsert_findings_if_current(_db(session), PROJECT, JOB, [_finding(5)], {7: H7})
        == 0
    )
    assert await health.upsert_findings_if_current(_db(session), PROJECT, JOB, [], {7: H7}) == 0
    assert session.calls == []


@pytest.mark.asyncio
async def test_two_findings_of_one_kind_and_photo_are_one() -> None:
    session = _Session()

    await health.upsert_findings_if_current(
        _db(session), PROJECT, JOB, [_finding(7), _finding(7)], {7: H7}
    )

    assert session.calls[0][1]['photo_keys'] == [7]


@pytest.mark.asyncio
async def test_the_check_stamp_goes_only_to_the_photos_whose_content_is_still_the_one_read() -> (
    None
):
    session = _Session(rowcount=1)

    stamped = await health.mark_checked_if_current(_db(session), PROJECT, {9: H9, 7: H7})

    assert stamped == 1
    ((statement, params),) = session.calls
    assert statement is health.H1_MARK_CHECKED_IF_CURRENT_SQL
    assert (params['keys'], params['hashes']) == ([7, 9], [H7, H9])


@pytest.mark.asyncio
async def test_no_photos_to_stamp_send_nothing() -> None:
    session = _Session()
    assert await health.mark_checked_if_current(_db(session), PROJECT, {}) == 0
    assert session.calls == []


def test_the_statements_compare_the_hash_and_the_finding_write_locks_the_photo_rows_it_checked() -> (
    None
):
    upsert = str(health.H3_UPSERT_IF_CURRENT_SQL)
    # a photo stored without a hash (NULL) is still compared, and still found by the same test
    assert 'p.content_sha256 IS NOT DISTINCT FROM e.sha' in upsert
    # the locks are taken in key order, the order a refresh takes them in
    assert 'ORDER BY p.photo_key FOR SHARE OF p' in upsert
    # a refresh that commits after this statement's snapshot is waited for and the row re-checked
    # (PostgreSQL 18, SELECT, "The Locking Clause"; a lock inside a WITH query is the documented way)
    assert 'FOR SHARE OF p' in upsert
    assert upsert.index('FOR SHARE OF p') < upsert.index('INSERT INTO library_health_findings')
    assert (
        "ON CONFLICT (project_id, kind, (coalesce(photo_key, 0)), (coalesce(path, ''))) DO UPDATE"
        in upsert
    )
    stamp = str(health.H1_MARK_CHECKED_IF_CURRENT_SQL)
    assert 'p.content_sha256 IS NOT DISTINCT FROM e.sha' in stamp
    assert 'SET checked_at = now()' in stamp


@pytest.mark.asyncio
async def test_a_photo_stored_without_a_hash_is_stamped_with_that_absence_as_its_expectation() -> (
    None
):
    session = _Session(rowcount=2)

    await health.mark_checked_if_current(_db(session), PROJECT, {9: None, 7: H7})

    ((_, params),) = session.calls
    assert (params['keys'], params['hashes']) == ([7, 9], [H7, None])
