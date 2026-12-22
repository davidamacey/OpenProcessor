"""A person's counts and page leave out the photos that are locked, hidden or in the trash (chapter 13, fix2).

The stored ``member_count`` of a person counts the photos a person sees in their library (not locked, not
hidden, not trashed), the writer of ``photo_state`` recounts the persons of a photo whose visibility moved, and
``GET people/{id}`` of a person who is only in the locked folder is 404 while the folder is shut. Offline: the
SQL the repositories send and the route's decision over stubbed reads. The database tier is in
``tests/library/test_people_unlisted_db.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import gallery_state, library_people_reads as reads, photo_state
from src.domain.account_records import SessionRecord
from src.services.accounts import locked_access
from src.services.library import exclusion_filters
from src.services.library.people import listing


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'storage'))
from _fakes import FakeResult, FakeSession, Row


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
MAY = dt.datetime(2019, 5, 3, 12, tzinfo=dt.UTC).replace(tzinfo=None)
TRASHED = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def _sql(statement: Any) -> str:
    return ' '.join(str(statement).split())


def test_a_persons_stored_count_is_over_the_photos_a_person_sees() -> None:
    for statement in (gallery_state._RECOUNT, gallery_state._RECOUNT_ALL):
        sql = _sql(statement)
        assert 'JOIN photo_state' in sql
        for conjunct in ('NOT ps.locked', 'NOT ps.hidden', 'ps.trashed_at IS NULL'):
            assert conjunct in sql, (conjunct, sql)


def test_a_recount_of_the_persons_of_some_photos_is_one_statement_over_the_same_rule() -> None:
    sql = _sql(gallery_state._RECOUNT_OF_PHOTOS)
    assert sql.startswith('WITH persons AS')
    assert 'f.photo_key = ANY(:photos)' in sql
    for conjunct in ('NOT ps.locked', 'NOT ps.hidden', 'ps.trashed_at IS NULL'):
        assert conjunct in sql, conjunct


def _written(key: int, old: tuple[Any, ...] | None, new: tuple[Any, ...]) -> Row:
    """An upsert ``RETURNING`` row: (taken_local, trashed_at, hidden, archived, locked) before and after."""
    columns = ('taken_local', 'trashed_at', 'hidden', 'archived', 'locked')
    before = old or (None, None, False, False, False)
    return Row(
        k=key,
        inserted=old is None,
        text=False,
        moved=False,
        **{f'o_{c}': v for c, v in zip(columns, before, strict=True)},
        **{f'n_{c}': v for c, v in zip(columns, new, strict=True)},
    )


def _store(*written: Row) -> FakeSession:
    session = FakeSession(
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(list(written)),
    )
    asyncio.run(photo_state.store_photo_states(session, PROJECT, [r.k for r in written]))
    return session


def _recounts(session: FakeSession) -> list[list[int]]:
    return [p['photos'] for s, p in session.calls if 'WITH persons AS' in str(s) and p is not None]


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        ((MAY, None, False, False, False), (MAY, None, True, False, True)),  # into the folder
        ((MAY, None, True, False, True), (MAY, None, False, False, False)),  # out of it
        ((MAY, None, False, False, False), (MAY, TRASHED, False, False, False)),  # to the trash
        ((MAY, TRASHED, False, False, False), (MAY, None, False, False, False)),  # restored
        ((MAY, None, False, False, False), (MAY, None, True, False, False)),  # hidden
    ],
)
def test_the_writer_recounts_the_persons_of_a_photo_that_leaves_or_joins_the_view(
    before: tuple[Any, ...], after: tuple[Any, ...]
) -> None:
    assert _recounts(_store(_written(7, before, after))) == [[7]]


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        (None, (MAY, None, False, False, False)),  # a new photo holds no face yet
        ((MAY, None, False, False, False), (MAY.replace(day=9), None, False, False, False)),
        (
            (MAY, None, False, False, False),
            (MAY, None, False, True, False),
        ),  # archived stays counted
        (
            (MAY, None, True, False, False),
            (MAY, TRASHED, True, False, False),
        ),  # out of view either way
    ],
)
def test_the_writer_leaves_the_counts_alone_when_the_view_of_the_photo_did_not_move(
    before: tuple[Any, ...] | None, after: tuple[Any, ...]
) -> None:
    assert _recounts(_store(_written(7, before, after))) == []


# --- the person's page ------------------------------------------------------------------------


def _row(entity_key: int = 5) -> Any:
    return SimpleNamespace(entity_key=entity_key, person_id=uuid.UUID(int=entity_key))


def _record(*, open_: bool) -> SessionRecord:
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
        elevated_at=now if open_ else None,
        elevated_until=now + dt.timedelta(minutes=10) if open_ else None,
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='user',
        is_owner=False,
        state='active',
    )


def _stub_page(monkeypatch: pytest.MonkeyPatch, *, only_locked: bool) -> list[str]:
    served: list[str] = []

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def require(*_a: Any) -> Any:
        return _row()

    async def people_filter(*_a: Any) -> Any:
        return exclusion_filters.ViewFilter()

    async def read_person(*_a: Any) -> str:
        served.append('served')
        return 'person'

    monkeypatch.setattr(listing, 'project_tx', tx)
    monkeypatch.setattr(listing, 'require_person', require)
    monkeypatch.setattr(listing, 'people_filter', people_filter)
    monkeypatch.setattr(listing, 'read_person', read_person)
    monkeypatch.setattr(reads, 'only_in_locked_photos', AsyncMock(return_value=only_locked))
    return served


def test_a_person_only_in_locked_photos_is_404_while_the_folder_is_shut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _stub_page(monkeypatch, only_locked=True)
    with locked_access.bound(None), pytest.raises(RequestRejectedError) as shut:
        asyncio.run(listing.person_detail(MagicMock(), PROJECT, 'p'))
    assert shut.value.status_code == 404
    with locked_access.bound(_record(open_=False)), pytest.raises(RequestRejectedError):
        asyncio.run(listing.person_detail(MagicMock(), PROJECT, 'p'))
    assert served == []


def test_a_person_only_in_locked_photos_is_served_to_a_session_with_the_folder_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _stub_page(monkeypatch, only_locked=True)
    with locked_access.bound(_record(open_=True)):
        asyncio.run(listing.person_detail(MagicMock(), PROJECT, 'p'))
    assert served == ['served']


def test_a_person_with_a_photo_outside_the_folder_is_served_whatever_the_folder_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _stub_page(monkeypatch, only_locked=False)
    with locked_access.bound(None):
        asyncio.run(listing.person_detail(MagicMock(), PROJECT, 'p'))
    assert served == ['served']


# --- the filter the people surfaces take -----------------------------------------------------


@pytest.mark.parametrize('holds_one', [False, True])
def test_the_people_filter_adds_hidden_and_trashed_only_for_a_library_that_holds_one(
    monkeypatch: pytest.MonkeyPatch, holds_one: bool
) -> None:
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(scalar_one=lambda: holds_one))
    base = exclusion_filters.ViewFilter(where=('NOT s.locked',), params={'xlk_project': PROJECT})
    monkeypatch.setattr(exclusion_filters, 'view_filter', AsyncMock(return_value=base))
    view = asyncio.run(exclusion_filters.people_filter(session, PROJECT))
    assert session.execute.await_count == 1
    probe = _sql(session.execute.await_args.args[0])
    assert 'hidden' in probe
    assert 'trashed_at IS NOT NULL' in probe
    if holds_one:
        assert view.where == ('NOT s.locked', 'NOT s.hidden', 's.trashed_at IS NULL')
    else:
        assert view is base
