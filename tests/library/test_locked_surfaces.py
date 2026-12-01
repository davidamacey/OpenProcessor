"""A locked photo is on no surface but the folder's own list (chapter 13, INTERFACE section 10).

Offline: the walk over the route table (the folder's list is the one photo list that is not asked to leave
locked photos out), and the folder's list read through the one query builder. The database tier (a library with
a locked photo, every list, count, search and file route) is the second half of this module and runs in the
wave: ``-m db``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_walk import LIBRARY, list_routes, locked_list_routes

from src.domain.account_records import SessionRecord
from src.services.accounts import AccountRefusalError, locked_access
from src.services.library import locked, query


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class BuildCalled(BaseException):
    """Raised by the probe in place of ``query.build``; carries the list it was asked for."""

    def __init__(self, spec: query.ListSpec) -> None:
        super().__init__('build')
        self.spec = spec


def _open_session() -> SessionRecord:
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
        elevated_at=now,
        elevated_until=now + dt.timedelta(minutes=10),
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='user',
        is_owner=False,
        state='active',
    )


def test_the_folders_own_list_is_the_one_photo_list_outside_the_view_rule() -> None:
    folder = {r.path.removeprefix(LIBRARY) for r in locked_list_routes()}
    assert folder == {'locked/photos'}
    assert folder.isdisjoint({r.path.removeprefix(LIBRARY) for r in list_routes()})


@pytest.mark.asyncio
async def test_the_folders_list_is_the_locked_list_through_the_one_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    def probe(_scope: Any, spec: query.ListSpec, **_kw: Any) -> Any:
        raise BuildCalled(spec)

    monkeypatch.setattr(locked, 'project_tx', no_tx)
    monkeypatch.setattr(query, 'library_scope', AsyncMock(return_value=MagicMock()))
    monkeypatch.setattr(query, 'build', probe)
    with locked_access.bound(_open_session()), pytest.raises(BuildCalled) as built:
        await locked.list_page(MagicMock(), uuid.uuid4(), q='beach', cursor=None, limit=10)
    spec = built.value.spec
    assert (spec.filter.visibility, spec.filter.text, spec.order) == ('locked', 'beach', 'taken')


@pytest.mark.asyncio
async def test_a_shut_folder_lists_nothing_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_scope = AsyncMock()
    monkeypatch.setattr(query, 'library_scope', library_scope)
    with pytest.raises(AccountRefusalError) as shut:
        await locked.list_page(MagicMock(), uuid.uuid4(), q=None, cursor=None, limit=10)
    assert (shut.value.status, shut.value.code) == (403, 'locked_folder_locked')
    library_scope.assert_not_called()
