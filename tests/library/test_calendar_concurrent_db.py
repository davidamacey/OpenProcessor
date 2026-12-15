"""Two Google sign-ins of one address finishing at the same moment make one account (pending the wave
run: needs the test database).

Both ``complete`` calls list the calendars, then meet at a barrier just before the account statement, so
both are in their write transaction before either has written. The statement is ``INSERT ... ON CONFLICT``
on ``uq_calendar_accounts_google_identity``, so the second waits for the first and updates its row. Without
that index the statement is refused by the database and the test is red.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from urllib.parse import quote

import pytest
from _calendar_fakes import BOTH, CODE, GoogleWorld, secrets_folder
from db._library_people_seed import PeopleWorld, new_people_world
from fixtures.fake_valkey import FakeValkey

from src.db.repos import library_calendar as repo
from src.db.session import async_session_factory
from src.services.library.calendar import accounts, google_auth
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def w(pg) -> PeopleWorld:
    return new_people_world(pg)


def _back(state: str) -> str:
    return f'http://127.0.0.1:5184/?state={state}&code={quote(CODE)}&scope={quote(BOTH)}'


def test_two_completes_at_once_make_one_account(
    w: PeopleWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets_folder(tmp_path, monkeypatch)
    GoogleWorld().install(monkeypatch)
    monkeypatch.setattr(google_auth, 'valkey_client', FakeValkey())
    slug = w.record.slug
    real = repo.upsert_google_account

    async def go() -> list[str]:
        started = [
            await accounts.start_google(fake_session(), w.project, slug, None) for _ in range(2)
        ]
        meeting = asyncio.Barrier(2)

        async def meet(*args, **kwargs):
            await asyncio.wait_for(meeting.wait(), 20)
            return await real(*args, **kwargs)

        monkeypatch.setattr(repo, 'upsert_google_account', meet)

        async def one(state: str) -> str:
            async with async_session_factory()() as session:
                return (
                    await accounts.complete_google(session, w.project, slug, _back(state))
                ).account_id

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(s.state)) for s in started]
        return [t.result() for t in tasks]

    with w.bound():
        first, second = asyncio.run(go())
    assert first == second
    rows = w.sql(
        "SELECT count(*) FROM calendar_accounts WHERE project_id = %s AND provider = 'google'",
        w.project,
    )
    assert rows[0][0] == 1
    assert (
        w.sql('SELECT count(*) FROM calendar_sources WHERE project_id = %s', w.project)[0][0] == 2
    )
