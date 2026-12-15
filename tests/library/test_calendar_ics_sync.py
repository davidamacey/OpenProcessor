"""The sync of a calendar link: fetch with its validator, parse, one guarded write, and a failure kept as a word."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _calendar_fakes import PROJECT, FakeTx, secrets_folder
from _calendar_sync_fakes import FakeCtx, SyncRepo

from src.services.library.calendar import (
    google_sync,
    ics_fetch,
    ics_sync,
    secrets as calendar_secrets,
    sync_common,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from src.services.library.calendar.ics_fetch import FetchCode

URL = 'https://cal.example.org/secret/TOKEN-CANARY-3K/anna.ics'


def _ics(*uids: str, name: str | None = 'Family') -> bytes:
    head = f'X-WR-CALNAME:{name}\r\n' if name else ''
    body = ''.join(
        f'BEGIN:VEVENT\r\nUID:{u}\r\nDTSTAMP:20260101T000000Z\r\nSUMMARY:{u}\r\n'
        'DTSTART;VALUE=DATE:20260301\r\nDESCRIPTION:words\r\nEND:VEVENT\r\n'
        for u in uids
    )
    return f'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\n{head}{body}END:VCALENDAR\r\n'.encode()


class World:
    def __init__(self, repo: SyncRepo, tx: FakeTx) -> None:
        self.repo, self.tx = repo, tx
        self.keep_description = False
        self.account = repo.put_account('cal.example.org', provider='ics_url')
        sealed = calendar_secrets.seal(URL)
        repo.secrets[self.account.account_key] = (sealed.ciphertext, sealed.key_id)
        self.source = repo.add_source(self.account.account_key, 'ics', time_zone='UTC')
        self.answers: list[Any] = []
        self.asked: list[tuple[str, str | None]] = []
        self.open_during_fetch: list[bool] = []
        self.retitled: list[tuple[str, str]] = []
        self.matched: list[tuple[int, list[str]]] = []

    async def fetch(self, url: str, validator: str | None = None) -> ics_fetch.Fetched:
        self.asked.append((url, validator))
        self.open_during_fetch.append(self.tx.open)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run(self, provider_override: str | None = None) -> Any:
        return asyncio.run(google_sync.run_account_sync(FakeCtx(self.account.account_id, self.tx)))

    def stored(self) -> dict[str, dict[str, Any]]:
        return self.repo.stored[self.source.source_key]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    secrets_folder(tmp_path, monkeypatch)
    repo, tx = SyncRepo(), FakeTx()
    made = World(repo, tx)

    async def read_values(session: Any, project: uuid.UUID) -> Any:
        return SimpleNamespace(calendar_store_descriptions=made.keep_description)

    async def retitle(session: Any, project: Any, source_key: int, title: str, zone: str) -> None:
        made.retitled.append((title, zone))
        made.repo.src[source_key].title, made.repo.src[source_key].time_zone = title, zone

    @asynccontextmanager
    async def bound(ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    for module in (google_sync, sync_common, ics_sync):
        monkeypatch.setattr(module, 'repo', repo)
    monkeypatch.setattr(google_sync, 'settings', SimpleNamespace(read_values=read_values))
    monkeypatch.setattr(google_sync, 'bound_job_project', bound)
    monkeypatch.setattr(ics_sync, 'ics_repo', SimpleNamespace(retitle_source=retitle))
    monkeypatch.setattr(ics_sync.ics_fetch, 'fetch', made.fetch)

    async def match_changed(session: Any, project: Any, source_key: int, ids: list[str]) -> int:
        made.matched.append((source_key, ids))
        return 0

    monkeypatch.setattr(ics_sync, 'matching', SimpleNamespace(match_changed=match_changed))
    return made


def test_the_first_sync_stores_the_entries_the_validator_and_the_calendar_title(
    world: World,
) -> None:
    world.answers = [ics_fetch.Fetched(_ics('a', 'b'), 'etag:"v1"')]
    result = world.run()
    assert result == {'sources': 1, 'upserted': 2, 'deleted': 0}
    assert sorted(world.stored()) == ['a', 'b']
    assert world.source.sync_token == 'etag:"v1"'
    assert world.retitled == [('Family', 'UTC')]
    assert world.repo.account_errors[world.account.account_key] is None
    assert world.asked == [(URL, None)]


def test_the_entries_of_a_pass_are_matched_and_an_unchanged_calendar_is_not(world: World) -> None:
    world.answers = [
        ics_fetch.Fetched(_ics('a', 'b'), 'etag:"v1"'),
        ics_fetch.Fetched(None, 'etag:"v1"'),
    ]
    world.run()
    world.run()
    assert world.matched == [(world.source.source_key, ['a', 'b'])]


def test_a_second_sync_sends_the_validator_and_a_304_changes_nothing(world: World) -> None:
    world.answers = [
        ics_fetch.Fetched(_ics('a'), 'etag:"v1"'),
        ics_fetch.Fetched(None, 'etag:"v1"'),
    ]
    world.run()
    before = dict(world.stored())
    assert world.run() == {'status': 'unchanged'}
    assert world.asked[1] == (URL, 'etag:"v1"')
    assert world.stored() == before


def test_an_entry_the_calendar_dropped_is_deleted_on_the_next_sync(world: World) -> None:
    world.answers = [
        ics_fetch.Fetched(_ics('a', 'b'), 'etag:"1"'),
        ics_fetch.Fetched(_ics('a'), 'etag:"2"'),
    ]
    world.run()
    result = world.run()
    assert sorted(world.stored()) == ['a']
    assert result['deleted'] == 1


def test_the_description_is_stored_only_when_the_setting_says_so(world: World) -> None:
    world.answers = [ics_fetch.Fetched(_ics('a'), None)] * 2
    world.run()
    assert world.stored()['a']['description'] is None
    world.keep_description = True
    world.run()
    assert world.stored()['a']['description'] == 'words'


@pytest.mark.parametrize('code', ['calendar_url_denied', 'ics_unreachable', 'ics_too_large'])
def test_a_refused_or_unreachable_link_is_a_word_on_the_account_and_keeps_the_entries(
    world: World, code: FetchCode
) -> None:
    world.answers = [
        ics_fetch.Fetched(_ics('a'), 'etag:"1"'),
        ics_fetch.FetchError(code, 'x'),
    ]
    world.run()
    result = world.run()
    assert result.result == {'status': 'failed', 'reason': code}
    assert world.repo.account_errors[world.account.account_key] == code
    assert sorted(world.stored()) == ['a']
    assert world.source.sync_token == 'etag:"1"'


def test_text_that_is_not_a_calendar_is_a_word_too(world: World) -> None:
    world.answers = [ics_fetch.Fetched(b'<html>login</html>', None)]
    result = world.run()
    assert result.result == {'status': 'failed', 'reason': 'ics_invalid'}
    assert world.stored() == {}


def test_a_secret_no_key_opens_is_a_word_and_no_request_is_made(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.repo.secrets[world.account.account_key] = (b'not-a-fernet-token', 'x')
    result = world.run()
    assert result.result == {'status': 'failed', 'reason': 'secret_unreadable'}
    assert world.asked == []


def test_no_transaction_is_open_while_the_link_is_fetched(world: World) -> None:
    world.answers = [ics_fetch.Fetched(_ics('a'), None)]
    world.run()
    assert world.open_during_fetch == [False]


def test_a_disconnected_account_gets_no_write(world: World) -> None:
    async def disconnect_then_answer(url: str, validator: str | None = None) -> ics_fetch.Fetched:
        world.repo.secrets[world.account.account_key] = (None, None)
        return ics_fetch.Fetched(_ics('a'), 'etag:"1"')

    ics_sync.ics_fetch.fetch = disconnect_then_answer
    assert world.run() == {'status': 'disconnected'}
    assert world.stored() == {}


def test_a_file_account_is_not_synced(world: World) -> None:
    world.repo.rows[world.account.account_key] = world.account.__class__(
        **{**world.account.__dict__, 'provider': 'ics_file'}
    )
    assert world.run() == {'status': 'gone'}
    assert world.asked == []


def test_the_window_covers_the_oldest_photo_to_a_year_ahead(world: World) -> None:
    world.repo.first_photo = dt.date(2020, 1, 1)
    old = _ics('old').replace(b'20260301', b'20200601')
    world.answers = [ics_fetch.Fetched(old, None)]
    world.run()
    assert 'old' in world.stored()
