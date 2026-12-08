"""The calendars of an account: the list, the switches and "sync now" (the job start is a recorder)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx
from _calendar_sync_fakes import SyncRepo

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_calendar import CalendarSourcesPatch
from src.services.library.calendar import sources


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.repo = SyncRepo()
        self.started: list[tuple[str, uuid.UUID, dict[str, Any], str]] = []
        self.account = self.repo.put_account('anna@example.org')
        self.family = self.repo.add_source(self.account.account_key, 'family', enabled=False)
        self.work = self.repo.add_source(self.account.account_key, 'work', enabled=True)

        async def start(
            session: Any,
            kind: str,
            project: uuid.UUID,
            *,
            params: dict[str, Any],
            requested_by: str,
        ) -> Any:
            self.started.append((kind, project, params, requested_by))
            return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=7)))

        async def no_counts(*a: Any, **k: Any) -> dict[int, tuple[int, int]]:
            return {}

        monkeypatch.setattr(sources.matches_repo, 'trust_counts', no_counts)
        monkeypatch.setattr(sources, 'repo', self.repo)
        monkeypatch.setattr(sources, 'project_tx', FakeTx())
        monkeypatch.setattr(sources, 'start_job', start)

    @property
    def wire_id(self) -> str:
        return str(self.account.account_id)

    def source_id(self, source: Any) -> str:
        return str(self.repo.ids[source.source_key])

    def run(self, call: Any) -> Any:
        return asyncio.run(call)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def refusal(world: World, call: Any) -> tuple[int, str]:
    with pytest.raises(RequestRejectedError) as caught:
        world.run(call)
    return caught.value.status_code, caught.value.detail['error']


def test_the_list_serves_each_calendar_with_its_switch(world: World) -> None:
    listed = world.run(sources.list_sources(NO_SESSION, PROJECT, world.wire_id))
    assert [(s.title, s.enabled) for s in listed.sources] == [('family', False), ('work', True)]
    assert listed.sources[0].last_synced_at is None


def test_the_switches_apply_in_one_request_and_the_answer_is_the_new_list(world: World) -> None:
    body = CalendarSourcesPatch.model_validate(
        {
            'sources': [
                {'source_id': world.source_id(world.family), 'enabled': True},
                {'source_id': world.source_id(world.work), 'enabled': False},
            ]
        }
    )
    done = world.run(sources.patch_sources(NO_SESSION, PROJECT, world.wire_id, body))
    assert [(s.title, s.enabled) for s in done.sources] == [('family', True), ('work', False)]


def test_a_calendar_the_account_does_not_hold_changes_nothing(world: World) -> None:
    body = CalendarSourcesPatch.model_validate(
        {
            'sources': [
                {'source_id': world.source_id(world.family), 'enabled': True},
                {'source_id': str(uuid.uuid4()), 'enabled': True},
            ]
        }
    )
    assert refusal(world, sources.patch_sources(NO_SESSION, PROJECT, world.wire_id, body)) == (
        404,
        'not_found',
    )
    assert world.family.enabled is False
    bad = CalendarSourcesPatch.model_validate({'sources': [{'source_id': 'nope', 'enabled': True}]})
    assert refusal(world, sources.patch_sources(NO_SESSION, PROJECT, world.wire_id, bad)) == (
        404,
        'not_found',
    )


def test_an_unknown_account_is_a_404_everywhere(world: World) -> None:
    for wanted in (str(uuid.uuid4()), 'nope'):
        assert refusal(world, sources.list_sources(NO_SESSION, PROJECT, wanted)) == (
            404,
            'not_found',
        )
        assert refusal(world, sources.start_sync(NO_SESSION, PROJECT, wanted)) == (404, 'not_found')


def test_sync_now_starts_the_job_of_the_account(world: World) -> None:
    ref = world.run(sources.start_sync(NO_SESSION, PROJECT, world.wire_id))
    assert world.started == [
        ('library_calendar_sync', PROJECT, {'account_id': world.wire_id}, 'api')
    ]
    assert (ref.kind, ref.id) == ('library_calendar_sync', str(uuid.UUID(int=7)))


def test_sync_now_refuses_until_the_person_reconnects(world: World) -> None:
    world.run(
        world.repo.mark_needs_reauth(
            NO_SESSION, PROJECT, world.account.account_key, 'grant_revoked'
        )
    )
    assert refusal(world, sources.start_sync(NO_SESSION, PROJECT, world.wire_id)) == (
        409,
        'calendar_needs_reauth',
    )
    assert world.started == []


@pytest.mark.parametrize('over', [{'status': 'disabled'}, {'provider': 'ics_file'}])
def test_sync_now_refuses_an_account_that_is_not_a_connected_google_account(
    world: World, over: dict[str, str]
) -> None:
    other = world.repo.put_account('b@example.org', **over)
    assert refusal(world, sources.start_sync(NO_SESSION, PROJECT, str(other.account_id))) == (
        409,
        'invalid_transition',
    )
    assert world.started == []
