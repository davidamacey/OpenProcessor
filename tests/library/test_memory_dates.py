"""The library's day in the memories package and the settings that decide it: the setting, the date the
two "today" rule fields count from, and (db tier, pending the wave run) the rule fields and the build
with a zone set, and the three hourly ticks that start a library's night jobs at its local hours."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.library_filter import LibraryScope
from src.db.queries.library_filter.time import condition
from src.db.session import async_session_factory, project_tx
from src.domain.library_day import local_day
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_create import LibrarySettingsPatch
from src.services.library import query, settings
from src.services.periodic import library_exclusion, library_meanings, library_memories
from src.services.periodic.runner import TickProject, TickReport
from tests._fake_args import fake_project_record, fake_session


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


EARLY = dt.datetime(2026, 6, 14, 11, 0, tzinfo=dt.UTC)
"""11:00 UTC on 14 June: already 15 June at UTC+13, still 14 June at UTC-10."""


def _patch(**fields: object) -> LibrarySettingsPatch:
    return LibrarySettingsPatch.model_validate({'expected_revision': 0, **fields})


def test_a_library_with_no_zone_reads_none() -> None:
    assert settings.values_of({}).time_zone is None


def test_a_zone_name_is_stored_and_null_clears_it() -> None:
    stored = settings.patched({}, _patch(time_zone='Pacific/Auckland'))
    assert stored == {'time_zone': 'Pacific/Auckland'}
    assert settings.patched(stored, _patch(time_zone=None)) == {'time_zone': None}


@pytest.mark.parametrize('name', ['Mars/Olympus', '', '../etc/passwd', 'america/new_york'])
def test_a_name_no_zone_has_is_refused_with_422(name: str) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(time_zone=name))
    assert raised.value.status_code == 422


def test_the_options_are_the_sorted_names_and_accept_what_they_hold() -> None:
    options = settings.time_zone_options()
    assert options == sorted(options)
    assert 'UTC' in options
    assert settings.patched({}, _patch(time_zone=options[0])) == {'time_zone': options[0]}


def test_local_today_is_the_date_in_the_libraries_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    zone: dict[str, str | None] = {'name': 'Pacific/Tongatapu'}

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield None

    async def read(_session: Any, _project: Any) -> Any:
        return settings.values_of({'time_zone': zone['name']})

    monkeypatch.setattr(settings, 'project_tx', tx)
    monkeypatch.setattr(settings, 'read_values', read)

    def today() -> dt.date:
        return asyncio.run(settings.local_today(fake_session(), uuid.UUID(int=1), EARLY))

    assert today() == dt.date(2026, 6, 15)
    zone['name'] = 'Pacific/Honolulu'
    assert today() == dt.date(2026, 6, 14)
    zone['name'] = None
    assert today() == dt.date(2026, 6, 14)


def test_the_two_day_rule_fields_count_from_the_scopes_day_and_bind_it() -> None:
    scope = LibraryScope(project_id=uuid.UUID(int=1), today=dt.date(2026, 6, 15))
    for field, op, value in (('on_this_day', 'is', True), ('taken_within_days', 'lte', 7)):
        b = Binder()
        sql = condition(field, op, value, scope, b)
        assert 'LOCALTIMESTAMP' not in sql
        assert dt.date(2026, 6, 15) in b.params.values()


def test_a_scope_that_is_not_a_librarys_keeps_the_database_clock() -> None:
    for scope in (FilterScope(), LibraryScope(project_id=uuid.UUID(int=1))):
        assert 'LOCALTIMESTAMP' in condition('on_this_day', 'is', True, scope, Binder())
        assert 'LOCALTIMESTAMP' in condition('taken_within_days', 'lte', 7, scope, Binder())


# --- database tier (pending the wave run) ----------------------------------------------------------


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """Three photos taken on 15 June, 14 June and 13 June of 2026 (local wall-clock times)."""
    project = library_project(pg, 'md')
    keys = asyncio.run(library_photos(project, 3))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for key, day in zip(keys, ('2026-06-15', '2026-06-14', '2026-06-13'), strict=True):
            conn.execute(
                'UPDATE photo_state SET taken_local = %s::timestamp + %s::interval WHERE photo_key = %s',
                (day, '12 hours', key),
            )
    return {'project': project, 'keys': keys}


async def _keys_for(
    project: uuid.UUID, zone: str | None, field: str, op: str, value: Any
) -> set[int]:
    values = settings.values_of({'time_zone': zone})
    async with async_session_factory()() as session, project_tx(session, project):
        rule = {'match': 'all', 'rules': [{'field': field, 'op': op, 'value': value}]}
        scope = await query.library_scope(session, project, rules=(rule,))
        scope = LibraryScope(**{**scope.__dict__, 'today': settings.day_of(values, EARLY)})
        built = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=rule))
        sql = f'SELECT s.photo_key FROM photo_state s WHERE {" AND ".join(built.where)}'  # nosec B608
        return {int(r[0]) for r in await session.execute(text(sql), dict(built.params))}


@pytest.mark.db
@pytest.mark.asyncio
async def test_on_this_day_turns_over_at_the_libraries_midnight(world: dict[str, Any]) -> None:
    first, second, _third = world['keys']
    # EARLY is 15 June at UTC+13 and 14 June at UTC-10: the same instant lists two different days
    assert await _keys_for(world['project'], 'Pacific/Tongatapu', 'on_this_day', 'is', True) == {
        first
    }
    assert await _keys_for(world['project'], 'Pacific/Honolulu', 'on_this_day', 'is', True) == {
        second
    }
    assert await _keys_for(world['project'], None, 'on_this_day', 'is', True) == {second}


@pytest.mark.db
@pytest.mark.asyncio
async def test_taken_within_days_counts_from_the_libraries_day(world: dict[str, Any]) -> None:
    first, second, third = world['keys']
    # from the start of the local day, 1 day back: 14 June 00:00 on, so the 15th and the 14th
    assert await _keys_for(
        world['project'], 'Pacific/Tongatapu', 'taken_within_days', 'lte', 1
    ) == {
        first,
        second,
    }
    # Honolulu's day is the 14th: 13 June 00:00 on holds all three
    assert await _keys_for(world['project'], 'Pacific/Honolulu', 'taken_within_days', 'lte', 1) == {
        first,
        second,
        third,
    }


def test_the_day_of_an_instant_is_the_one_the_scope_gets() -> None:
    values = settings.values_of({'time_zone': 'Pacific/Tongatapu'})
    assert settings.day_of(values, EARLY) == local_day(EARLY, 'Pacific/Tongatapu')


# --- the hourly ticks ------------------------------------------------------------------------------


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class Ticks:
    """The three nightly ticks run hour by hour for libraries in different zones; what each started."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, zones: dict[str, str | None]) -> None:
        self.zones = zones
        self.projects = {slug: uuid.uuid5(uuid.UUID(int=5), slug) for slug in zones}
        self.started: list[tuple[str, str, str]] = []
        """``(job kind, key, slug)`` in the order started."""
        self.audits = 0

        async def each(_lock: int, body: Any, *, task: str) -> TickReport:
            del task
            for slug, project in self.projects.items():
                record = SimpleNamespace(kind='library')
                await body(TickProject(project, slug, 1, fake_project_record(record)))
            return TickReport()

        async def read(_session: Any, project: uuid.UUID) -> Any:
            slug = next(s for s, p in self.projects.items() if p == project)
            return settings.values_of({'time_zone': self.zones[slug]})

        @asynccontextmanager
        async def tx(_session: Any, _project: Any) -> Any:
            yield None

        async def start(project: uuid.UUID, kind: str, key: str, **_k: Any) -> bool:
            slug = next(s for s, p in self.projects.items() if p == project)
            self.started.append((kind, key, slug))
            return True

        async def wants(*_a: Any) -> bool:
            return True

        async def check(_project: uuid.UUID) -> list[uuid.UUID]:
            self.audits += 1
            return [uuid.UUID(int=77)]

        monkeypatch.setattr(settings, 'read_values', read)
        monkeypatch.setattr(settings, 'project_tx', tx)
        for module in (library_memories, library_meanings, library_exclusion):
            monkeypatch.setattr(module, 'for_each_project', each)
            monkeypatch.setattr(module, 'start_job_or_busy', start)
            monkeypatch.setattr(module, 'async_session_factory', lambda: _Session)
        monkeypatch.setattr(library_meanings, 'wants_run', wants)
        monkeypatch.setattr(library_exclusion, 'nightly_check', check)

    def run(self, module: Any, now: dt.datetime) -> list[tuple[str, str, str]]:
        before = len(self.started)
        asyncio.run(module.tick(now))
        return self.started[before:]

    def hourly(self, start: dt.datetime, hours: int) -> dict[str, dict[str, dt.datetime]]:
        """The first instant each ``(job kind)`` key was started, over the beat of ``hours`` hours:
        meanings at minute 30, the other two at minute 0 (``beat_schedule``)."""
        first: dict[str, dict[str, dt.datetime]] = {}
        for h in range(hours):
            at = start + dt.timedelta(hours=h)
            for module, minute in (
                (library_meanings, 30),
                (library_exclusion, 0),
                (library_memories, 0),
            ):
                when = at.replace(minute=minute)
                for kind, key, slug in self.run(module, when):
                    first.setdefault(slug, {}).setdefault(f'{kind}|{key}', when)
        return first


def _ticks(monkeypatch: pytest.MonkeyPatch, **zones: str | None) -> Ticks:
    return Ticks(monkeypatch, zones)


def _at(day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(2026, 6, day, hour, minute, tzinfo=dt.UTC)


def test_a_library_with_no_zone_builds_at_03_utc_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = _ticks(monkeypatch, plain=None)
    assert ticks.run(library_memories, _at(14, 2)) == []
    assert ticks.run(library_memories, _at(14, 3)) == [
        ('library_memories_build', 'library_memories:plain:2026-06-14', 'plain')
    ]


def test_a_later_hour_of_the_same_local_day_names_the_same_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = _ticks(monkeypatch, plain=None)
    first = ticks.run(library_memories, _at(14, 3))
    later = ticks.run(library_memories, _at(14, 4))
    assert [k for _, k, _ in later] == [k for _, k, _ in first]  # one idempotency key: one job
    assert ticks.run(library_memories, _at(15, 3))[0][1] == 'library_memories:plain:2026-06-15'


def test_each_library_builds_at_its_own_local_03_and_names_its_own_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = _ticks(monkeypatch, ny='America/New_York', nz='Pacific/Auckland', plain=None)
    first = ticks.hourly(_at(13, 0), 48)
    build = 'library_memories_build|library_memories'
    assert first['ny'][f'{build}:ny:2026-06-14'] == _at(14, 7)  # 03:00 at UTC-4
    assert first['nz'][f'{build}:nz:2026-06-14'] == _at(13, 15)  # 03:00 at UTC+12
    assert first['plain'][f'{build}:plain:2026-06-14'] == _at(14, 3)


@pytest.mark.parametrize(
    'zone', [None, 'Pacific/Tongatapu', 'Pacific/Honolulu', 'Asia/Kathmandu', 'Europe/Lisbon']
)
def test_the_meanings_then_the_exclusion_check_then_the_build_in_every_zone(
    monkeypatch: pytest.MonkeyPatch, zone: str | None
) -> None:
    ticks = _ticks(monkeypatch, lib=zone)
    first = ticks.hourly(_at(13, 0), 72)['lib']
    day = local_day(_at(14, 12), zone).isoformat()
    meanings = first[f'library_meanings_build|library_meanings:lib:{day}']
    exclusion = first[f'library_exclusion_sweep|library_exclusion_sweep:{uuid.UUID(int=77)}:{day}']
    build = first[f'library_memories_build|library_memories:lib:{day}']
    assert meanings < exclusion < build


def test_the_exclusion_check_runs_in_its_one_local_hour_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = _ticks(monkeypatch, lib='Pacific/Tongatapu')
    ticks.hourly(_at(13, 0), 24)
    assert ticks.audits == 1  # it writes an audit row each run: one a local day, not one an hour
