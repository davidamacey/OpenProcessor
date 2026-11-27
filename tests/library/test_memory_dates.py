"""The library's day in the memories package and the settings that decide it: the setting, the date the
two "today" rule fields count from, and (db tier, pending the wave run) the rule fields and the build
with a zone set. The tick part of the day is in ``test_memory_ticks.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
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
        return asyncio.run(settings.local_today(None, uuid.UUID(int=1), EARLY))  # type: ignore[arg-type]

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
    """Three photos taken on 15 June, 14 June and 13 June of 2021 (local wall-clock times)."""
    project = library_project(pg, 'md')
    keys = asyncio.run(library_photos(project, 3))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for key, day in zip(keys, ('2021-06-15', '2021-06-14', '2021-06-13'), strict=True):
            conn.execute(
                'UPDATE photo_state SET taken_local = %s::timestamp + interval %s WHERE photo_key = %s',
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
