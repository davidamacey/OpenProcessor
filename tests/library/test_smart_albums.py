"""Smart albums: one statement per page of counts and covers, the timeout answer, ``rule_invalid``,
the stored rule as a filter and the ``smart_album`` neighbour context.

The offline tests stub the session; the ``db`` tests (pending the wave run) store real rows.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from fastapi import HTTPException, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import LibraryScope, exact_count_sql, rule_fields
from src.db.repos import library_smart_albums
from src.db.repos.photo_reads import PictureRef
from src.db.session import async_session_factory, project_tx
from src.domain.holidays import holiday_token
from src.domain.library_filter import LibraryFilterSpec
from src.domain.points_of_interest import POINT_NOT_LOADED
from src.routers.curation import library_timeline
from src.schemas.curation.library_organise import PageQuery, TimelinePhotosQuery
from src.schemas.curation.library_rules import LibraryRule, RulePreviewRequest, SmartAlbumWrite
from src.services.library import query, smart_albums, timeline


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


PROJECT = uuid.uuid4()
FAVOURITES = {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}


def _row(i: int, rule: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'smart_album_id': uuid.uuid4(),
        'title': f'album {i}',
        'kind': 'smart_album',
        'rule': rule or FAVOURITES,
        'pinned': False,
        'revision': 1,
        'smart_album_key': i + 1,
        'state': 'saved',
        'mode': 'sync',
        'calendar_event_key': None,
    }


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``smart_albums`` with the scope read and the budgeted read replaced by recorders."""
    calls: dict[str, Any] = {'statements': []}

    async def rows(_session: Any, statement: Any, params: Any, budget_ms: int) -> Any:
        calls['statements'].append((str(statement), params, budget_ms))
        return calls.get('answer')

    monkeypatch.setattr(library_smart_albums, 'rows_in_budget', rows)
    monkeypatch.setattr(
        query,
        'library_scope',
        AsyncMock(return_value=LibraryScope(project_id=PROJECT, location_policy='store')),
    )
    monkeypatch.setattr(smart_albums, 'project_api_base', lambda: '/curation/projects/memories')

    async def pictures(_session: Any, keys: Any) -> dict[int, PictureRef]:
        calls['pinned'] = list(keys)
        return {k: PictureRef(uuid.UUID(int=k).hex, f'{k:012x}') for k in keys}

    monkeypatch.setattr(smart_albums, 'pin_pictures', pictures)
    return calls


@pytest.mark.asyncio
async def test_a_page_of_50_smart_albums_is_one_statement(stubbed: dict[str, Any]) -> None:
    session = MagicMock(spec=AsyncSession)
    rows = [_row(i) for i in range(50)]
    stubbed['answer'] = [(i, 10_001 if i == 0 else i, i + 1) for i in range(50)]
    albums = await smart_albums.counted(session, PROJECT, rows)
    assert len(stubbed['statements']) == 1
    sql, params, budget = stubbed['statements'][0]
    assert sql.count(' UNION ALL ') == 49
    assert budget == smart_albums.SMART_ALBUM_PAGE_BUDGET_MS
    assert params['cap_plus'] == 10_001
    session.execute.assert_not_called()
    assert (albums[0].count, albums[0].count_capped) == (10_000, True)
    assert (albums[7].count, albums[7].count_capped, albums[7].count_unknown) == (7, False, False)
    assert len(stubbed['pinned']) == 50  # the covers of the page are read in one statement
    assert albums[7].cover_url == (
        f'/curation/projects/memories/images/{uuid.UUID(int=8).hex}/thumbnail?c={8:012x}'
    )


@pytest.mark.asyncio
async def test_a_timeout_answers_count_unknown_for_the_page(stubbed: dict[str, Any]) -> None:
    stubbed['answer'] = None
    albums = await smart_albums.counted(
        MagicMock(spec=AsyncSession), PROJECT, [_row(i) for i in range(3)]
    )
    assert [(a.count, a.count_unknown, a.cover_url) for a in albums] == [(0, True, None)] * 3


@pytest.mark.asyncio
async def test_an_invalid_rule_answers_422_rule_invalid_with_its_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(library_timeline, 'current_project_id', lambda: PROJECT)
    bad = LibraryRule.model_validate(
        {
            'match': 'all',
            'rules': [
                {'field': 'favourite', 'op': 'is', 'value': True},
                {'group': {'match': 'any', 'rules': [{'field': 'geo', 'op': 'x', 'value': 1}]}},
            ],
        }
    )
    session = MagicMock(spec=AsyncSession)
    body = SmartAlbumWrite(title='Bad', kind='smart_album', rule=bad)
    with pytest.raises(HTTPException) as caught:
        await library_timeline.post_smart_album(session, body)
    assert caught.value.status_code == 422
    detail: Any = caught.value.detail
    assert detail == {
        'error': 'rule_invalid',
        'message': "unknown field 'geo'",
        'path': 'rules[1].group.rules[0].field',
    }
    with pytest.raises(HTTPException) as preview:
        await library_timeline.post_smart_album_preview(
            MagicMock(spec=Request), session, RulePreviewRequest(rule=bad)
        )
    assert preview.value.status_code == 422
    session.execute.assert_not_called()


GONE = f'point:{uuid.UUID(int=77)}'
NEAR_GONE = {'match': 'all', 'rules': [{'field': 'place', 'op': 'contains_any', 'value': [GONE]}]}


def _landmark_gone(monkeypatch: pytest.MonkeyPatch) -> str:
    """The loaded places of interest lack the landmark of :data:`NEAR_GONE`; the sentence that says so."""
    scope = LibraryScope(
        project_id=PROJECT, location_policy='store', loaded_points={str(uuid.UUID(int=77)): False}
    )
    monkeypatch.setattr(query, 'library_scope', AsyncMock(return_value=scope))
    return POINT_NOT_LOADED.format(key=GONE)


@pytest.mark.asyncio
async def test_an_album_whose_landmark_is_gone_is_listed_as_broken_beside_the_others(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sentence = _landmark_gone(monkeypatch)
    stubbed['answer'] = [(0, 4, 1), (2, 5, 3)]
    albums = await smart_albums.counted(
        MagicMock(spec=AsyncSession), PROJECT, [_row(0), _row(1, NEAR_GONE), _row(2)]
    )
    assert [(a.title, a.count, a.count_unknown, a.broken_reason) for a in albums] == [
        ('album 0', 4, False, None),
        ('album 1', 0, True, sentence),
        ('album 2', 5, False, None),
    ]
    assert albums[1].cover_url is None
    assert albums[2].cover_url is not None
    ((sql, _params, _budget),) = stubbed['statements']
    assert sql.count(' UNION ALL ') == 1


@pytest.mark.asyncio
async def test_a_page_of_only_broken_albums_runs_no_count_statement(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sentence = _landmark_gone(monkeypatch)
    albums = await smart_albums.counted(MagicMock(spec=AsyncSession), PROJECT, [_row(0, NEAR_GONE)])
    assert [(a.count_unknown, a.broken_reason) for a in albums] == [(True, sentence)]
    assert stubbed['statements'] == []


@pytest.mark.asyncio
async def test_storing_a_rule_whose_landmark_is_gone_is_refused_with_the_sentence(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sentence = _landmark_gone(monkeypatch)
    found = _row(0, NEAR_GONE)
    monkeypatch.setattr(smart_albums, 'project_tx', lambda _s, _p: contextlib.nullcontext())
    monkeypatch.setattr(smart_albums, 'checked_rule', AsyncMock(return_value=NEAR_GONE))
    monkeypatch.setattr(library_smart_albums, 'insert_album', AsyncMock(return_value=found))
    monkeypatch.setattr(library_smart_albums, 'album_row', AsyncMock(return_value=found))
    monkeypatch.setattr(library_timeline, 'current_project_id', lambda: PROJECT)
    body = SmartAlbumWrite(
        title='Near', kind='smart_album', rule=LibraryRule.model_validate(NEAR_GONE)
    )
    session = MagicMock(spec=AsyncSession)
    for write in (
        library_timeline.post_smart_album(session, body),
        library_timeline.put_smart_album(session, str(uuid.uuid4()), body),
    ):
        with pytest.raises(HTTPException) as caught:
            await write
        assert (caught.value.status_code, caught.value.detail) == (400, sentence)


def test_the_smart_album_context_narrows_the_list_to_the_album() -> None:
    f = LibraryFilterSpec(favourite=True)
    spec = timeline.context_spec('smart_album:abc', f)
    assert (spec.filter.smart_album, spec.filter.favourite) == ('abc', True)
    with pytest.raises(ValueError, match='takes a smart_album_id'):
        timeline.context_spec('smart_album', f)
    with pytest.raises(ValueError, match='another smart album'):
        timeline.context_spec('smart_album:abc', LibraryFilterSpec(smart_album='def'))


def test_a_smart_album_filter_inlines_its_stored_rule() -> None:
    scope = LibraryScope(project_id=PROJECT, smart_album_rules={'known': FAVOURITES, 'gone': None})
    known = query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album='known')))
    assert known.where[-1] == '(s.favourite)'
    gone = query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album='gone')))
    assert gone.where[-1] == 'FALSE'
    with pytest.raises(ValueError, match='not resolved'):
        query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album='other')))


# --- database tier (pending the wave run) --------------------------------------------------------


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """A library of 120 photos: every third a favourite, every fifth archived, every seventh without
    a date, every fourth located."""
    project = library_project(pg, 'sa')
    keys = asyncio.run(library_photos(project, 120))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state SET favourite = photo_key %% 3 = 0, archived = photo_key %% 5 = 0, '
            "taken_local = CASE WHEN photo_key %% 7 = 0 THEN NULL ELSE TIMESTAMP '2021-01-01' + "
            "photo_key * interval '1 day' END, lat = CASE WHEN photo_key %% 4 = 0 THEN 1.0 END, "
            'lon = CASE WHEN photo_key %% 4 = 0 THEN 2.0 END WHERE photo_key = ANY(%s)',
            (keys,),
        )
    shown = next(k for k in keys if k % 3 == 0 and k % 5 and k % 7)
    month = (dt.date(2021, 1, 1) + dt.timedelta(days=shown)).strftime('%Y-%m')
    return {'project': project, 'keys': keys, 'favourite_month': month}


async def _keys(project: uuid.UUID, spec: query.ListSpec) -> set[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await query.library_scope(
            session,
            project,
            smart_albums=() if spec.filter.smart_album is None else (spec.filter.smart_album,),
            rules=() if spec.rule is None else (spec.rule,),
        )
        built = query.build(scope, spec)
        sql = f'SELECT s.photo_key FROM photo_state s WHERE {" AND ".join(built.where)}'  # nosec B608
        return {int(r[0]) for r in await session.execute(text(sql), dict(built.params))}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_rule_and_the_equal_filter_keep_the_same_photos(world: dict[str, Any]) -> None:
    rule = {
        'match': 'all',
        'rules': [
            {'field': 'favourite', 'op': 'is', 'value': True},
            {'field': 'has_location', 'op': 'is', 'value': True},
            {'field': 'taken_at', 'op': 'between', 'value': ['2021-02-01', '']},
        ],
    }
    by_rule = await _keys(world['project'], query.ListSpec(LibraryFilterSpec(), rule=rule))
    by_filter = await _keys(
        world['project'],
        query.ListSpec(
            LibraryFilterSpec(favourite=True, has_location=True, taken_from='2021-02-01')
        ),
    )
    assert by_rule == by_filter
    assert by_rule


@pytest.mark.db
@pytest.mark.asyncio
async def test_not_of_each_condition_keeps_every_other_photo(world: dict[str, Any]) -> None:
    """Null-free: a condition and its ``none`` group split the list with no photo lost."""
    everything = await _keys(world['project'], query.ListSpec(LibraryFilterSpec()))
    samples = {
        'taken_at': ('between', ['2021-02-01', '2021-03-01']),
        'taken_within_days': ('lte', 30),
        'on_this_day': ('is', True),
        'year': ('in', ['2021']),
        'class_name': ('contains_any', ['car']),
        'keyword': ('contains_any', ['Travel']),
        'camera_model': ('in', ['X100V']),
        'lens_model': ('not_in', ['35mm']),
        'favourite': ('is', True),
        'archived': ('is', False),
        'has_location': ('is', True),
        'pick': ('in', ['none']),
        'place': ('contains_any', ['country:DE']),
        'text': ('matches', 'harbour'),
        # an id no person holds matches no photo, so its NOT keeps every photo
        'person': ('contains_any', [str(uuid.uuid4())]),
        'event': ('in', [str(uuid.uuid4())]),
        'trip': ('in', [str(uuid.uuid4())]),
        'holiday': ('in', [holiday_token('Good Friday', [403, 418])]),
        'calendar_event': ('in', [str(uuid.uuid4())]),
        'album': ('in', [str(uuid.uuid4())]),
        'not_in_album': ('is', True),
        'has_keyword': ('is', True),
        'utility': ('is', True),
        'cleanup': ('is', True),
    }
    # a semantic field (``meaning``) is a search the search route reads, never a SQL condition
    assert set(samples) == {name for name, spec in rule_fields().items() if not spec.semantic}
    for field, (op, value) in samples.items():
        cond = {'field': field, 'op': op, 'value': value}
        kept = await _keys(
            world['project'],
            query.ListSpec(LibraryFilterSpec(), rule={'match': 'all', 'rules': [cond]}),
        )
        left = await _keys(
            world['project'],
            query.ListSpec(LibraryFilterSpec(), rule={'match': 'none', 'rules': [cond]}),
        )
        assert kept | left == everything, field
        assert not kept & left, field


@pytest.mark.db
@pytest.mark.asyncio
async def test_store_list_evaluate_and_delete(world: dict[str, Any], bound_library: Any) -> None:
    del bound_library
    project = world['project']
    body = SmartAlbumWrite(
        title='Favorites', kind='smart_album', rule=LibraryRule.model_validate(FAVOURITES)
    )
    async with async_session_factory()() as session:
        made = await smart_albums.create_smart_album(session, project, body)
    async with async_session_factory()() as session, project_tx(session, project):
        counted = await session.execute(
            text(exact_count_sql(['s.project_id = :p', 's.favourite', 'NOT s.archived'])),
            {'p': project},
        )
        favourites = int(counted.scalar_one())
    assert (made.count, made.count_unknown, made.revision) == (favourites, False, 1)
    assert made.cover_url is not None
    async with async_session_factory()() as session:
        page = await smart_albums.list_smart_albums(session, project, PageQuery(limit=1))
    assert [a.smart_album_id for a in page.smart_albums] == [made.smart_album_id]
    assert page.total == 1
    async with async_session_factory()() as session:
        photos = await smart_albums.smart_album_photos(
            session,
            project,
            made.smart_album_id,
            TimelinePhotosQuery(bucket=world['favourite_month']),
        )
    assert photos.photos
    renamed = body.model_copy(update={'title': 'Loved'})
    async with async_session_factory()() as session:
        saved = await smart_albums.save_smart_album(session, project, made.smart_album_id, renamed)
    assert (saved.title, saved.revision) == ('Loved', 2)
    async with async_session_factory()() as session:
        await smart_albums.delete_smart_album(session, project, made.smart_album_id)
    async with async_session_factory()() as session:
        with pytest.raises(smart_albums.SmartAlbumNotFoundError):
            await smart_albums.get_smart_album(session, project, made.smart_album_id)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stored_album_with_a_lost_landmark_lists_opens_and_deletes(
    world: dict[str, Any], bound_library: Any
) -> None:
    del bound_library
    project = world['project']
    good = SmartAlbumWrite(
        title='Favorites', kind='smart_album', rule=LibraryRule.model_validate(FAVOURITES)
    )
    async with async_session_factory()() as session:
        made = await smart_albums.create_smart_album(session, project, good)
    async with async_session_factory()() as session, project_tx(session, project):
        params = smart_albums._write_params(good.model_copy(update={'title': 'Near'}), NEAR_GONE)
        bad = str(
            (await library_smart_albums.insert_album(session, project, params))['smart_album_id']
        )
    async with async_session_factory()() as session:
        page = await smart_albums.list_smart_albums(session, project, PageQuery())
    assert [(a.title, a.count_unknown, bool(a.broken_reason)) for a in page.smart_albums] == [
        ('Favorites', False, False),
        ('Near', True, True),
    ]
    assert page.smart_albums[0].count == made.count
    async with async_session_factory()() as session:
        with pytest.raises(ValueError, match='not in the places of interest now loaded'):
            await smart_albums.smart_album_photos(
                session, project, bad, TimelinePhotosQuery(bucket=world['favourite_month'])
            )
    async with async_session_factory()() as session:
        await smart_albums.delete_smart_album(session, project, bad)
    async with async_session_factory()() as session:
        left = await smart_albums.list_smart_albums(session, project, PageQuery())
    assert [a.title for a in left.smart_albums] == ['Favorites']


def test_binders_of_two_lists_never_share_a_name() -> None:
    scope = LibraryScope(project_id=PROJECT)
    one = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=FAVOURITES), prefix='sa0p')
    two = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=FAVOURITES), prefix='sa1p')
    assert not set(one.params) & set(two.params)
    assert Binder(prefix='sa0p').bind(1) == ':sa0p0'
