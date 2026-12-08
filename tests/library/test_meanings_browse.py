"""Browsing the library's things: the document's words and limits (offline), then the page, the counts,
the status and a photo's things on a real PostgreSQL (database tier, pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _meanings_world import MeaningWorld, meaning_world
from sqlalchemy import text

from src.db.repos import meaning_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain.derived_keys import cache_key
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.curation.list_cursor import CursorError
from src.services.library import query
from src.services.library.meanings import browse, document, status


MODEL = 'pe_core_l14_336@1'


def _entry(name: str, kind: str = 'theme', **changes: Any) -> dict[str, Any]:
    return {
        'name': name,
        'kind': kind,
        'labels': {'en': name.title(), 'de': f'{name.title()}-de'},
        'phrases': [f'a photo of {name}', f'{name} outdoors'],
        **changes,
    }


def _body(*entries: dict[str, Any], **top: Any) -> MeaningSetBody:
    return MeaningSetBody.model_validate(
        {
            'meanings': list(entries),
            'group_labels': {
                'theme': {'en': 'Themes', 'de': 'Themen'},
                'setting': {'en': 'Places'},
                'utility': {'en': 'Documents'},
            },
            **top,
        }
    )


def test_a_meaning_with_an_entry_for_the_model_is_measured_the_others_use_the_floor() -> None:
    body = _body(_entry('beach', thresholds={MODEL: {'photo': 0.31}}), _entry('snow'))
    limits = document.limits_for(body, MODEL)
    assert limits['beach'] is not None
    assert (limits['beach'].photo, limits['beach'].source) == (0.31, 'measured')
    assert (limits['snow'].photo, limits['snow'].source) == (0.1795, 'phrase_floor')  # type: ignore[union-attr]
    assert document.n_not_measured(body, MODEL) == 1


def test_a_model_with_no_floor_scores_only_the_meanings_with_an_entry() -> None:
    body = _body(_entry('beach', thresholds={'other_model@1': {'photo': 0.4}}), _entry('snow'))
    limits = document.limits_for(body, 'other_model@1')
    assert limits['beach'] is not None
    assert limits['snow'] is None
    assert document.n_not_measured(body, 'other_model@1') == 1


def test_labels_and_headings_come_in_the_language_else_english() -> None:
    body = _body(_entry('beach'))
    entry = body.meanings[0]
    assert document.label_of(entry, 'beach', 'de') == 'Beach-de'
    assert document.label_of(entry, 'beach', 'fr') == 'Beach'
    assert document.label_of(None, 'gone', 'en') == 'gone', 'a meaning the document dropped'
    assert document.heading_of(body, 'theme', 'de') == 'Themen'
    assert document.heading_of(body, 'setting', 'de') == 'Places'
    assert document.heading_of(body, 'event_kind', 'en') == 'event_kind', (
        'no heading: the kind itself'
    )


@pytest.mark.parametrize(
    ('typed', 'found'),
    [
        ('beach', 'beach'),
        ('  BEACH ', 'beach'),
        ('Strand-de', None),
        ('beach-de', 'beach'),
        ('a photo of beach', 'beach'),
        ('beach outdoors', 'beach'),
        ('sea_side', 'sea_side'),
        ('sea side', 'sea_side'),
        ('dog', None),
        ('', None),
    ],
)
def test_a_typed_query_names_a_meaning_by_name_label_or_phrase(
    typed: str, found: str | None
) -> None:
    body = _body(_entry('beach'), _entry('sea_side'))
    assert document.named_by(body, typed, 'de') == found


def _current(*, loaded: bool = True, model: str | None = MODEL, scorable: bool = True) -> Any:
    body = _body(_entry('beach', thresholds={MODEL: {'photo': 0.3}}), _entry('snow'))
    got = document.LoadedSet(body, 3) if loaded else None
    limits = {} if got is None or model is None else document.limits_for(body, model)
    if not scorable:
        limits = dict.fromkeys(limits)
    return status.Current(got, model, limits, 'en')


@pytest.mark.parametrize(
    ('cur', 'on'),
    [
        (_current(), True),
        (_current(loaded=False), False),
        (_current(model=None), False),
        (_current(scorable=False), False),
    ],
)
def test_things_are_on_only_with_a_document_a_model_and_a_scorable_thing(
    cur: status.Current, on: bool
) -> None:
    assert cur.on is on
    sentence = status.reason_of(cur)
    assert ('off' in sentence) is (not on)
    assert 'meaning' not in sentence.lower(), 'the screen calls them things'


def test_the_reason_says_what_is_missing() -> None:
    assert 'no set of things' in status.reason_of(_current(loaded=False))
    assert 'no image model' in status.reason_of(_current(model=None))
    assert 'has not been measured yet' in status.reason_of(_current(scorable=False))
    partial = status.reason_of(_current())
    assert partial.startswith('Things are on. 1 of 2 may be less exact')
    assert 'limit' not in partial, 'a person is not told about limits'


# --- the page, the counts and the status on a real database -------------------------------------

db = pytest.mark.db


@pytest.fixture
def w(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> MeaningWorld:
    world = meaning_world(pg)
    monkeypatch.setattr(
        status.embedding_spaces,
        'get_primary_space',
        AsyncMock(return_value=SimpleNamespace(model_version_id='v')),
    )
    monkeypatch.setattr(
        status.embedding_spaces,
        'get_model_version_by_id',
        AsyncMock(return_value=SimpleNamespace(model_key='pe_core_l14_336', version=1)),
    )
    return world


def _serve(monkeypatch: pytest.MonkeyPatch, *entries: dict[str, Any]) -> None:
    loaded = document.LoadedSet(_body(*entries), 2)
    monkeypatch.setattr(document, 'load_set', AsyncMock(return_value=loaded))


def _page(w: MeaningWorld, **given: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await browse.list_meanings(
                session,
                w.project,
                kinds=given.get('kinds'),
                cursor=given.get('cursor'),
                limit=given.get('limit', 50),
            )

    return asyncio.run(go())


def _four_things(w: MeaningWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch,
        _entry('beach', thresholds={MODEL: {'photo': 0.31}}),
        _entry('snow'),
        _entry('city', 'setting'),
        _entry('hiking', 'event_kind'),
    )
    for name, kind, photos in (
        ('beach', 'theme', [0, 1, 2, 3]),
        ('snow', 'theme', [4, 5]),
        ('city', 'setting', [6]),
        ('hiking', 'event_kind', [7, 8]),
    ):
        w.meaning(name, kind)
        w.match(name, photos)


@db
def test_the_page_lists_themes_and_settings_by_default_most_photos_first(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    page = _page(w)
    assert [(i.name, i.count, i.kind, i.group) for i in page.items] == [
        ('beach', 4, 'theme', 'theme'),
        ('snow', 2, 'theme', 'theme'),
        ('city', 1, 'setting', 'setting'),
    ]
    assert [(g.group, g.label) for g in page.groups] == [
        ('theme', 'Themes'),
        ('setting', 'Places'),
        ('utility', 'Documents'),
    ]
    assert all(not i.count_capped for i in page.items)
    only = _page(w, kinds=['event_kind'])
    assert [i.name for i in only.items] == ['hiking']
    assert [g.group for g in only.groups] == ['event_kind']


@db
def test_a_whiteboard_is_its_own_thing_under_the_utility_heading(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _entry('whiteboard', 'utility'), _entry('receipt', 'utility'))
    w.meaning('whiteboard', 'utility')
    w.match('whiteboard', [0, 1, 2])
    w.meaning('receipt', 'utility')
    w.match('receipt', [3])
    page = _page(w)
    assert [(i.name, i.count, i.group) for i in page.items] == [
        ('whiteboard', 3, 'utility'),
        ('receipt', 1, 'utility'),
    ]


@db
def test_the_page_serves_which_threshold_each_thing_used(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    served = {i.name: i.threshold for i in _page(w).items}
    assert served == {'beach': 'measured', 'snow': 'phrase_floor', 'city': 'phrase_floor'}


@db
def test_the_page_pages_by_cursor_and_a_deactivated_thing_is_not_listed(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    w.meaning('gone', 'theme', active=False)
    w.match('gone', [9, 10, 11])
    first = _page(w, limit=2)
    assert [i.name for i in first.items] == ['beach', 'snow']
    assert first.next_cursor is not None
    second = _page(w, limit=2, cursor=first.next_cursor)
    assert [i.name for i in second.items] == ['city']
    assert second.next_cursor is None
    with pytest.raises(CursorError):
        _page(w, cursor='garbage')


@db
def test_the_page_is_empty_while_things_are_off(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    monkeypatch.setattr(document, 'load_set', AsyncMock(return_value=None))
    page = _page(w)
    assert (page.items, page.groups, page.next_cursor) == ([], [], None)


@db
def test_a_count_under_a_rule_equals_the_photos_the_filtered_list_keeps(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    trashed = w.photo(0)
    import psycopg

    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        conn.execute('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', (trashed,))
    monkeypatch.setattr(browse, '_view_applies', lambda _scope: True)
    beach = {i.name: i for i in _page(w).items}['beach']
    assert beach.count == 3, 'the trashed photo is not counted; the stored count says 4'

    async def listed() -> int:
        async with async_session_factory()() as session, project_tx(session, w.project):
            scope = await query.library_scope(session, w.project, positions=False)
            built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
            found = await reads.counts_under_rules(
                session, w.project, [w.keys['beach']], built.where, built.params
            )
            return found[w.keys['beach']]

    assert asyncio.run(listed()) == 3


@db
def test_a_count_under_a_rule_stops_at_the_cap(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    monkeypatch.setattr(browse, '_view_applies', lambda _scope: True)
    monkeypatch.setattr(reads, 'COUNT_CAP', 2)
    items = {i.name: i for i in _page(w).items}
    assert (items['beach'].count, items['beach'].count_capped) == (2, True)
    assert (items['snow'].count, items['snow'].count_capped) == (2, False)


@db
def test_one_thing_is_served_like_the_list_serves_it(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    listed = {i.name: i for i in _page(w).items}

    async def one(meaning_id: str) -> Any:
        async with async_session_factory()() as session:
            return await browse.read_meaning(session, w.project, meaning_id)

    assert asyncio.run(one(listed['snow'].meaning_id)) == listed['snow']
    for bad in ('not-a-uuid', '3f2b8c1e-0000-4000-8000-000000000001'):
        with pytest.raises(Exception, match=r'not_found|no thing'):
            asyncio.run(one(bad))


@db
def test_the_status_is_derived_and_says_off_with_no_document(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def read() -> Any:
        async with async_session_factory()() as session:
            return await status.meanings_status(session, w.project)

    monkeypatch.setattr(document, 'load_set', AsyncMock(return_value=None))
    off = asyncio.run(read())
    assert (off.state, off.model, off.n_meanings, off.last_run_at) == ('off', None, 0, None)
    assert 'meaning' not in off.reason.lower()
    _four_things(w, monkeypatch)
    on = asyncio.run(read())
    assert (on.state, on.model, on.n_meanings, on.n_not_measured) == ('on', MODEL, 4, 3)
    assert on.last_run_at is not None
    assert on.last_run_at.endswith('Z')


@db
def test_a_photos_things_come_best_first_with_their_labels(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    w.match('snow', [0], 0.5)
    w.match('hiking', [0], 0.2)

    async def of(image_id: str, kinds: Any = None) -> Any:
        async with async_session_factory()() as session:
            return await browse.meanings_of_photo(session, w.project, image_id, kinds)

    image = w.base.ids[w.photo(0)]
    found = asyncio.run(of(image))
    assert [(m.name, m.label, m.kind) for m in found.meanings] == [
        ('snow', 'Snow', 'theme'),
        ('beach', 'Beach', 'theme'),
        ('hiking', 'Hiking', 'event_kind'),
    ]
    assert found.meanings[0].score == pytest.approx(0.5)
    assert [m.name for m in asyncio.run(of(image, ['event_kind'])).meanings] == ['hiking']
    with pytest.raises(Exception, match='no photo'):
        asyncio.run(of('3f2b8c1e-0000-4000-8000-000000000001'))


@db
def test_the_events_of_a_batch_carry_their_things_best_first(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_things(w, monkeypatch)
    event_a = w.meaning('event_a', 'theme')
    event_b = w.meaning('event_b', 'theme')
    analyser = w.analyser()
    for event, meaning, score, share in (
        (event_a, w.keys['beach'], 0.3, 0.8),
        (event_a, w.keys['snow'], 0.5, None),
        (event_b, w.keys['beach'], 0.4, 0.6),
    ):
        w.run(
            lambda s, e=event, m=meaning, sc=score, sh=share: s.execute(
                text(
                    'INSERT INTO event_meanings (entity_key, meaning_entity_key, project_id, score, '
                    'share, analyser_id) VALUES (:e, :m, :p, :sc, :sh, :a)'
                ),
                {'e': e, 'm': m, 'p': w.project, 'sc': sc, 'sh': sh, 'a': analyser},
            )
        )

    async def read(keys: list[int]) -> Any:
        async with async_session_factory()() as session, project_tx(session, w.project):
            return await reads.meanings_of_events(session, keys)

    found = asyncio.run(read([event_a, event_b, 999_999_999]))
    assert [(m.name, m.score, m.share) for m in found[event_a]] == [
        ('snow', 0.5, None),
        ('beach', pytest.approx(0.3), pytest.approx(0.8)),
    ]
    assert [m.name for m in found[event_b]] == ['beach']
    assert 999_999_999 not in found
    w.run(
        lambda s: s.execute(
            text('UPDATE meaning_details SET active = false WHERE entity_key = :k'),
            {'k': w.keys['snow']},
        )
    )
    assert [m.name for m in asyncio.run(read([event_a]))[event_a]] == ['beach']


def test_a_list_of_a_meaning_adds_the_probe_of_its_stored_matches_and_is_never_counted_by_the_summary() -> (
    None
):
    from src.db.queries.library_filter import LibraryScope

    scope = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
    plain = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    spec = query.ListSpec(LibraryFilterSpec(), meaning_key=41)
    built = query.build(scope, spec)
    probe = [c for c in built.where if c not in plain.where]
    assert len(probe) == 1
    assert 'FROM membership_state mm' in probe[0]
    assert 41 in built.params.values()
    assert query.summary_vis_of(scope, query.ListSpec(LibraryFilterSpec())) is not None
    assert query.summary_vis_of(scope, spec) is None, 'the month summary cannot count one meaning'


@db
def test_the_photos_of_a_thing_are_listed_inside_the_views_with_their_total(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    from src.services.library import tiles

    monkeypatch.setattr(tiles, 'project_api_base', lambda: '/curation/projects/shelf')
    _four_things(w, monkeypatch)
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        conn.execute('UPDATE photo_state SET hidden = true WHERE photo_key = %s', (w.photo(1),))

    async def listed(meaning_id: str, cursor: str | None = None, limit: int = 2) -> Any:
        async with async_session_factory()() as session:
            return await browse.list_meaning_photos(
                session, w.project, meaning_id, cursor=cursor, limit=limit
            )

    beach = {i.name: i for i in _page(w).items}['beach']
    first = asyncio.run(listed(beach.meaning_id))
    second = asyncio.run(listed(beach.meaning_id, first.next_cursor))
    served = [p.image_id for p in [*first.photos, *second.photos]]
    wanted = {w.base.ids[w.photo(n)] for n in (0, 2, 3)}
    assert set(served) == wanted, 'the hidden photo (1) is not listed'
    assert len(served) == 3
    assert (first.bucket, first.total, first.total_capped) == ('', 3, False)
    assert second.next_cursor is None
    with pytest.raises(Exception, match=r'no thing'):
        asyncio.run(listed('3f2b8c1e-0000-4000-8000-000000000001'))


@db
def test_the_stored_matches_of_a_thing_come_best_first_inside_the_filter(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    _four_things(w, monkeypatch)
    for n, weight in ((0, 0.2), (1, 0.9), (2, 0.5), (3, 0.7)):
        w.match('beach', [n], weight)
    hidden = w.photo(1)
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        conn.execute('UPDATE photo_state SET hidden = true WHERE photo_key = %s', (hidden,))

    async def best(limit: int) -> list[int]:
        async with async_session_factory()() as session, project_tx(session, w.project):
            scope = await query.library_scope(session, w.project, positions=False)
            built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
            return await reads.top_photos_of_meaning(
                session, w.project, w.keys['beach'], limit, where=built.where, params=built.params
            )

    assert asyncio.run(best(10)) == [w.photo(3), w.photo(2), w.photo(0)], (
        'best first, the hidden photo is left out'
    )
    assert asyncio.run(best(2)) == [w.photo(3), w.photo(2)]

    async def unbounded() -> int:
        async with async_session_factory()() as session, project_tx(session, w.project):
            return len(await reads.top_photos_of_meaning(session, w.project, w.keys['beach'], 5000))

    assert asyncio.run(unbounded()) <= reads.TOP_LIMIT


@db
def test_a_thing_is_served_with_the_thumbnail_of_its_best_visible_photo(
    w: MeaningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    monkeypatch.setattr(browse, 'project_api_base', lambda: '/curation/projects/shelf')
    _four_things(w, monkeypatch)
    for n, weight in ((0, 0.2), (1, 0.9), (2, 0.5), (3, 0.7)):
        w.match('beach', [n], weight)
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        conn.execute('UPDATE photo_state SET hidden = true WHERE photo_key = %s', (w.photo(1),))
        stored = conn.execute(
            'SELECT content_sha256, imohash FROM photos WHERE photo_key = %s', (w.photo(3),)
        ).fetchone()
    assert stored is not None
    sha, imohash = stored
    beach = {i.name: i for i in _page(w).items}['beach']
    best = w.base.ids[w.photo(3)]
    assert beach.cover_url == (
        f'/curation/projects/shelf/images/{best}/thumbnail?c={cache_key(sha, imohash)}'
    ), 'the hidden photo 1 is the best match but is not visible, so photo 3 is the cover'


# --- the stored matches of a thing named in a typed query (search) -----------------------------


def _search_patches(monkeypatch: pytest.MonkeyPatch, words: list[int], stored: list[int]) -> dict:
    from src.services.library import search

    seen: dict[str, Any] = {}

    async def ranked_words(*_a: Any, **_k: Any) -> list[int]:
        return words

    async def key_named(_session: Any, _project: Any, name: str) -> int | None:
        seen['named'] = name
        return 7

    async def top(_session: Any, _project: Any, key: int, limit: int, **kw: Any) -> list[int]:
        seen['top'] = (key, limit, tuple(kw['where']), dict(kw['params']))
        return stored

    async def no_arms(*_a: Any, **_k: Any) -> list[Any]:
        return []

    monkeypatch.setattr(search.moments, 'library_arms', no_arms)
    monkeypatch.setattr(search.reads, 'ranked_words', ranked_words)
    monkeypatch.setattr(search.identity_text_filter, 'typed_text_keys', no_arms)
    monkeypatch.setattr(search.meaning_reads, 'meaning_key_named', key_named)
    monkeypatch.setattr(search.meaning_reads, 'top_photos_of_meaning', top)
    return seen


@pytest.mark.asyncio
async def test_a_query_that_names_a_thing_fuses_its_stored_matches_inside_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.queries.library_filter import LibraryScope
    from src.services.library import search

    seen = _search_patches(monkeypatch, words=[10, 4], stored=[3, 10])
    scope = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
    ranked = await search.rank(
        None,  # type: ignore[arg-type]
        scope,
        scope.project_id,  # type: ignore[arg-type]
        LibraryFilterSpec(),
        words='beach',
        space=None,  # type: ignore[arg-type]
        vector=None,
        stored_name='beach',
    )
    assert ranked.keys[0] == 10, 'a photo both lists hold ranks first'
    assert set(ranked.keys) == {3, 4, 10}
    key, limit, where, _params = seen['top']
    assert (key, limit) == (7, reads.TOP_LIMIT)
    assert reads.TOP_LIMIT == 200
    assert any('s.project_id' in c for c in where), 'the filter and the views bound the list'
    assert seen['named'] == 'beach'


@pytest.mark.asyncio
async def test_without_a_named_thing_the_stored_matches_are_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.queries.library_filter import LibraryScope
    from src.services.library import search

    seen = _search_patches(monkeypatch, words=[10], stored=[3])
    scope = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
    ranked = await search.rank(
        None,  # type: ignore[arg-type]
        scope,
        scope.project_id,  # type: ignore[arg-type]
        LibraryFilterSpec(),
        words='zebra',
        space=None,  # type: ignore[arg-type]
        vector=None,
    )
    assert ranked.keys == [10]
    assert 'top' not in seen


@pytest.mark.asyncio
async def test_a_typed_query_names_a_thing_in_the_libraries_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library import search, settings

    async def values(_session: Any, _project: Any) -> settings.LibraryValues:
        return settings.LibraryValues(language='de')

    monkeypatch.setattr(search.settings, 'read_values', values)
    loaded = document.LoadedSet(_body(_entry('beach')), 1)
    project = uuid.uuid4()
    assert await search.named_thing(None, project, loaded, 'Beach-de') == 'beach'  # type: ignore[arg-type]
    assert await search.named_thing(None, project, loaded, 'dogs') is None  # type: ignore[arg-type]
    assert await search.named_thing(None, project, None, 'beach') is None  # type: ignore[arg-type]
    assert await search.named_thing(None, project, loaded, None) is None  # type: ignore[arg-type]
