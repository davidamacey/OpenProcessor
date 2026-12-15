"""The photos of one colour, strongest first: the order and its keyset (offline), the route and the
service that reads it. The database tier of the same list is in ``test_colour_filter.py``."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute

from src.db.queries.library_filter import ORDERS, LibraryScope
from src.domain import colours as palette
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import ActiveRule
from src.routers.curation import library_search
from src.routers.curation._common import router
from src.schemas.curation.library_search import ColourPhotos, ColourPhotosQuery
from src.services.curation.list_cursor import decode_cursor_state, encode_cursor
from src.services.library import colours as served, list_pages, query, timeline
from src.services.library.scope import require_library
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
SCOPE = LibraryScope(project_id=PROJECT, location_policy='store')
RED = palette.index_of('red')


# -- the order ----------------------------------------------------------------------------------

SERVED_NAMES = 'black, white, grey, red'  # uk-ok: the served colour names
ORDER_NEEDS_COLOUR = 'one colour: give order_key'  # uk-ok: names the order kind
COLOUR_IN_PATH = 'the colour of this list is in the path'  # uk-ok: names the colour term


def test_the_colour_order_lists_the_photos_of_the_colour_in_the_strength_index_order() -> None:
    built = query.build(SCOPE, query.ListSpec(LibraryFilterSpec(), 'colour', order_key=RED))
    sql, params = built.statement('v', None, 101)
    assert (
        'FROM photo_state s JOIN photo_colours pc ON pc.project_id = s.project_id '
        'AND pc.photo_key = s.photo_key AND pc.colour = CAST(:flt' in sql
    )
    assert ' AS smallint)' in sql
    assert 'ORDER BY pc.strength DESC, pc.photo_key DESC' in sql
    assert RED in params.values()
    assert built.segments == ('v',), 'strength is never null: one segment'
    assert ORDERS['colour'].index == 'ix_photo_colours_strength'


def test_the_colour_list_leaves_out_what_every_list_leaves_out() -> None:
    """The bin, the hidden and archived photos (a locked photo is a hidden one) and what a hide rule covers
    are out of the list of one colour, as they are out of the timeline: the clauses are the builder's."""
    rule = ActiveRule(1, 'text', 'hide', {'text': 'receipt'})
    scope = LibraryScope(project_id=PROJECT, location_policy='store', exclusion_rules=(rule,))
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), 'colour', order_key=RED))
    sql, _ = built.statement('v', None, 101)
    for clause in ('s.trashed_at IS NULL', 'NOT s.hidden', 'NOT s.archived'):
        assert clause in sql
    plain, _ = query.build(
        SCOPE, query.ListSpec(LibraryFilterSpec(), 'colour', order_key=RED)
    ).statement('v', None, 101)
    assert len(sql) > len(plain), 'the hide rule adds a clause'


def test_the_colour_order_pages_by_keyset_on_strength_then_photo_key() -> None:
    built = query.build(SCOPE, query.ListSpec(LibraryFilterSpec(), 'colour', order_key=RED))
    strength = 0.62500024
    cursor = encode_cursor(built.sort.sort_id, [strength, 7], seg='v')
    state = decode_cursor_state(cursor, built.sort)
    sql, params = built.statement('v', state.after, 101)
    assert '(pc.strength, pc.photo_key) < (CAST(:ks0 AS real), CAST(:ks1 AS bigint))' in sql
    assert 'OFFSET' not in sql
    assert params['ks0'] == strength


def test_the_colour_order_needs_its_colour_and_no_other_order_takes_one() -> None:
    with pytest.raises(ValueError, match=ORDER_NEEDS_COLOUR):
        query.build(SCOPE, query.ListSpec(LibraryFilterSpec(), 'colour'))
    with pytest.raises(ValueError, match='order_key belongs to an order over an album or a color'):
        query.build(SCOPE, query.ListSpec(LibraryFilterSpec(), 'taken', order_key=RED))


def test_an_album_order_still_names_its_album() -> None:
    with pytest.raises(ValueError, match='one album: give order_key'):
        query.build(SCOPE, query.ListSpec(LibraryFilterSpec(), 'album_position'))


# -- the route ----------------------------------------------------------------------------------


def _route() -> APIRoute:
    found = [
        r
        for r in router.routes
        if isinstance(r, APIRoute) and r.path.endswith('/library/colours/{colour}/photos')
    ]
    assert len(found) == 1
    return found[0]


def test_the_route_is_a_library_only_get_that_answers_a_counted_page_of_tiles() -> None:
    route = _route()
    assert sorted(route.methods or ()) == ['GET']
    assert route.response_model is ColourPhotos
    assert any(d.call is require_library for d in route.dependant.dependencies)
    assert {'cursor', 'limit', 'taken_from'} <= set(ColourPhotosQuery.model_fields)


def test_an_unknown_colour_is_422_and_names_the_served_colours() -> None:
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            library_search.get_colour_photos('teal', fake_session(), ColourPhotosQuery())
        )  # refused before the session is read
    assert refused.value.status_code == 422
    assert SERVED_NAMES in str(refused.value.detail)


def test_a_colour_term_beside_the_colour_of_the_path_is_refused() -> None:
    with pytest.raises(ValueError, match=COLOUR_IN_PATH):
        asyncio.run(
            served.ranked_photos(
                fake_session(), PROJECT, 'red', ColourPhotosQuery(colour=['blue'])
            )  # refused before the session is read
        )


# -- the service --------------------------------------------------------------------------------


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The calls ``ranked_photos`` makes to the page reader, with the database and the tiles faked."""
    calls: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def no_transaction(_session: Any, _project: uuid.UUID) -> Any:
        yield

    async def scope_for(_session: Any, _project: uuid.UUID, _f: Any) -> LibraryScope:
        return SCOPE

    async def counted_tiles(_session: Any, _scope: Any, spec: Any, **kw: Any) -> Any:
        calls.append({'spec': spec, **kw})
        return list_pages.CountedTiles(
            [], 'next', {'total': 0, 'total_capped': False, 'total_unknown': False}
        )

    monkeypatch.setattr(served, 'project_tx', no_transaction)
    monkeypatch.setattr(timeline, 'scope_for', scope_for)
    monkeypatch.setattr(list_pages, 'counted_tiles', counted_tiles)
    return calls


def test_a_colour_list_is_counted_by_its_join_never_from_the_library_summary() -> None:
    """The summary knows the library's months, not one colour's photos: ``None`` sends the count to the
    statement with the order's join (the session is never read)."""
    spec = query.ListSpec(LibraryFilterSpec(), 'colour', order_key=RED)
    assert asyncio.run(query._summary_count(fake_session(), SCOPE, spec)) is None  # not read


def test_the_list_is_read_by_the_colour_order_and_counted_with_its_join(
    reads: list[dict[str, Any]],
) -> None:
    q = ColourPhotosQuery(taken_from='2019-01-01', limit=50, cursor='abc')
    page = asyncio.run(
        served.ranked_photos(fake_session(), PROJECT, 'red', q)
    )  # the fakes read no session
    assert (page.colour, page.next_cursor, page.photos) == ('red', 'next', [])
    [call] = reads
    assert (call['cursor'], call['limit']) == ('abc', 50)
    listed = call['spec']
    assert (listed.order, listed.order_key) == ('colour', RED)
    assert listed.filter.colour is None, 'the join is the membership; the filter does not repeat it'
    assert listed.filter.taken_from is not None
    assert listed.filter.collapse_stacks is True, 'the library defaults apply as in the timeline'
