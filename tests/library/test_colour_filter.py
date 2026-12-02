"""The colour of a photo and the colour filter (lane L-COL): the offline tier and the database tier."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from fastapi.routing import APIRoute
from pydantic import ValidationError
from sqlalchemy import text

from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.library_filter import FAMILIES, PENDING, LibraryScope, colour, known_fields
from src.db.repos import library_colours
from src.domain import colours as palette
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.routers.curation._common import router
from src.schemas.curation.library_organise import LibraryFilter
from src.services.library import colours as served
from src.services.library.query import ListSpec, build
from src.services.library.scope import require_library


SCOPE = FilterScope(project_id=uuid.uuid4())


def _where(**f: Any) -> tuple[str, ...]:
    return build(SCOPE, ListSpec(LibraryFilterSpec(**f))).where


# -- the family ---------------------------------------------------------------------------------


def test_the_colour_family_is_served_and_nothing_is_pending() -> None:
    assert 'colour' in FAMILIES
    assert FAMILIES['colour'].fields == frozenset({'colour'})
    assert 'colour' in known_fields()
    assert dict(PENDING) == {}
    assert 'colour' in FILTER_FIELDS


def test_a_colour_filter_is_an_overlap_probe_of_the_signals_under_the_project() -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec(colour=('blue', 'red'))))
    sql = built.where[-1]
    assert sql.startswith('EXISTS (SELECT 1 FROM photo_signals g WHERE g.photo_key = s.photo_key')
    assert 'g.project_id = CAST(:' in sql
    assert 'g.colours && CAST(:' in sql
    assert ' AS smallint[])' in sql
    values = list(built.params.values())
    assert [palette.index_of('red'), palette.index_of('blue')] in values
    assert SCOPE.project_id in values


def test_the_names_are_looked_up_in_the_palette_never_spliced_into_the_statement() -> None:
    sql = _where(colour=('red',))[-1]
    assert 'red' not in sql
    assert '3' not in sql.split('CAST')[0]


def test_a_repeated_name_is_one_index_and_the_order_does_not_matter() -> None:
    a = build(SCOPE, ListSpec(LibraryFilterSpec(colour=('blue', 'red', 'blue'))))
    b = build(SCOPE, ListSpec(LibraryFilterSpec(colour=('red', 'blue'))))
    assert [v for v in a.params.values() if isinstance(v, list)] == [
        v for v in b.params.values() if isinstance(v, list)
    ]


def test_a_list_without_a_colour_is_unchanged() -> None:
    assert _where() == _where(colour=None)


def test_an_unknown_colour_is_refused_naming_the_served_list() -> None:
    with pytest.raises(ValueError, match='black, white, grey, red'):
        _where(colour=('teal',))


def test_the_condition_refuses_other_operators_fields_and_empty_lists() -> None:
    b = Binder()
    for op, value in (('eq', ['red']), ('in', []), ('in', 'red')):
        with pytest.raises(ValueError, match='colour'):
            colour.condition('colour', op, value, SCOPE, b)
    with pytest.raises(ValueError, match='quality'):
        colour.condition('quality', 'in', ['red'], SCOPE, b)
    with pytest.raises(ValueError, match='bound project'):
        colour.condition('colour', 'in', ['red'], FilterScope(project_id=None), b)


# -- the wire ----------------------------------------------------------------------------------


def test_the_wire_filter_refuses_an_unknown_colour_with_the_served_list() -> None:
    assert LibraryFilter(colour=['red', 'blue']).colour == ['red', 'blue']
    with pytest.raises(ValidationError, match='black, white, grey, red') as refused:
        LibraryFilter(colour=['teal'])
    assert 'teal' in str(refused.value)


# -- the served colours ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('n', 'capped', 'sentence'),
    [
        (0, False, 'Every photo has its colours.'),
        (1, False, '1 photo has no colours yet; ingest it again to give it some.'),
        (1_200, False, '1,200 photos have no colours yet; ingest them again to give them some.'),
        (
            100_000,
            True,
            'At least 100,000 photos have no colours yet; ingest them again to give them some.',
        ),
    ],
)
def test_the_sentence_says_how_many_photos_have_no_colours_yet(
    n: int, capped: bool, sentence: str
) -> None:
    assert served.without_colours_sentence(n, capped=capped) == sentence


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('found', 'n', 'capped'),
    [(0, 0, False), (1_200, 1_200, False), (100_000, 100_000, False), (100_001, 100_000, True)],
)
async def test_the_choices_are_the_palette_in_stored_order_with_the_count(
    monkeypatch: pytest.MonkeyPatch, found: int, n: int, capped: bool
) -> None:
    seen: list[int] = []

    async def count(_session: Any, _project: uuid.UUID, cap: int) -> int:
        seen.append(cap)
        return found

    monkeypatch.setattr(library_colours, 'photos_without_colours', count)
    answer = await served.colour_choices(None, uuid.uuid4())  # type: ignore[arg-type]  # the fake count reads no session
    assert [c.name for c in answer.colours] == list(palette.NAMES)
    assert [(c.label, c.swatch) for c in answer.colours] == [
        (c.label, c.swatch) for c in palette.PALETTE
    ]
    assert (answer.without_colours, answer.without_colours_capped) == (n, capped)
    assert answer.sentence == served.without_colours_sentence(n, capped=capped)
    assert seen == [served.WITHOUT_COLOURS_CAP]


def test_the_route_is_a_library_only_get_of_the_colours() -> None:
    routes = [
        r for r in router.routes if isinstance(r, APIRoute) and r.path.endswith('/library/colours')
    ]
    assert [sorted(r.methods or ()) for r in routes] == [['GET']]
    assert routes[0].response_model.__name__ == 'ColourChoices'
    assert any(d.call is require_library for d in routes[0].dependant.dependencies)


def test_the_count_statement_stops_after_the_cap_and_probes_the_signals_by_key() -> None:
    """The partial index ``ix_photo_signals_no_colours`` holds only the rows whose colours are NULL, so the
    count reads those, joined to ``photo_state`` for the bin, and stops at the cap. An anti-join over every photo
    of the project (``NOT EXISTS`` per ``photo_state`` row) would walk the whole library on every load."""
    sql = library_colours.WITHOUT_COLOURS_SQL
    assert 'LIMIT :col_cap' in sql
    assert 'FROM photo_signals g' in sql
    assert 'g.colours IS NULL' in sql
    assert 'g.project_id = :col_project' in sql
    assert 's.photo_key = g.photo_key' in sql
    assert 's.trashed_at IS NULL' in sql
    assert 'NOT EXISTS' not in sql


# -- the database tier (pending the wave run) -----------------------------------------------------

#: photo -> the colours stored for it: ``None`` is a photo ingested before colours were read.
STORED: dict[int, list[int] | None] = {
    1: [palette.index_of('red'), palette.index_of('blue')],
    2: [palette.index_of('blue')],
    3: [],
    4: None,
}


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    w = new_people_world(pg)
    for n, stored in STORED.items():
        key = w.photo(n)
        # the photo's photo_state row comes with the photo (store_states): date it
        w.sql(
            "UPDATE photo_state SET taken_local = TIMESTAMP '2020-01-01' + %s * interval '1 hour' "
            'WHERE photo_key = %s',
            n,
            key,
        )
        w.sql(
            "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('signals', "
            "'colour-test', '1', %s) ON CONFLICT DO NOTHING",
            'c' * 64,
        )
        analyser = w.sql(
            "SELECT analyser_id FROM analysers WHERE kind = 'signals' AND name = 'colour-test' "
            'AND config_sha256 = %s',
            'c' * 64,
        )[0][0]
        w.sql(
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, colours) '
            'VALUES (%s, %s, %s, 30, %s)',
            key,
            w.project,
            analyser,
            stored,
        )
    return w


def _found(w: PeopleWorld, **f: Any) -> set[int]:
    scope = LibraryScope(project_id=w.project, location_policy='store')
    sql, params = build(scope, ListSpec(LibraryFilterSpec(**f))).statement('v', None, 100)

    async def read(session: Any) -> set[int]:
        rows = await session.execute(text(sql), params)
        return {int(r.photo_key) for r in rows}

    return w.run(read)


@pytest.mark.db
def test_a_photo_with_the_colour_is_found_and_one_without_is_not(world: PeopleWorld) -> None:
    keys = {n: world.photo(n) for n in STORED}
    assert _found(world, colour=('red',)) == {keys[1]}
    assert _found(world, colour=('blue',)) == {keys[1], keys[2]}
    assert _found(world, colour=('green',)) == set()


@pytest.mark.db
def test_any_of_the_colours_named_finds_a_photo(world: PeopleWorld) -> None:
    keys = {n: world.photo(n) for n in STORED}
    assert _found(world, colour=('red', 'blue')) == {keys[1], keys[2]}


@pytest.mark.db
def test_a_photo_with_no_prominent_colour_or_none_counted_is_in_no_colour(
    world: PeopleWorld,
) -> None:
    keys = {n: world.photo(n) for n in STORED}
    every = _found(world, colour=tuple(palette.NAMES))
    assert every == {keys[1], keys[2]}
    assert keys[3] not in every
    assert keys[4] not in every


@pytest.mark.db
def test_the_count_of_photos_without_colours_is_the_empty_array_and_the_null_apart(
    world: PeopleWorld,
) -> None:
    async def count(session: Any) -> tuple[int, int]:
        return (
            await library_colours.photos_without_colours(session, world.project, 100),
            await library_colours.photos_without_colours(session, world.project, 1),
        )

    # photo 3 was counted (nothing prominent), so only photo 4 has none yet; the cap says one more
    assert world.run(count) == (1, 1)


@pytest.mark.db
def test_the_served_colours_count_the_photos_ingested_before_colours(world: PeopleWorld) -> None:
    answer = world.run(lambda session: served.colour_choices(session, world.project))
    assert (answer.without_colours, answer.without_colours_capped) == (1, False)
    assert answer.sentence == '1 photo has no colours yet; ingest it again to give it some.'


@pytest.mark.db
def test_a_neighbour_project_photos_are_not_found(world: PeopleWorld, pg: Any) -> None:
    other = new_people_world(pg)
    assert _found(other, colour=('red',)) == set()
