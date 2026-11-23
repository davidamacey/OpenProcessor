"""Places: the keys of the place filter, its clauses under each location policy, the country names."""

from __future__ import annotations

import uuid
from typing import Any, cast

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, PENDING, filter_conjuncts, place
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.country_names import COUNTRY_NAMES, country_name
from src.domain.library_filter import LibraryFilterSpec
from src.domain.place_keys import parse_place_key


PROJECT = uuid.uuid4()


def _scope(policy: str | None = 'store') -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy=policy)


@pytest.mark.parametrize(
    ('key', 'level'),
    [('country:PT', 'country'), ('admin1:PT.14', 'admin1'), ('locality:2267057', 'locality')],
)
def test_a_key_parses_to_its_level_and_back(key: str, level: str) -> None:
    parsed = parse_place_key(key)
    assert parsed.level == level
    assert parsed.text == key


@pytest.mark.parametrize(
    'key', ['', 'country:pt', 'country:PRT', 'admin1:PT', 'locality:abc', 'locality:0', 'town:5']
)
def test_a_malformed_key_is_refused_naming_the_field(key: str) -> None:
    with pytest.raises(ValueError, match='place:'):
        parse_place_key(key)


def test_place_and_text_are_served_families_not_pending() -> None:
    assert {'place', 'text'} <= set(FAMILIES)
    assert 'place' not in PENDING
    assert 'text' not in PENDING
    assert 'people' in PENDING  # lane L-P2 fills it


def test_a_place_filter_is_an_exists_on_the_photo_places_row_with_bound_values() -> None:
    f = LibraryFilterSpec(place=('country:PT', 'admin1:ES.07', 'locality:3117735'))
    scope = _scope()
    binder = Binder()
    [clause] = place.clauses(f, scope, binder)
    assert clause.startswith(
        'EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key'
    )
    assert 'pp.project_id = s.project_id' in clause
    assert 'PT' not in clause  # values travel bound
    assert sorted(map(str, binder.params.values())) == ['07', '3117735', 'ES', 'PT']
    assert ' OR ' in clause


def test_place_in_the_conjuncts_of_the_library_filter() -> None:
    where = filter_conjuncts(LibraryFilterSpec(place=('country:PT',)), _scope(), Binder())
    assert any('photo_places' in w for w in where)


def test_no_place_is_served_under_drop() -> None:
    where = filter_conjuncts(LibraryFilterSpec(place=('country:PT',)), _scope('drop'), Binder())
    assert 'FALSE' in where
    assert not any('photo_places' in w for w in where)


def test_a_place_rule_none_of_is_the_negation() -> None:
    clause = place.condition('place', 'contains_none', ['country:PT'], _scope(), Binder())
    assert clause.startswith('NOT EXISTS')


def test_a_place_value_that_is_not_a_list_of_keys_is_refused() -> None:
    for value in ('country:PT', [], [1]):
        with pytest.raises(ValueError, match='place'):
            place.condition('place', 'contains_any', value, _scope(), Binder())


def test_country_names_come_from_the_table_and_an_unknown_code_stays_a_code() -> None:
    assert country_name('PT') == 'Portugal'
    assert country_name('ZZ') == 'ZZ'
    assert len(COUNTRY_NAMES) >= 240
    assert all(len(code) == 2 and code.isupper() for code in COUNTRY_NAMES)


class _NoTx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def _map_world(monkeypatch: pytest.MonkeyPatch, policy: str) -> dict[str, Any]:
    from src.db.repos import library_map_reads
    from src.services.library import map as library_map

    seen: dict[str, Any] = {}

    async def scope_for(*_a: Any) -> LibraryScope:
        return _scope(policy)

    async def map_grid(_s: Any, _p: Any, where: Any, params: Any, **kw: Any) -> list[Any]:
        seen['grid'] = (tuple(where), dict(params), kw)
        return []

    async def counts(*_a: Any) -> tuple[int, int, None]:
        return 3, 4, None

    monkeypatch.setattr(library_map, 'project_tx', lambda *_a: _NoTx())
    monkeypatch.setattr(library_map.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(library_map_reads, 'map_grid', map_grid)
    monkeypatch.setattr(library_map_reads, 'counts_and_extent', counts)
    return seen


@pytest.mark.asyncio
async def test_the_library_map_reads_photo_state_under_the_library_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.geo_box import GeoBox
    from src.services.library import map as library_map

    seen = _map_world(monkeypatch, 'store')
    f = LibraryFilterSpec(place=('country:PT',))
    box = GeoBox(west=-9.0, south=38.0, east=-8.0, north=39.0)
    out = await library_map.library_map_cells(cast('Any', None), PROJECT, f, zoom=4, box=box)
    where, _params, kw = seen['grid']
    assert any('photo_places' in w for w in where)
    assert kw['zoom'] == 7
    assert kw['box'] == box
    assert out.n_located_matching == 3
    assert out.n_unlocated_matching == 4


@pytest.mark.asyncio
async def test_the_library_map_serves_nothing_under_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.library import map as library_map

    seen = _map_world(monkeypatch, 'drop')
    out = await library_map.library_map_cells(
        cast('Any', None), PROJECT, LibraryFilterSpec(), zoom=4, box=None
    )
    assert out.features == []
    assert 'grid' not in seen


@pytest.mark.asyncio
async def test_a_coarse_library_map_widens_the_viewport_and_stops_at_about_a_kilometre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.geo_box import GeoBox
    from src.services.library import map as library_map

    seen = _map_world(monkeypatch, 'store_coarse')
    box = GeoBox(west=-8.4567, south=38.1234, east=-8.0123, north=38.9876)
    out = await library_map.library_map_cells(
        cast('Any', None), PROJECT, LibraryFilterSpec(), zoom=22, box=box
    )
    kw = seen['grid'][2]
    assert out.precision == 15
    assert kw['coarse'] is True
    assert (kw['box'].west, kw['box'].south, kw['box'].east, kw['box'].north) == (
        -8.46,
        38.12,
        -8.01,
        38.99,
    )


def test_the_cell_statement_is_the_workspace_one_over_photo_state() -> None:
    from src.db.repos import library_map_reads, photo_reads

    library = library_map_reads.cells_sql(['s.project_id = :p'], coarse=False, with_pin=True)
    assert 'FROM photo_state s WHERE s.project_id = :project AND s.lat IS NOT NULL' in library
    assert 'min(s.photo_key)' in library
    workspace = photo_reads.map_grid_statement(
        box_sql='TRUE', where=[], coarse=False, with_pin=True
    )
    assert 'FROM photo_capture c WHERE c.project_id = :project' in workspace


def test_the_map_meta_is_unavailable_under_drop_and_without_a_position() -> None:
    from src.services.curation.map_cells import meta_of

    dropped = meta_of('drop', 5, 2, (1.0, 2.0, 3.0, 4.0), tile_url='t', tile_attribution='a')
    assert dropped.available is False
    assert dropped.n_without_location == 7
    none = meta_of('store', 0, 9, None, tile_url='t', tile_attribution='a')
    assert none.available is False
    some = meta_of('store', 4, 1, (1.0, 2.0, 3.0, 4.0), tile_url='t', tile_attribution='a')
    assert some.available is True
    assert some.bounds is not None
