"""Places: the keys of the place filter, its clauses under each location policy, the country names."""

from __future__ import annotations

import json
import uuid
from typing import Any, cast

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, PENDING, filter_conjuncts, place
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_places as repo
from src.domain.country_names import COUNTRY_NAMES, country_name
from src.domain.library_filter import LibraryFilterSpec
from src.domain.place_keys import parse_place_key
from src.services.library import places as jobs, places_load as load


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
    assert 'people' in FAMILIES
    # every family has landed, chapter 9's included
    assert dict(PENDING) == {}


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


def _map_world(
    monkeypatch: pytest.MonkeyPatch, policy: str, styles: dict[str, str] | None = None
) -> dict[str, Any]:
    from src.db.repos import library_map_reads, photo_reads
    from src.db.repos.photo_reads import PictureRef
    from src.services.library import map as library_map

    seen: dict[str, Any] = {}

    async def scope_for(*_a: Any) -> LibraryScope:
        return _scope(policy)

    async def map_grid(_s: Any, _p: Any, where: Any, params: Any, **kw: Any) -> list[Any]:
        seen['grid'] = (tuple(where), dict(params), kw)
        return (
            [photo_reads.MapCell(x=1, y=1, n=1, lat=38.7, lon=-9.1, pin=5)]
            if policy != 'drop'
            else []
        )

    async def pins(_s: Any, keys: Any) -> dict[int, PictureRef]:
        return {k: PictureRef(uuid.UUID(int=k).hex, 'abc123def456') for k in keys}

    async def counts(*_a: Any) -> tuple[int, int, None]:
        return 3, 4, None

    async def shown(*_a: Any) -> dict[str, str]:
        return styles or {}

    monkeypatch.setattr(library_map, 'surface_styles', shown)
    monkeypatch.setattr(library_map, 'project_tx', lambda *_a: _NoTx())
    monkeypatch.setattr(library_map.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(library_map_reads, 'map_grid', map_grid)
    monkeypatch.setattr(library_map.photo_reads, 'pin_pictures', pins)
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
@pytest.mark.parametrize(
    ('styles', 'served'), [({}, True), ({'face': 'blur'}, False), ({'plate': 'cover'}, False)]
)
async def test_a_map_pin_serves_its_thumbnail_only_while_nothing_is_covered(
    monkeypatch: pytest.MonkeyPatch, styles: dict[str, str], served: bool
) -> None:
    from src.services.library import map as library_map

    _map_world(monkeypatch, 'store', styles)
    out = await library_map.library_map_cells(
        cast('Any', None), PROJECT, LibraryFilterSpec(), zoom=22, box=None
    )
    (feature,) = out.features
    assert feature.properties.image_id == uuid.UUID(int=5).hex
    assert (feature.properties.thumbnail_url is not None) is served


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


_FOUND = repo.NearestPlace(2267057, 'Lisboa', 'PT', '14', 'Lisboa', 3.2)


def _line(**over: str) -> str:
    base = {
        0: '3038832', 1: 'Vila', 2: 'Vila', 3: '', 4: '42.5', 5: '1.5', 6: 'P', 7: 'PPL',
        8: 'AD', 9: '', 10: '03', 11: '', 14: '1418', 18: '2024-11-04',
    }  # fmt: skip
    fields = [base.get(i, '') for i in range(19)]
    for index, value in over.items():
        fields[int(index)] = value
    return '\t'.join(fields)


def test_a_cities_line_becomes_a_place_with_its_region_names() -> None:
    rows = list(
        load.parse_cities(
            iter([_line(**{'11': 'M'}) + '\n']), {'AD.03': 'Encamp'}, {'AD.03.M': 'Anyplace'}, 'v1'
        )
    )
    assert rows == [
        (3038832, 'Vila', 'Vila', 'AD', '03', 'Encamp', 'Anyplace', 42.5, 1.5, 1418, None, 'v1')
    ]


def test_a_neighbourhood_row_is_not_a_place_of_its_own() -> None:
    """GeoNames lists some districts of a city as sections of a populated place (``PPLX``: Rome's "Pigna"). Left
    in, the nearest row of a photo in the old town is always a district, so a library never holds the city itself
    and a typed "Rome" names no place."""
    section = _line(**{'0': '2973189', '1': 'Paris 03 Temple', '2': 'Paris 03 Temple', '7': 'PPLX'})
    city = _line(**{'0': '2988507', '1': 'Paris', '2': 'Paris', '7': 'PPLC'})
    rows = list(load.parse_cities(iter([section + '\n', city + '\n']), {}, {}, 'v'))
    assert [(r[0], r[1]) for r in rows] == [(2988507, 'Paris')]


def test_a_section_line_with_a_bad_shape_still_raises() -> None:
    with pytest.raises(load.PlaceDataError, match='position'):
        list(load.parse_cities(iter([_line(**{'4': '91', '7': 'PPLX'})]), {}, {}, 'v'))


def test_the_stored_version_names_the_row_filter_so_a_reload_replaces_the_old_rows() -> None:
    assert (
        load.stored_version('geonames-2026-12-01')
        == 'geonames-2026-12-01+sections-of-no-town-out+districts-up'
    )


@pytest.mark.parametrize(
    ('line', 'message'),
    [
        ('1\tshort', '19'),
        (_line(**{'4': '91'}), 'position'),
        (_line(**{'4': 'north'}), 'cities500 line 1'),
        (_line(**{'8': ''}), 'country'),
    ],
)
def test_a_bad_cities_line_raises_and_names_the_line(line: str, message: str) -> None:
    with pytest.raises(load.PlaceDataError, match=message):
        list(load.parse_cities(iter([line]), {}, {}, 'v'))


def test_a_code_file_row_of_the_wrong_width_raises() -> None:
    assert load.parse_names('AD.03\tEncamp\tEncamp\t1\n\n') == {'AD.03': 'Encamp'}
    with pytest.raises(load.PlaceDataError):
        load.parse_names('AD.03\tEncamp\n')


@pytest.mark.parametrize(
    ('policy', 'expected'),
    [
        ('store', (2267057, 'Lisboa')),
        ('store_coarse', (None, None)),
    ],
)
def test_the_policy_decides_whether_the_town_is_kept(
    policy: str, expected: tuple[int | None, str | None]
) -> None:
    row = jobs.place_row(7, 9, _FOUND, policy)
    assert row is not None
    assert (row['geonames_id'], row['locality']) == expected
    assert (row['country_code'], row['admin1'], row['admin2']) == ('PT', '14', 'Lisboa')


def test_drop_a_missing_or_distant_town_leaves_no_row() -> None:
    assert jobs.place_row(7, 9, _FOUND, 'drop') is None
    assert jobs.place_row(7, 9, None, 'store') is None
    far = repo.NearestPlace(1, 'x', 'PT', None, None, jobs.MAX_KM + 1)
    assert jobs.place_row(7, 9, far, 'store') is None


@pytest.mark.parametrize('policy', ['store', 'store_coarse'])
@pytest.mark.parametrize('found_town', [None, repo.NearestPlace(1, 'x', 'PT', '14', 'y', 101.0)])
def test_a_position_with_no_town_in_reach_takes_the_country_of_its_outline_and_no_town(
    policy: str, found_town: repo.NearestPlace | None
) -> None:
    row = jobs.place_row(7, 9, found_town, policy, country='AQ')
    assert row == {
        'photo_key': 7,
        'analyser_id': 9,
        'geonames_id': None,
        'country_code': 'AQ',
        'admin1': None,
        'admin2': None,
        'locality': None,
        'point_gers_id': None,
    }


def test_the_town_in_reach_names_the_photo_even_when_an_outline_is_given() -> None:
    row = jobs.place_row(7, 9, _FOUND, 'store', country='ES')
    assert row is not None
    assert (row['country_code'], row['locality']) == ('PT', 'Lisboa')


def test_drop_keeps_no_country_either() -> None:
    assert jobs.place_row(7, 9, None, 'drop', country='AQ') is None


def _ring(*points: tuple[float, float]) -> list[list[float]]:
    return [[x, y] for x, y in points]


_SQUARE = _ring((0, 0), (4, 0), (4, 4), (0, 4), (0, 0))
_HOLE = _ring((1, 1), (2, 1), (2, 2), (1, 2), (1, 1))


def _shape_line(gid: int, geometry: dict[str, Any]) -> str:
    return f'{gid}\t{json.dumps(geometry)}'


def test_a_country_info_line_maps_the_geoname_id_to_its_iso_code() -> None:
    columns = [''] * 19
    columns[0], columns[16] = 'GL', '3425505'
    other = [''] * 19
    other[0] = 'XX'  # no geonameid: not a country with a shape
    text = '# header\n#ISO\n' + '\t'.join(columns) + '\n' + '\t'.join(other) + '\n'
    assert load.parse_country_ids(text) == {3425505: 'GL'}
    with pytest.raises(load.PlaceDataError, match='countryInfo'):
        load.parse_country_ids('AD\tAND\n')


def test_a_polygon_and_a_multipolygon_become_one_row_per_ring_without_the_closing_vertex() -> None:
    lines = [
        'geoNameId\tgeoJSON',
        _shape_line(5, {'type': 'Polygon', 'coordinates': [_SQUARE, _HOLE]}),
        _shape_line(6, {'type': 'MultiPolygon', 'coordinates': [[_SQUARE], [_HOLE]]}),
    ]
    rows = list(load.parse_shapes(iter(lines), {5: 'AA', 6: 'BB'}, 'v1'))
    assert rows == [
        (5, 'AA', 0, 0, '((0,0),(4,0),(4,4),(0,4))', 'v1'),
        (5, 'AA', 0, 1, '((1,1),(2,1),(2,2),(1,2))', 'v1'),
        (6, 'BB', 0, 0, '((0,0),(4,0),(4,4),(0,4))', 'v1'),
        (6, 'BB', 1, 0, '((1,1),(2,1),(2,2),(1,2))', 'v1'),
    ]


def test_a_ring_with_fewer_than_three_distinct_points_has_no_area_and_is_not_stored() -> None:
    sliver = _ring((0, 0), (0.0004, 0), (0, 0))
    lines = ['geoNameId\tgeoJSON', _shape_line(5, {'type': 'Polygon', 'coordinates': [sliver]})]
    assert list(load.parse_shapes(iter(lines), {5: 'AA'}, 'v1')) == []


@pytest.mark.parametrize(
    ('line', 'message'),
    [
        ('5', 'shapes_all_low line 2'),
        ('x\t{}', 'shapes_all_low line 2'),
        ('9\t{"type":"Polygon","coordinates":[]}', 'no country'),
        ('5\t{"type":"Point","coordinates":[1,2]}', 'Point'),
        ('5\t{"type":"Polygon","coordinates":[[[0,0],[1,95],[2,0],[0,0]]]}', 'position'),
        ('5\tnot json', 'shapes_all_low line 2'),
    ],
)
def test_a_bad_shape_line_raises_and_names_the_line(line: str, message: str) -> None:
    with pytest.raises(load.PlaceDataError, match=message):
        list(load.parse_shapes(iter(['geoNameId\tgeoJSON', line]), {5: 'AA'}, 'v'))


def test_a_shape_file_with_another_header_is_not_the_geonames_file() -> None:
    with pytest.raises(load.PlaceDataError, match='header'):
        list(load.parse_shapes(iter(['id\tshape', '5\t{}']), {5: 'AA'}, 'v'))


def test_the_place_job_is_a_library_job_with_its_task_route_and_tick() -> None:
    from src.config.advisory_locks import LIBRARY_PLACES
    from src.config.job_kinds import KINDS
    from src.config.task_routes import ROUTES

    kind = KINDS['library_places']
    assert ROUTES[kind.task_name] == kind.queue == 'library'
    assert LIBRARY_PLACES == 35


# rows of GeoNames cities500 (2026-12): id, name, lat, lon, feature code, admin1, admin2, admin3, admin4
_PARIS = (2988507, 'Paris', '48.85341', '2.3488', 'PPLC', '11', '75', '751', '75056')
_TEMPLE = (2973189, 'Paris 03 Temple', '48.8637', '2.3615', 'PPL', '11', '75', '751', '75056')
_HOTEL_DE_VILLE = (
    3013131,
    'Paris 04 Hôtel-de-Ville',
    '48.8601',
    '2.3507',
    'PPL',
    '11',
    '75',
    '751',
    '75056',
)
_VAUGIRARD = (2970479, 'Paris 15 Vaugirard', '48.8412', '2.3003', 'PPL', '11', '75', '751', '75056')
_VANVES = (2970761, 'Vanves', '48.82345', '2.29025', 'PPL', '11', '92', '923', '92075')
_MARSEILLE = (2995469, 'Marseille', '43.29695', '5.38107', 'PPLA', '93', '13', '133', '13055')
_MARSEILLE_2 = (7284883, 'Marseille 02', '43.29664', '5.37034', 'PPLA5', '93', '13', '133', '13055')
_AIX = (3038354, 'Aix-en-Provence', '43.5283', '5.44973', 'PPLA3', '93', '13', '131', '13001')


def _real(row: tuple[object, ...]) -> str:
    gid, name, lat, lon, code, a1, a2, a3, a4 = row
    return _line(**{
        '0': str(gid), '1': str(name), '2': str(name), '4': str(lat), '5': str(lon), '7': str(code),
        '8': 'FR', '10': str(a1), '11': str(a2), '12': str(a3), '13': str(a4),
    }) + '\n'  # fmt: skip


def _parents(*rows: tuple[object, ...]) -> dict[int, int | None]:
    return {r[0]: r[10] for r in load.parse_cities(iter([_real(x) for x in rows]), {}, {}, 'v')}


def test_the_arrondissements_of_paris_and_marseille_belong_to_the_city() -> None:
    """GeoNames files them as towns (Paris's as ``PPL``, Marseille's as ``PPLA5``): the nearest row of a photo in
    the city is a district, so the city was held by no photo and listed at no level."""
    got = _parents(_TEMPLE, _PARIS, _MARSEILLE_2, _HOTEL_DE_VILLE, _MARSEILLE, _AIX, _VANVES)
    assert got == {
        2973189: 2988507, 2988507: None, 3013131: 2988507,
        7284883: 2995469, 2995469: None, 3038354: None, 2970761: None,
    }  # fmt: skip


def test_a_town_of_another_municipality_is_not_a_district_whatever_its_hierarchy_says() -> None:
    """The hierarchy file lists Vanves and Neuilly as the parents of Paris 15 and 16; the admin4 code says Paris."""
    got = _parents(_VAUGIRARD, _VANVES, _PARIS)
    assert (got[2970479], got[2970761], got[2988507]) == (2988507, None, None)


def test_a_municipality_with_no_seat_code_or_two_equal_ones_names_no_town() -> None:
    plain = (7, 'Hameau', '48.0', '2.0', 'PPL', '11', '75', '751', '75099')
    other = (8, 'Lieu', '48.01', '2.01', 'PPL', '11', '75', '751', '75099')
    seat_a = (9, 'Un', '49.0', '3.0', 'PPLA4', '11', '75', '751', '75100')
    seat_b = (10, 'Deux', '49.01', '3.01', 'PPLA4', '11', '75', '751', '75100')
    assert set(_parents(plain, other, seat_a, seat_b).values()) == {None}


def test_a_country_without_an_admin4_code_rolls_nothing_up() -> None:
    city = (1, 'Stadt', '50.0', '8.0', 'PPLA2', '05', '06', '064', '')
    near = (2, 'Dorf', '50.01', '8.01', 'PPL', '05', '06', '064', '')
    assert set(_parents(city, near).values()) == {None}


def test_the_district_parents_pick_the_highest_seat_code() -> None:
    units = {
        ('FR', '11', '75', '751', '75056'): [(1, 'PPL'), (2, 'PPLA'), (3, 'PPLA3'), (4, 'PPLA5')]
    }
    assert load.district_parents(units) == {1: 2, 3: 2, 4: 2}


def test_a_section_of_a_city_is_loaded_as_a_district_and_one_of_no_town_is_not() -> None:
    """Lyon's arrondissements are ``PPLX`` in GeoNames; with the town named they anchor positions of the city,
    and Rome's "Pigna", whose unit has no seat code in the file, is dropped as before."""
    lyon = (2996944, 'Lyon', '45.74846', '4.84671', 'PPLA', '84', '69', '691', '69123')
    lyon_2 = (6543968, 'Lyon 02', '45.7484', '4.8277', 'PPLX', '84', '69', '691', '69123')
    pigna = (99, 'Pigna', '41.89', '12.48', 'PPLX', '07', 'RM', '058', '')
    rows = list(load.parse_cities(iter([_real(x) for x in (lyon_2, lyon, pigna)]), {}, {}, 'v'))
    assert [(r[0], r[10]) for r in rows] == [(6543968, 2996944), (2996944, None)]
