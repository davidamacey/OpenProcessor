"""The project map: GeoJSON cells from the P15 grid statement, under the location policy.

The repository functions are replaced by recorders; the statements themselves are tested as text in
tests/storage/test_photo_reads_sql.py and by plan in tests/db/test_photo_reads.py."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.config import CurationConfig
from src.config.curation import _tile_url
from src.db.queries.item_filter import FilterNotMovedError, FilterScope
from src.db.repos.photo_reads import MapCell, PhotoFilterSql, PhotoTotals, PictureRef
from src.domain.geo_box import parse_geo_box
from src.domain.item_filter import ItemFilter
from src.routers.curation import map as route
from src.services.curation import map_cells


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID('00000000-0000-0000-0000-000000000001')
SESSION: Any = object()


@asynccontextmanager
async def _tx(session: Any, project_id: Any) -> AsyncIterator[None]:
    yield


class Recorder:
    """Stands in for the repository functions the map calls and records their arguments."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        cells: list[MapCell] | None = None,
        totals: PhotoTotals | None = None,
        extent: tuple[float, float, float, float] | None = (7.0, 46.0, 9.0, 48.0),
    ) -> None:
        self.grid: list[dict[str, Any]] = []
        self.counts: list[tuple[bool, PhotoFilterSql]] = []
        self._cells = cells or []
        self._totals = totals or PhotoTotals(located=3, unlocated=4)
        self._extent = extent
        monkeypatch.setattr(map_cells.photo_reads, 'map_grid', self._map_grid)
        monkeypatch.setattr(map_cells.photo_reads, 'photo_totals', self._photo_totals)
        monkeypatch.setattr(map_cells.photo_reads, 'map_extent', self._map_extent)
        monkeypatch.setattr(map_cells.photo_reads, 'pin_pictures', self._pins)
        monkeypatch.setattr(map_cells.photo_reads, 'count_matching_photos', self._count)
        monkeypatch.setattr(map_cells, 'resolve_scope', self._scope)
        monkeypatch.setattr(map_cells, 'project_tx', _tx)

    async def _scope(self, session: Any, project_id: Any, f: ItemFilter) -> FilterScope:
        return FilterScope(class_family=(3,), location_policy='store')

    async def _map_grid(self, session: Any, project_id: Any, **kw: Any) -> list[MapCell]:
        self.grid.append(kw)
        return self._cells

    async def _photo_totals(self, session: Any, project_id: Any) -> PhotoTotals:
        return self._totals

    async def _map_extent(self, session: Any, project_id: Any) -> Any:
        return self._extent

    async def _pins(self, session: Any, keys: Any) -> dict[int, PictureRef]:
        return {k: PictureRef(f'img-{k}', f'key-{k}') for k in keys}

    async def _count(
        self, session: Any, project_id: Any, flt: PhotoFilterSql, *, located: bool
    ) -> int:
        self.counts.append((located, flt))
        return 2 if located else 1


CELLS = [MapCell(267, 179, 12, 47.987654321, 8.123456789, None), MapCell(268, 179, 1, 47.5, 9.5, 7)]


async def _cells(policy: str, f: ItemFilter | None = None, **kw: Any) -> Any:
    return await map_cells.map_cells(
        SESSION, PROJECT, policy, f or ItemFilter(), zoom=kw.get('zoom', 6), box=kw.get('box')
    )


@pytest.mark.asyncio
async def test_cells_are_a_geojson_feature_collection_with_lon_lat_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, cells=CELLS)
    got = (await _cells('store')).model_dump(mode='json')
    assert got['type'] == 'FeatureCollection'
    assert got['precision'] == 9
    first = got['features'][0]
    assert first['geometry'] == {'type': 'Point', 'coordinates': [8.123457, 47.987654]}
    assert (first['properties']['count'], first['properties']['tile']) == (12, '9/267/179')
    assert rec.grid[0]['zoom'] == 9
    assert (rec.grid[0]['coarse'], rec.grid[0]['cells']) == (False, map_cells.MAX_CELLS)


@pytest.mark.asyncio
async def test_drop_serves_nothing_and_reads_no_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch, cells=CELLS)
    got = await _cells('drop')
    assert (got.features, got.n_located_matching, got.n_unlocated_matching) == ([], 0, 0)
    assert rec.grid == []
    meta = await map_cells.map_meta(
        SESSION, PROJECT, 'drop', tile_url='u/{z}/{x}/{y}', tile_attribution='a'
    )
    assert (meta.available, meta.n_located, meta.bounds) == (False, 0, None)
    # Under `drop` no photo has a served position.
    assert meta.n_without_location == 7


@pytest.mark.asyncio
async def test_store_coarse_caps_the_cell_size_and_asks_for_rounded_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, cells=CELLS)
    got = await _cells('store_coarse', zoom=20)
    assert got.precision == map_cells.COARSE_MAX_PRECISION
    assert (rec.grid[0]['zoom'], rec.grid[0]['coarse']) == (15, True)
    full = await _cells('store', zoom=20)
    assert full.precision == map_cells.MAX_PRECISION


@pytest.mark.asyncio
async def test_a_box_goes_to_the_grid_and_may_cross_the_antimeridian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    box = parse_geo_box('170,-10,-170,10')
    await _cells('store', box=box)
    assert rec.grid[0]['box'] == box
    assert box.west > box.east


@pytest.mark.parametrize('raw', ['1,2,3', 'a,b,c,d', '0,-91,10,10', '0,10,10,5', '-181,0,10,10'])
def test_a_bad_bbox_is_refused(raw: str) -> None:
    with pytest.raises(ValueError, match='geo_bbox needs'):
        parse_geo_box(raw)


@pytest.mark.asyncio
async def test_a_large_project_ships_a_capped_number_of_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    many = [MapCell(n, 1, 1, 47.0, 8.0, None) for n in range(map_cells.MAX_CELLS + 1)]
    rec = Recorder(monkeypatch, cells=many)
    got = await _cells('store')
    assert len(got.features) == map_cells.MAX_CELLS
    assert got.truncated is True
    assert rec.grid[0]['cells'] == map_cells.MAX_CELLS


@pytest.mark.asyncio
async def test_a_filter_is_one_statement_with_no_cap_and_counts_follow_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    f = ItemFilter(
        class_names=['car'], taken_from=dt.date(2024, 3, 5), taken_to=dt.date(2024, 3, 6)
    )
    got = await _cells('store', f)
    flt = rec.grid[0]['flt']
    assert 'c.taken_utc' in ' '.join(flt.photo)
    assert flt.items  # the item part is a semi-join inside the statement, not a list of ids
    assert (got.n_located_matching, got.n_unlocated_matching) == (2, 1)
    assert [located for located, _ in rec.counts] == [True, False]
    assert not hasattr(got, 'join_truncated')


@pytest.mark.asyncio
async def test_an_unfiltered_map_counts_from_the_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch, totals=PhotoTotals(located=3, unlocated=2))
    got = await _cells('store')
    assert (got.n_located_matching, got.n_unlocated_matching) == (3, 2)
    assert rec.counts == []


@pytest.mark.asyncio
async def test_a_filter_of_an_unmoved_family_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    Recorder(monkeypatch)
    with pytest.raises(FilterNotMovedError):
        await _cells('store', ItemFilter(open_vocab_set='run'))


@pytest.mark.asyncio
async def test_the_meta_gate_reports_extent_and_tile_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Recorder(monkeypatch)
    meta = await map_cells.map_meta(
        SESSION, PROJECT, 'store', tile_url='https://t/{z}/{x}/{y}.png', tile_attribution='osm'
    )
    assert meta.available is True
    assert meta.bounds is not None
    assert (meta.bounds.west, meta.bounds.north) == (7.0, 48.0)
    assert (meta.n_located, meta.n_without_location) == (3, 4)
    assert (meta.tile_url, meta.tile_attribution) == ('https://t/{z}/{x}/{y}.png', 'osm')
    Recorder(monkeypatch, totals=PhotoTotals(0, 5), extent=None)
    none = await map_cells.map_meta(SESSION, PROJECT, 'store', tile_url='u', tile_attribution='a')
    assert (none.available, none.bounds) == (False, None)


def test_a_tile_key_is_a_box_in_degrees() -> None:
    world = map_cells.tile_box('0/0/0')
    assert (world.west, world.east) == (-180.0, 180.0)
    assert world.north == pytest.approx(85.0511, abs=1e-3)
    assert map_cells.tile_box('1/1/0').west == 0.0
    for bad in ('3/9/0', 'a/b/c', '1/2', '23/0/0'):
        with pytest.raises(map_cells.MapQueryError):
            map_cells.tile_box(bad)


@pytest.mark.asyncio
async def test_the_route_answers_geo_json_and_a_bad_box_is_a_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException

    Recorder(monkeypatch, cells=CELLS)

    async def policy() -> str:
        return 'store'

    monkeypatch.setattr(route, 'get_location_policy', policy)
    monkeypatch.setattr(route, 'current_project_id', lambda: PROJECT)
    response = await route.get_map_cells(SESSION, ItemFilter(), zoom=6, bbox=None)
    assert response.media_type == 'application/geo+json'
    assert json.loads(response.body)['type'] == 'FeatureCollection'
    with pytest.raises(HTTPException) as bad:
        await route.get_map_cells(SESSION, ItemFilter(), zoom=6, bbox='1,2')
    assert bad.value.status_code == 400
    with pytest.raises(HTTPException) as unmoved:
        await route.get_map_cells(
            SESSION, ItemFilter(embedding_state=['deferred']), zoom=6, bbox=None
        )
    assert unmoved.value.status_code == 400


def test_the_tile_template_is_validated_and_defaults_to_openstreetmap() -> None:
    config = CurationConfig()
    assert config.map_tile_url == 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
    assert 'OpenStreetMap' in config.map_tile_attribution
    assert _tile_url('https://tiles.lan/{z}/{x}/{y}.png') == 'https://tiles.lan/{z}/{x}/{y}.png'
    with pytest.raises(ValueError, match='OP_MAP_TILE_URL'):
        _tile_url('https://tiles.lan/tiles.png')


@pytest.mark.asyncio
async def test_cell_serves_its_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    Recorder(monkeypatch, cells=CELLS)
    got = (await _cells('store')).model_dump(mode='json')
    served = got['features'][0]['properties']['bounds']
    assert served == map_cells.tile_box('9/267/179').model_dump()
    coarse = (await _cells('store_coarse')).model_dump(mode='json')
    # Rounded outward to 0.01 degree, never finer than the policy serves.
    edge = coarse['features'][0]['properties']['bounds']
    assert all(round(v, 2) == v for v in edge.values())
    box = map_cells.tile_box('9/267/179')
    assert edge['west'] <= box.west
    assert edge['east'] >= box.east


@pytest.mark.asyncio
async def test_single_photo_cell_at_max_precision_serves_its_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lone = [MapCell(1, 1, 1, 47.0, 8.0, 9), MapCell(2, 1, 3, 47.0, 8.1, 8)]
    rec = Recorder(monkeypatch, cells=lone)
    got = (await _cells('store', zoom=19)).model_dump(mode='json')
    one, many = (f['properties'] for f in got['features'])
    assert one['image_id'] == 'img-9'
    assert one['thumbnail_url'].endswith('/images/img-9/thumbnail?c=key-9')
    assert (many['image_id'], many['thumbnail_url']) == (None, None)
    assert rec.grid[0]['with_pin'] is True
    await _cells('store', zoom=6)
    assert rec.grid[1]['with_pin'] is False


@pytest.mark.asyncio
async def test_the_edge_of_the_world_stays_inside_the_tile_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Recorder(monkeypatch, cells=[MapCell(2**9, 0, 1, 10.0, 180.0, None)])
    got = await _cells('store')
    assert got.features[0].properties.tile == f'9/{2**9 - 1}/0'
