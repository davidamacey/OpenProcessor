"""The photo page (P6) and map grid (P15) statements as text, offline; the plans are tested in
tests/db/test_photo_reads.py."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest

from src.db.queries.item_filter import FilterScope
from src.db.repos.photo_reads import (
    PageFilter,
    PageSegment,
    PhotoFilterSql,
    count_matching_photos,
    crop_source,
    crop_sources,
    map_grid,
    map_grid_statement,
    page_statement,
    photo_source,
    translate_filter,
)
from src.domain.geo_box import GeoBox
from src.domain.item_filter import ItemFilter
from src.domain.item_geometry import crop_revision


if TYPE_CHECKING:
    from collections.abc import Iterator


PROJECT = uuid.uuid4()


def _segment(kind: str = 'photos', seg: str = 'v') -> PageSegment:
    return PageSegment(
        kind=kind,
        seg=seg,
        select_list='p.photo_key AS k0',
        key_labels='pg.k0',
        keyset_sql='p.photo_key < CAST(:ks0 AS bigint)',
        keyset_params={'ks0': 7},
        order_sql='p.photo_key DESC',
        outer_order_sql='pg.k0 DESC',
    )


def _statement(flt: PageFilter, segment: PageSegment | None = None) -> str:
    sql, _ = page_statement(
        segment or _segment(), flt, project_id=PROJECT, limit=61, include_test=False
    )
    return sql


def test_the_item_filter_sits_inside_the_limited_subquery() -> None:
    sql = _statement(PageFilter(items='s.class_id = ANY(:flt0)', params={'flt0': [1]}))
    inner = sql[sql.index('FROM (') : sql.index(') pg')]
    assert 'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = p.photo_key' in inner
    assert 'LIMIT :lim' in inner


def test_without_an_item_filter_there_is_no_semi_join() -> None:
    inner = _statement(PageFilter()).split(') pg')[0]
    assert 'item_state' not in inner


def test_the_card_facts_join_the_page_only_and_the_boxes_are_a_lateral() -> None:
    sql = _statement(PageFilter())
    outer = sql.split(') pg')[1]
    assert 'photo_counts_now' in outer
    assert 'JOIN LATERAL' in outer
    assert 'OFFSET' not in sql


def test_a_page_binds_the_project_the_limit_and_the_keyset() -> None:
    _, params = page_statement(
        _segment(), PageFilter(), project_id=PROJECT, limit=61, include_test=True
    )
    assert params['project'] == PROJECT
    assert params['lim'] == 61
    assert params['ks0'] == 7
    assert params['include_test'] is True


def test_the_present_capture_times_drive_from_the_capture_index() -> None:
    present = _statement(PageFilter(), _segment('taken', 'v'))
    missing = _statement(PageFilter(), _segment('taken', 'n'))
    assert 'FROM photo_capture c JOIN photos p' in present
    assert 'c.project_id = :project' in present
    assert 'FROM photos p LEFT JOIN photo_capture c' in missing


def test_a_count_filter_joins_the_base_counts_once() -> None:
    inner = _statement(PageFilter(counts=['pc.unlabeled > 0'])).split(') pg')[0]
    assert inner.count('photo_counts pc') == 1


def test_the_map_grid_is_one_group_by_over_the_located_photos() -> None:
    sql = map_grid_statement(
        box_sql='point(c.lon, c.lat) <@ box(a, b)', where=[], coarse=False, with_pin=False
    )
    assert 'GROUP BY 1, 2' in sql
    assert 'c.lat IS NOT NULL' in sql
    assert '<@ box(' in sql
    assert 'round(' not in sql


def test_a_coarse_policy_rounds_the_centroids_in_the_statement() -> None:
    sql = map_grid_statement(box_sql='TRUE', where=[], coarse=True, with_pin=True)
    assert sql.count('round(') == 2
    assert 'min(c.photo_key) AS pin' in sql


class _Session:
    """Records the statement and values the repository executes."""

    def __init__(self) -> None:
        self.sql: list[str] = []
        self.params: list[dict[str, object]] = []

    async def execute(self, statement: object, params: dict[str, object]) -> object:
        self.sql.append(str(statement))
        self.params.append(params)

        class _Result:
            def __iter__(self) -> object:
                return iter(())

            def scalar_one(self) -> int:
                return 0

        return _Result()


def _flt(f: ItemFilter, key: str = 'c.photo_key') -> PhotoFilterSql:
    scope = FilterScope(class_family=(3,), location_policy='store')
    return translate_filter(f, scope, key=key, capture='c')


@pytest.mark.asyncio
async def test_the_map_grid_holds_the_item_semi_join_and_the_viewport_in_one_statement() -> None:
    session = _Session()
    flt = _flt(ItemFilter(class_names=['car'], source='camera'))
    box = GeoBox(west=1.0, south=2.0, east=3.0, north=4.0)
    await map_grid(
        session,  # type: ignore[arg-type]
        PROJECT,
        zoom=9,
        flt=flt,
        box=box,
        coarse=False,
        with_pin=False,
        cells=5000,
    )
    sql, params = session.sql[0], session.params[0]
    assert 'EXISTS (SELECT 1 FROM item_state s WHERE s.photo_key = c.photo_key' in sql
    assert sql.count('public.op_capture_photos_in_box(box(') == 1
    assert params['cells'] == 5001
    assert all(f':{name}' in sql for name in params if name.startswith(('flt', 'pho')))


@pytest.mark.asyncio
async def test_unlocated_photos_are_counted_from_photos_with_a_left_join() -> None:
    session = _Session()
    flt = _flt(ItemFilter(class_names=['car']), key='p.photo_key')
    await count_matching_photos(session, PROJECT, flt, located=False)  # type: ignore[arg-type]
    sql = session.sql[0]
    assert 'FROM photos p LEFT JOIN photo_capture c' in sql
    assert 's.photo_key = p.photo_key' in sql
    await count_matching_photos(session, PROJECT, _flt(ItemFilter()), located=True)  # type: ignore[arg-type]
    assert 'FROM photo_capture c' in session.sql[1]


class _One:
    def __init__(self, row: dict[str, object] | None) -> None:
        self._row = row

    def mappings(self) -> _One:
        return self

    def first(self) -> dict[str, object] | None:
        return self._row

    def __iter__(self) -> Iterator[dict[str, object]]:
        return iter([] if self._row is None else [self._row])


class _Rows(_Session):
    def __init__(self, row: dict[str, object] | None) -> None:
        super().__init__()
        self._answer = _One(row)

    async def execute(self, statement: object, params: dict[str, object]) -> object:
        await super().execute(statement, params)
        return self._answer


_PHOTO_ROW: dict[str, object] = {
    'photo_key': 5,
    'image_id': uuid.UUID(int=9),
    'storage_key': 'source/source_root/a.jpg',
    'size_bytes': 7,
    'imohash': bytes(range(16)),
    'content_sha256': None,
    'width': 40,
    'height': 30,
    'media_kind': 'photo',
    'locked': False,
}


@pytest.mark.asyncio
async def test_a_photo_is_read_by_its_unique_wire_id_and_its_hashes_become_hex() -> None:
    session = _Rows(_PHOTO_ROW)
    got = await photo_source(session, PROJECT, uuid.UUID(int=9))  # type: ignore[arg-type]
    assert got is not None
    assert (got.image_id, got.imohash, got.content_sha256) == (
        uuid.UUID(int=9).hex,
        bytes(range(16)).hex(),
        None,
    )
    assert 'p.project_id = :project AND p.image_id = :id' in session.sql[0]


@pytest.mark.asyncio
async def test_an_item_is_read_by_its_crop_id_with_its_photo_and_box() -> None:
    row = {
        **_PHOTO_ROW,
        'crop_id': uuid.UUID(int=4),
        'item_key': 3,
        'bbox': [0.1, 0.2, 0.3, 0.4],
        'detector_class_name': 'car',
        'detector_confidence': 0.9,
    }
    session = _Rows(row)
    got = await crop_source(session, PROJECT, uuid.UUID(int=4))  # type: ignore[arg-type]
    assert got is not None
    assert (got.item_key, got.bbox, got.photo.photo_key) == (3, (0.1, 0.2, 0.3, 0.4), 5)
    assert (got.detector_class_name, got.detector_confidence) == ('car', 0.9)
    assert got.crop_revision == crop_revision((0.1, 0.2, 0.3, 0.4))
    assert 'i.project_id = :project AND i.crop_id = ANY(:ids)' in session.sql[0]
    assert (await crop_source(_Rows(None), PROJECT, uuid.UUID(int=4))) is None  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_crop_sources_reads_every_id_in_one_statement_keyed_by_wire_id() -> None:
    row = {
        **_PHOTO_ROW,
        'crop_id': uuid.UUID(int=4),
        'item_key': 3,
        'bbox': [0.1, 0.2, 0.3, 0.4],
        'detector_class_name': None,
        'detector_confidence': None,
    }
    session = _Rows(row)
    wanted = [uuid.UUID(int=4).hex, uuid.UUID(int=8).hex]
    got = await crop_sources(session, PROJECT, wanted)  # type: ignore[arg-type]
    assert list(got) == [uuid.UUID(int=4).hex]
    assert len(session.sql) == 1
    assert session.params[0]['ids'] == [uuid.UUID(int=4), uuid.UUID(int=8)]
    assert await crop_sources(session, PROJECT, []) == {}  # type: ignore[arg-type]
    assert len(session.sql) == 1
