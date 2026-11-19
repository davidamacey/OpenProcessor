"""`GET /table/columns` and `GET /table`: sorted, cell-exact, cursor-paged view-model rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.crops_route_fakes import Scripted, counts, record, scripted_client
from curation.paging_fakes import AggregatingPagingOpenSearch, images_client
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.list_totals import Total
from src.services.curation import table_cells
from src.services.curation.crop_listing import CropPage
from src.services.curation.list_cursor import CursorError
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

CFG = base_curation_config()
IMAGES = index_name(CFG, IndexRole.IMAGES)
ITEMS = CFG.items_index
BASE = '/curation/projects/default'
N = 23

SORTABLE = {
    'detections': [c.id for c in table_cells.DETECTION_COLUMNS if c.sortable],
    'images': [c.id for c in table_cells.IMAGE_COLUMNS if c.sortable],
}
# The wire key each detection column shows (so a cell can be compared with `GET /crops`).
WIRE_KEY = {
    'thumbnail': 'thumbnail_url',
    'class': 'class_name',
    'detector_class': 'detector_class_name',
    'detector_confidence': 'detector_confidence',
    'label_source': 'label_source',
    'validated': 'class_validated',
    'area': 'crop_area_norm',
    'rank': 'crop_rank_in_image',
    'clarity': 'blur_lap_ratio',
    'updated_at': 'updated_at',
}


def _world() -> dict[str, dict[str, dict[str, Any]]]:
    images, items = {}, {}
    for i in range(N):
        images[f'img{i:03d}'] = {
            'image_id': f'img{i:03d}',
            'image_path': f'/data/{(i * 7) % N:03d}.jpg',
            'width': 640,
            'height': 480,
            'source': 'disk',
            # ties on purpose: the image_id tiebreak has to place equal values
            'indexed_at': f'2026-01-{(i % 5) + 1:02d}T00:00:00Z',
            # the fake sorts on the flat dotted key, the card reads the nested block
            'capture': {'taken_local': f'2025-06-{(i * 3) % 28 + 1:02d}T10:00:00'},
            'capture.taken_local': f'2025-06-{(i * 3) % 28 + 1:02d}T10:00:00',
        }
        item: dict[str, Any] = {
            'crop_id': f'c{i:03d}',
            'image_id': f'img{i:03d}',
            'image_path': f'/data/{i:03d}.jpg',
            'bbox_norm': [0.1, 0.1, 0.5, 0.5],
            'crop_area_norm': round(((i * 5) % N) / N, 3),
            'crop_rank_in_image': (i % 4) + 1,
            'detector_class_name': 'car' if i % 2 else 'bus',
            'detector_confidence': round(((i * 3) % N) / N, 3),
            'blur_lap_ratio': round(((i * 11) % N) / N, 3),
            'updated_at': f'2026-02-{(i % 9) + 1:02d}T00:00:00Z',
            'class_validated': bool(i % 3 == 0),
        }
        if i % 4:
            item['class_name'] = ['car', 'bus', 'van'][i % 3]
            item['label_source'] = 'human' if i % 3 == 0 else 'vlm'
        items[item['crop_id']] = item
    return {IMAGES: images, ITEMS: items}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The image rows (lane S1b-ii moves them) over the OpenSearch double; no database."""
    from src.core.db_session import get_db

    client = images_client(AggregatingPagingOpenSearch(_world()), monkeypatch)

    async def no_database() -> Any:
        yield None

    client.app.dependency_overrides[get_db] = no_database
    return client


@pytest.fixture
def script() -> Scripted:
    return Scripted()


@pytest.fixture
def detections(monkeypatch: pytest.MonkeyPatch, script: Scripted) -> TestClient:
    """The detection rows over a scripted record reader: the table's own work."""
    return scripted_client(monkeypatch, script)


def _table(client: TestClient, **params: Any) -> dict[str, Any]:
    r = client.get(f'{BASE}/table', params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _list_ids(client: TestClient, rows: str, sort: str) -> list[str]:
    if rows == 'detections':
        r = client.get(f'{BASE}/crops', params={'sort': sort, 'limit': 200})
        return [c['id'] for c in r.json()['crops']]
    r = client.get(f'{BASE}/images', params={'sort': sort, 'limit': 200})
    return [c['image_id'] for c in r.json()['items']]


def _row_id(rows: str, row: dict[str, Any]) -> str:
    return row['crop_id'] if rows == 'detections' else row['image_id']


CASES = [
    ('images', column, direction) for column in SORTABLE['images'] for direction in ('asc', 'desc')
]


@pytest.mark.parametrize(('rows', 'column', 'direction'), CASES)
def test_every_sortable_column_sorts_server_side(
    client: TestClient, rows: str, column: str, direction: str
) -> None:
    got = _table(client, rows=rows, sort=f'{column}:{direction}', columns=column, limit=200)
    assert got['sort_applied'] == f'{column}:{direction}'
    assert {o['id'] for o in got['sort_options']} >= {f'{column}:{direction}'}
    field = (
        table_cells.DETECTION_SORT_FIELD if rows == 'detections' else table_cells.IMAGE_SORT_FIELD
    )[column]
    served = [_row_id(rows, r) for r in got['items']]
    assert len(served) == N
    # The order is the list route's order for the same sort, not a re-sort of one page.
    assert served == _list_ids(client, rows, f'{field}:{direction}')
    values = [
        r['cells'][column]['value'] for r in got['items'] if r['cells'][column]['value'] is not None
    ]
    assert values == sorted(values, reverse=direction == 'desc'), column
    assert len(set(map(str, values))) > 1, f'{column} fixture has no spread to sort'


@pytest.mark.parametrize(
    ('column', 'direction'),
    [(c, d) for c in SORTABLE['detections'] for d in ('asc', 'desc')],
)
def test_every_sortable_detection_column_asks_for_its_list_sort(
    detections: TestClient, script: Scripted, column: str, direction: str
) -> None:
    got = detections.get(
        f'{BASE}/table', params={'sort': f'{column}:{direction}', 'columns': column}
    ).json()
    field = table_cells.DETECTION_SORT_FIELD[column]
    assert got['sort_applied'] == f'{column}:{direction}'
    assert script.page_calls[-1]['sort_id'] == f'{field}:{direction}'
    assert {o['id'] for o in got['sort_options']} >= {f'{column}:{direction}'}


def test_detection_cells_equal_the_item_wire(detections: TestClient, script: Scripted) -> None:
    records = [
        record(1, class_name='car', class_validated=True, label_source='human', area=0.25, rank=2),
        record(2, detector_class_name='bus', detector_confidence=0.9),
    ]
    script.page = CropPage(records, None, counts(Total.exact(2)))
    columns = [c.id for c in table_cells.DETECTION_COLUMNS]
    got = detections.get(f'{BASE}/table', params={'columns': ','.join(columns)}).json()
    assert [c['id'] for c in got['columns']] == columns
    wires = {w['crop_id']: w for w in serialize_records(records)}
    assert len(got['items']) == 2
    for row in got['items']:
        wire = wires[row['crop_id']]
        assert set(row['cells']) == set(columns)
        for column, key in WIRE_KEY.items():
            cell = row['cells'][column]
            expected = wire.get(key)
            assert cell['value'] == (expected if expected not in ('', None) else None), column
            assert isinstance(cell['text'], str)
        assert row['image_id'] == wire['image_id']
        assert row['thumbnail_url'] == wire['thumbnail_url']
    unlabeled = next(r for r in got['items'] if r['crop_id'] == f'{2:032x}')['cells']['class']
    assert (unlabeled['text'], unlabeled['tone']) == ('Unlabeled', 'unlabeled')
    confidence = next(r for r in got['items'] if r['crop_id'] == f'{2:032x}')['cells']
    assert confidence['detector_confidence']['text'].endswith('%')
    assert (got['total'], got['total_capped'], got['total_unknown']) == (2, False, False)
    assert got['join_truncated'] is False


def test_detection_rows_carry_the_cursor_and_the_capped_total(
    detections: TestClient, script: Scripted
) -> None:
    script.page = CropPage(
        [record(1)], 'next', counts(Total(10_000, capped=True), holdout=4, capped=True)
    )
    got = detections.get(f'{BASE}/table', params={'limit': 1, 'cursor': 'abc'}).json()
    assert got['next_cursor'] == 'next'
    assert (got['total'], got['total_capped']) == (10_000, True)
    assert got['hidden'] == {'test_holdout': 4, 'excluded': 0, 'capped': True}
    call = script.page_calls[-1]
    assert (call['cursor'], call['limit']) == ('abc', 1)
    assert (call['include_test'], call['include_excluded']) == (False, False)


def test_detection_rows_say_why_they_are_empty(detections: TestClient) -> None:
    plain = detections.get(f'{BASE}/table').json()
    assert (plain['items'], plain['empty_reason']) == ([], 'no_items')
    narrowed = detections.get(f'{BASE}/table', params={'class_name': 'nope'}).json()
    assert narrowed['empty_reason'] == 'no_match'
    assert narrowed['empty_message']


def test_the_item_filter_reaches_the_detection_reader(
    detections: TestClient, script: Scripted
) -> None:
    detections.get(f'{BASE}/table', params={'class_name': 'car', 'review_status': 'excluded'})
    call = script.page_calls[-1]
    assert call['filter'].class_names == ['car']
    assert call['include_excluded'] is True


def test_a_photo_predicate_on_the_detection_rows_waits_for_the_photos_filter(
    detections: TestClient,
) -> None:
    got = detections.get(f'{BASE}/table', params={'geo_bbox': '7,46,9,48'})
    assert got.status_code == 400
    assert 'photos filter has not moved' in got.json()['detail']


def test_image_cells_equal_the_image_wire(client: TestClient) -> None:
    got = _table(
        client, rows='images', columns='file,items,labeled,unlabeled,indexed_at', limit=200
    )
    cards = {
        c['image_id']: c
        for c in client.get(f'{BASE}/images', params={'limit': 200}).json()['items']
    }
    assert len(got['items']) == N
    for row in got['items']:
        card = cards[row['image_id']]
        assert row['crop_id'] is None
        assert row['cells']['file']['value'] == card['file_name']
        assert row['cells']['items']['value'] == card['counts']['items']
        assert row['cells']['unlabeled']['value'] == card['counts']['unlabeled']
        assert row['cells']['indexed_at']['value'] == card['indexed_at']


@pytest.mark.parametrize('rows', ['images'])
def test_cursor_walks_without_repeats(client: TestClient, rows: str) -> None:
    everything = [_row_id(rows, r) for r in _table(client, rows=rows, limit=200)['items']]
    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        params: dict[str, Any] = {'rows': rows, 'limit': 5}
        if cursor:
            params['cursor'] = cursor
        page = _table(client, **params)
        assert page['total'] == N
        assert page['limit'] == 5
        seen += [_row_id(rows, r) for r in page['items']]
        pages += 1
        cursor = page['next_cursor']
        if cursor is None:
            break
        assert pages <= N
    assert seen == everything
    assert len(set(seen)) == N
    assert pages == 5


def test_a_cursor_of_another_sort_is_refused(detections: TestClient, script: Scripted) -> None:
    script.page = CursorError('cursor belongs to a different sort')
    r = detections.get(f'{BASE}/table', params={'sort': 'area:asc', 'cursor': 'x'})
    assert r.status_code == 400
    assert r.json()['detail']['error'] == 'cursor_invalid'


def test_unknown_column_is_refused(client: TestClient) -> None:
    r = client.get(f'{BASE}/table', params={'columns': 'class,nope'})
    assert r.status_code == 422
    assert r.json()['detail']['error'] == 'unknown_column'
    assert 'nope' in r.json()['detail']['message']
    wrong_rows = client.get(f'{BASE}/table', params={'rows': 'images', 'columns': 'class'})
    assert wrong_rows.status_code == 422


def test_an_unsortable_column_is_refused(client: TestClient) -> None:
    r = client.get(f'{BASE}/table', params={'sort': 'cluster:asc'})
    assert r.status_code == 400


def test_columns_route_serves_the_set_and_the_default(client: TestClient) -> None:
    got = client.get(f'{BASE}/table/columns').json()
    assert got['rows'] == 'detections'
    ids = [c['id'] for c in got['columns']]
    assert set(got['default']) <= set(ids)
    assert {c['id'] for c in got['columns'] if c['sortable']} == set(SORTABLE['detections'])
    images = client.get(f'{BASE}/table/columns', params={'rows': 'images'}).json()
    assert {c['id'] for c in images['columns'] if c['sortable']} == set(SORTABLE['images'])
