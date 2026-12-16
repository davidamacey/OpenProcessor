"""`GET /table/columns` and `GET /table`: sorted, cell-exact, cursor-paged view-model rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.crops_route_fakes import Scripted, counts, record, scripted_client
from curation.photo_world import ScriptedImages, card, images_client, page
from src.domain.list_totals import Total
from src.services.curation import table_cells
from src.services.curation.crop_listing import CropPage
from src.services.curation.list_cursor import CursorError
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

BASE = '/curation/projects/default'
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


@pytest.fixture
def images_script() -> ScriptedImages:
    return ScriptedImages(page=page([card(i) for i in range(1, 4)], limit=50))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, images_script: ScriptedImages) -> TestClient:
    """The image rows over a scripted photo reader: the table's own work."""
    return images_client(monkeypatch, images_script)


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


CASES = [(column, d) for column in SORTABLE['images'] for d in ('asc', 'desc')]


@pytest.mark.parametrize(('column', 'direction'), CASES)
def test_every_sortable_image_column_asks_for_its_list_sort(
    client: TestClient, images_script: ScriptedImages, column: str, direction: str
) -> None:
    got = _table(client, rows='images', sort=f'{column}:{direction}', columns=column)
    field = table_cells.IMAGE_SORT_FIELD[column]
    assert got['sort_applied'] == f'{column}:{direction}'
    assert images_script.page_calls[-1].view.sort == f'{field}:{direction}'
    assert {o['id'] for o in got['sort_options']} >= {f'{column}:{direction}'}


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
    wires = {w['crop_id']: w for w in serialize_records(records, probe_floor=0.5)}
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
    assert 'join_truncated' not in got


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


def test_a_photo_predicate_on_the_detection_rows_reaches_the_reader(
    detections: TestClient, script: Scripted
) -> None:
    got = detections.get(f'{BASE}/table', params={'geo_bbox': '7,46,9,48'})
    assert got.status_code == 200
    assert script.page_calls[-1]['filter'].geo_bbox is not None


def test_image_cells_equal_the_image_wire(
    client: TestClient, images_script: ScriptedImages
) -> None:
    got = _table(client, rows='images', columns='file,items,labeled,unlabeled,indexed_at')
    cards = {c.image_id: c for c in images_script.page.items}
    assert len(got['items']) == len(cards)
    for row in got['items']:
        one = cards[row['image_id']]
        assert row['crop_id'] is None
        assert row['cells']['file']['value'] == one.file_name
        assert row['cells']['items']['value'] == one.counts.items
        assert row['cells']['unlabeled']['value'] == one.counts.unlabeled
        assert row['cells']['indexed_at']['value'] == one.indexed_at


def test_the_image_cursor_and_totals_pass_through(
    client: TestClient, images_script: ScriptedImages
) -> None:
    images_script.page = page([card(1)], next_cursor='n', total=10_000, total_capped=True)
    got = _table(client, rows='images', cursor='c', limit=5)
    assert (got['next_cursor'], got['total'], got['total_capped']) == ('n', 10_000, True)
    assert (images_script.page_calls[-1].cursor, images_script.page_calls[-1].limit) == ('c', 5)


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
