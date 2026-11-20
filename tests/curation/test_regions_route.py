"""``GET /regions`` over a scripted record read (15b section 9): the route's own work (parameters,
errors, the wire row) without a database. What the statements return is the database tests'
(``tests/db/test_region_row_pages.py``); their text is ``tests/storage/test_box_row_statements.py``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest

from curation.crops_route_fakes import BASE, record
from curation.paging_fakes import PagingOpenSearch, crops_client
from src.db.repos.item_records import BoxRecord
from src.domain.list_totals import Total
from src.domain.region_text import box_text_query
from src.services.curation.list_cursor import CursorError
from src.services.curation.region_box_page import BoxQuery, RegionRowPage
from src.services.curation.training_candidates import CandidateMode, candidate_mode
from src.services.curation.wire import (
    ITEM_WIRE_KEYS,
    REGION_ROW_EXTRA_KEYS,
    SERVER_PATH_KEYS,
    TRAINING_CANDIDATE_EXTRA_KEYS,
)


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures('reference_region_profile')


def _box(box_id: str, state: str = 'accepted', **over: Any) -> BoxRecord:
    base: dict[str, Any] = dict.fromkeys(BoxRecord.__dataclass_fields__)
    base |= {
        'box_id': box_id, 'bbox': [0.1, 0.1, 0.2, 0.3], 'state': state, 'ordinal': 1,
        'texts': (), 'text': None,
    }  # fmt: skip
    return BoxRecord(**(base | over))


@dataclass
class _Script:
    """What the record read answers, and what the route asked of it."""

    page: RegionRowPage = field(
        default_factory=lambda: RegionRowPage({}, [], None, Total.exact(0), Total.exact(0))
    )
    calls: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> _Script:
    from src.routers.curation import regions

    scripted = _Script()

    async def region_row_page(
        _session: Any, _project: Any, f: Any, box: BoxQuery, profile: Any, **kw: Any
    ) -> RegionRowPage:
        scripted.calls.append({'filter': f, 'box': box, **kw})
        if (
            box.text
        ):  # the fold is the real one: a short fragment is refused the way the service does
            box_text_query(
                box.text,
                box.text_match or 'fragment',
                profile.text_confusables,
                profile.text_charset,
            )
        if kw['cursor'] == 'foreign':
            raise CursorError('another sort')
        return scripted.page

    async def candidate_page(
        _session: Any, _project: Any, mode: str, profile: Any, **kw: Any
    ) -> tuple[CandidateMode, RegionRowPage]:
        scripted.calls.append({'mode': mode, **kw})
        spec = candidate_mode(mode, profile)  # the real mode table: an unknown mode is refused
        if kw['cursor'] == 'foreign':
            raise CursorError('another sort')
        return spec, scripted.page

    monkeypatch.setattr(regions, 'region_row_page', region_row_page)
    monkeypatch.setattr(regions, 'candidate_page', candidate_page)
    monkeypatch.setattr(regions, 'current_project_id', lambda: uuid.UUID(int=77))
    return scripted


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, script: _Script) -> TestClient:
    from src.core.db_session import get_db

    client = crops_client(PagingOpenSearch({}), monkeypatch)

    async def no_session() -> Any:
        yield object()

    client.app.dependency_overrides[get_db] = no_session
    return client


def _page(rows: list[tuple[int, str | None]], boxes: dict[int, list[BoxRecord]]) -> RegionRowPage:
    records = {
        k: record(k, region_count=len(boxes.get(k, []))) for k in dict.fromkeys(k for k, _ in rows)
    }
    for key, owned in boxes.items():
        records[key] = _with_boxes(records[key], owned)
    keys = len(records)
    return RegionRowPage(records, rows, None, Total.exact(keys), Total.exact(len(rows)))


def _with_boxes(rec: Any, boxes: list[BoxRecord]) -> Any:
    from dataclasses import replace

    return replace(rec, boxes=tuple(boxes))


def test_a_row_carries_the_full_item_with_its_box_list(client: TestClient, script: _Script) -> None:
    script.page = _page([(1, 'b2')], {1: [_box('b1'), _box('b2')]})

    body = client.get(f'{BASE}/regions').json()

    [row] = body['items']
    assert row['region_box_id'] == 'b2'
    assert [b['box_id'] for b in row['region_boxes']] == ['b1', 'b2']
    assert row['region_count'] == 2


def test_a_served_row_has_the_item_keys_and_the_row_keys_and_no_history_or_vector_key(
    client: TestClient, script: _Script
) -> None:
    script.page = _page([(1, 'b1')], {1: [_box('b1')]})

    [row] = client.get(f'{BASE}/regions').json()['items']

    assert set(row) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS | REGION_ROW_EXTRA_KEYS
    assert 'class_id_history' not in row
    assert not [k for k in row if k.startswith(('vec_', 'boxvec_')) or k == 'pe_embedding']


def test_each_matching_box_is_its_own_row_and_the_totals_pass_through(
    client: TestClient, script: _Script
) -> None:
    script.page = _page(
        [(2, 'b1'), (2, 'b2'), (1, 'b1')], {2: [_box('b1'), _box('b2')], 1: [_box('b1')]}
    )

    body = client.get(f'{BASE}/regions', params={'limit': 50}).json()

    rows = [(r['crop_id'], r['region_box_id']) for r in body['items']]
    two, one = (script.page.records[k].crop_id.hex for k in (2, 1))
    assert rows == [(two, 'b1'), (two, 'b2'), (one, 'b1')]
    assert (body['total'], body['total_rows'], body['limit']) == (2, 3, 50)
    assert body['next_cursor'] is None
    assert 'rows_truncated' not in body  # the record returns every matching box of a page item
    assert (body['total_capped'], body['total_unknown']) == (False, False)
    assert (body['total_rows_capped'], body['total_rows_unknown']) == (False, False)


def test_a_capped_or_unfinished_count_is_served_as_such_never_as_a_number(
    client: TestClient, script: _Script
) -> None:
    script.page = RegionRowPage({}, [], None, Total.of_count(10_001, 10_000), Total.not_counted())

    body = client.get(f'{BASE}/regions').json()

    assert (body['total'], body['total_capped'], body['total_unknown']) == (10_000, True, False)
    assert (body['total_rows_capped'], body['total_rows_unknown']) == (False, True)


def test_an_item_level_row_has_a_null_box_id(client: TestClient, script: _Script) -> None:
    script.page = _page([(1, None)], {1: [_box('b1', 'rejected')]})

    body = client.get(f'{BASE}/regions', params={'status': 'verify_rejected'}).json()

    assert [r['region_box_id'] for r in body['items']] == [None]
    assert script.calls[-1]['status'] == 'verify_rejected'


def test_the_box_filters_reach_the_read_as_one_box_query(
    client: TestClient, script: _Script
) -> None:
    resp = client.get(
        f'{BASE}/regions',
        params={
            'box_state': 'rejected', 'detector': 'det_a', 'min_score': 0.8, 'max_score': 0.95,
            'text': 'AB-12', 'text_match': 'exact', 'verified': 'true', 'include_test': 'true',
            'limit': 7,
        },
    )  # fmt: skip

    assert resp.status_code == 200, resp.text
    call = script.calls[-1]
    assert call['box'] == BoxQuery('rejected', 'det_a', 0.8, 0.95, 'AB-12', 'exact')
    assert (call['verified'], call['include_test'], call['limit']) == (True, True, 7)


def test_the_item_filter_cluster_is_not_the_box_cluster(
    client: TestClient, script: _Script
) -> None:
    client.get(f'{BASE}/regions')

    assert script.calls[-1]['filter'].cluster_uids == []


def test_a_cursor_of_another_sort_is_refused(client: TestClient) -> None:
    resp = client.get(f'{BASE}/regions', params={'cursor': 'foreign'})

    assert resp.status_code == 400, resp.text
    assert resp.json()['detail']['error'] == 'cursor_invalid'


def test_an_unknown_box_state_is_400(client: TestClient) -> None:
    assert client.get(f'{BASE}/regions', params={'box_state': 'bogus'}).status_code == 400


def test_an_unknown_status_is_400(client: TestClient) -> None:
    assert client.get(f'{BASE}/regions', params={'status': 'bogus'}).status_code == 400


def test_a_box_cluster_filter_is_refused_until_the_clusters_family_moves(
    client: TestClient, script: _Script
) -> None:
    resp = client.get(
        f'{BASE}/regions', params={'cluster_uid': '00000000-0000-0000-0000-000000000007'}
    )

    assert resp.status_code == 400, resp.text
    assert 'not available yet' in resp.json()['detail']
    assert script.calls == []


@pytest.mark.parametrize('query', ['ab', 'a-b', ' x '])
def test_a_fragment_under_three_characters_answers_text_too_short(
    client: TestClient, query: str
) -> None:
    resp = client.get(f'{BASE}/regions', params={'text': query, 'text_match': 'fragment'})

    assert resp.status_code == 400, resp.text
    assert resp.json()['detail']['error'] == 'text_too_short'


def test_a_text_without_a_match_mode_is_a_fragment(client: TestClient, script: _Script) -> None:
    resp = client.get(f'{BASE}/regions', params={'text': 'ab'})

    assert resp.status_code == 400, resp.text
    assert resp.json()['detail']['error'] == 'text_too_short'
    assert script.calls[-1]['box'].text_match is None


def test_a_box_mode_serves_a_row_per_box_with_its_reason(
    client: TestClient, script: _Script
) -> None:
    script.page = _page([(1, 'b1'), (1, 'b2')], {1: [_box('b1'), _box('b2'), _box('b3')]})

    body = client.get(
        f'{BASE}/regions/training_candidates', params={'mode': 'detector_blind_spots'}
    ).json()

    crop = script.page.records[1].crop_id.hex
    assert [(r['crop_id'], r['region_box_id']) for r in body['items']] == [
        (crop, 'b1'),
        (crop, 'b2'),
    ]
    assert (body['total'], body['total_rows']) == (1, 2)
    assert body['mode'] == 'detector_blind_spots'
    assert body['selection_reason']
    assert {r['selection_reason'] for r in body['items']} == {body['selection_reason']}
    for row in body['items']:
        assert set(row) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS | TRAINING_CANDIDATE_EXTRA_KEYS
        assert 'classifier_raw_confidence' not in row


def test_an_item_mode_serves_one_item_row(client: TestClient, script: _Script) -> None:
    script.page = _page([(1, None)], {1: [_box('b1'), _box('b2')]})

    body = client.get(
        f'{BASE}/regions/training_candidates', params={'mode': 'human_corrected', 'class_id': 5}
    ).json()

    assert [r['region_box_id'] for r in body['items']] == [None]
    assert body['total'] == body['total_rows'] == 1
    assert script.calls[-1]['f'].class_id == 5


def test_a_false_positive_mode_lists_the_false_positive_box(
    client: TestClient, script: _Script
) -> None:
    script.page = _page([(1, 'b2')], {1: [_box('b1'), _box('b2', 'false_positive')]})

    body = client.get(f'{BASE}/regions/training_candidates', params={'mode': 'false_positives'})

    assert [r['region_box_id'] for r in body.json()['items']] == ['b2']


def test_an_unknown_mode_is_400_and_names_the_modes(client: TestClient) -> None:
    resp = client.get(f'{BASE}/regions/training_candidates', params={'mode': 'not_a_mode'})

    assert resp.status_code == 400, resp.text
    assert 'detector_blind_spots' in resp.json()['detail']


def test_a_cursor_of_another_sort_is_refused_by_the_candidates(client: TestClient) -> None:
    resp = client.get(
        f'{BASE}/regions/training_candidates',
        params={'mode': 'human_corrected', 'cursor': 'foreign'},
    )

    assert resp.status_code == 400, resp.text
    assert resp.json()['detail']['error'] == 'cursor_invalid'
