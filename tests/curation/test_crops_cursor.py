"""`GET /crops` sorts and cursors: the served options, the refusal of a foreign cursor, the empty
states and the totals envelope. The order the rows come in is the database tests' (the keyset form
of every sort: `tests/curation/test_list_cursor.py`, `tests/db/test_item_reads.py`)."""

from __future__ import annotations

import uuid

import pytest

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from src.db.queries.item_filter import FilterNotMovedError
from src.domain.list_totals import Total
from src.services.curation.crop_browse import CROP_SORT_FIELDS, CROP_SORT_LABELS
from src.services.curation.crop_listing import CropPage
from src.services.curation.list_cursor import CursorError


def test_every_sort_field_labels_both_directions() -> None:
    assert set(CROP_SORT_LABELS) == set(CROP_SORT_FIELDS)
    for labels in CROP_SORT_LABELS.values():
        assert set(labels) == {'asc', 'desc'}
        assert all(labels.values())


def test_sort_options_are_served_with_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    body = client.get(f'{BASE}/crops').json()
    assert body['sort_applied'] == 'updated_at:desc'
    options = {o['id']: o['label'] for o in body['sort_options']}
    assert len(options) == 2 * len(CROP_SORT_FIELDS)
    assert options['detector_confidence:asc'] == 'Detector confidence (low first)'
    assert {'class_name:asc', 'detector_class_name:desc', 'validated:desc'} <= set(options)
    explicit = client.get(f'{BASE}/crops', params={'sort': 'confidence'}).json()
    assert explicit['sort_applied'] == 'confidence:desc'
    assert script.page_calls[-1]['sort_id'] == 'confidence:desc'


def test_a_page_serves_its_records_totals_hidden_counts_and_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = CropPage(
        [record(2, class_name='car'), record(1)],
        'next-cursor',
        counts(Total(10_000, capped=True), holdout=3, excluded=1, capped=True),
    )
    client = scripted_client(monkeypatch, Scripted(page=page))
    body = client.get(f'{BASE}/crops', params={'limit': 2}).json()
    assert [c['class_name'] for c in body['crops']] == ['car', '']
    assert (body['total'], body['total_capped'], body['total_unknown']) == (10_000, True, False)
    assert body['next_cursor'] == 'next-cursor'
    assert body['hidden'] == {'test_holdout': 3, 'excluded': 1, 'capped': True}
    assert 'join_truncated' not in body
    assert all('image_path' not in c and 'source_image_path' not in c for c in body['crops'])


def test_core_first_pages_one_clusters_members_by_the_cluster_fit_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut-line order is the record's ``cluster_score:desc`` page of the one named cluster:
    a cursor like any sort, no pool ranked outside the page statement."""
    uid = uuid.uuid4()
    page = CropPage([record(1)], 'more', counts(Total.exact(4221)))
    script = Scripted(page=page)
    client = scripted_client(monkeypatch, script)
    body = client.get(
        f'{BASE}/crops', params={'cluster_uid': str(uid), 'order': 'core_first', 'limit': 60}
    ).json()
    call = script.page_calls[-1]
    assert call['sort_id'] == 'cluster_score:desc'
    assert call['filter'].cluster_uids == [uid]
    assert (body['sort_applied'], body['method']) == ('core_first', 'core_first')
    assert (body['total'], body['n_pool'], body['n_unembedded']) == (4221, 4221, 0)
    assert body['next_cursor'] == 'more'


def test_an_unknown_total_is_served_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    page = CropPage([record(1)], None, counts(Total.not_counted()))
    body = scripted_client(monkeypatch, Scripted(page=page)).get(f'{BASE}/crops').json()
    assert (body['total_unknown'], body['total_capped']) == (True, False)


def test_the_filter_and_visibility_reach_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    client.get(
        f'{BASE}/crops',
        params={
            'class_name': 'car',
            'include_test': 'true',
            'review_status': 'excluded',
            'limit': 7,
        },
    )
    call = script.page_calls[-1]
    assert call['filter'].class_names == ['car']
    assert (call['include_test'], call['include_excluded'], call['limit']) == (True, True, 7)
    assert call['cursor'] is None
    client.get(f'{BASE}/crops')
    plain = script.page_calls[-1]
    assert (plain['include_test'], plain['include_excluded']) == (False, False)


def test_cursor_of_another_sort_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted(page=CursorError('cursor belongs to a different sort'))
    client = scripted_client(monkeypatch, script)
    r = client.get(f'{BASE}/crops', params={'sort': 'confidence:desc', 'cursor': 'x'})
    assert r.status_code == 400
    assert r.json()['detail']['error'] == 'cursor_invalid'
    assert script.page_calls[-1]['cursor'] == 'x'


@pytest.mark.parametrize(
    'refusal',
    [
        FilterNotMovedError('photos', ('source',)),
    ],
)
def test_a_family_that_has_not_moved_is_a_400_with_its_sentence(
    monkeypatch: pytest.MonkeyPatch, refusal: Exception
) -> None:
    client = scripted_client(monkeypatch, Scripted(page=refusal))
    r = client.get(f'{BASE}/crops')
    assert r.status_code == 400
    assert r.json()['detail'] == str(refusal)


def _reads_box_text(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    from src.routers.curation import _crop_params

    async def key(_session: object, _project: object, _ref: str) -> str:
        if isinstance(outcome, Exception):
            raise outcome
        return str(outcome)

    async def allowed(_session: object, _project: object) -> None:
        return None

    monkeypatch.setattr(_crop_params, 'same_text_key', key)
    monkeypatch.setattr(
        _crop_params, 'require_search_allowed', allowed
    )  # tests/curation/test_identity_text_crops_gate.py
    monkeypatch.setattr(_crop_params, 'current_project_id', uuid.uuid4)


def test_same_text_as_is_read_into_an_exact_region_text(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    _reads_box_text(monkeypatch, 'KLM4821')
    scripted_client(monkeypatch, script).get(
        f'{BASE}/crops', params={'same_text_as': f'{"a" * 32}:b1'}
    )
    flt = script.page_calls[-1]['filter']
    assert (flt.region_text, flt.region_text_match) == ('KLM4821', 'exact')


@pytest.mark.parametrize(
    ('outcome', 'status'),
    [(ValueError('same_text_as must be <item_id>:<box_id>'), 400), (LookupError('no text'), 404)],
)
def test_a_bad_or_missing_same_text_ref_is_refused(
    monkeypatch: pytest.MonkeyPatch, outcome: Exception, status: int
) -> None:
    _reads_box_text(monkeypatch, outcome)
    r = scripted_client(monkeypatch, Scripted()).get(
        f'{BASE}/crops', params={'same_text_as': 'nope'}
    )
    assert r.status_code == status
    assert str(outcome) in r.json()['detail']


def test_same_text_as_and_region_text_are_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    r = scripted_client(monkeypatch, Scripted()).get(
        f'{BASE}/crops', params={'same_text_as': 'a:b', 'region_text': 'KLM4821'}
    )
    assert r.status_code == 400
    assert 'exclusive' in r.json()['detail']


def test_a_malformed_value_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted(page=ValueError('unknown sort field'))
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops', params={'sort': 'nope'})
    assert r.status_code == 400


def test_an_empty_list_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    client = scripted_client(monkeypatch, Scripted())
    plain = client.get(f'{BASE}/crops').json()
    assert (plain['empty_reason'], plain['next_cursor']) == ('no_items', None)
    assert plain['empty_message']
    narrowed = client.get(f'{BASE}/crops', params={'class_name': 'nothing'}).json()
    assert narrowed['empty_reason'] == 'no_match'


def test_ids_are_read_by_set_in_the_order_asked_and_a_bad_id_is_a_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted(by_ids=[record(2), record(1)])
    client = scripted_client(monkeypatch, script)
    wanted = [f'{n:032x}' for n in (2, 1)]
    body = client.get(f'{BASE}/crops', params={'ids': ','.join(wanted)}).json()
    assert [c['id'] for c in body['crops']] == wanted
    assert body['sort_applied'] == 'ids'
    assert len(script.record_ids[-1]) == 2
    assert client.get(f'{BASE}/crops', params={'ids': 'not-an-id'}).status_code == 400
    too_many = ','.join(f'{n:032x}' for n in range(501))
    assert client.get(f'{BASE}/crops', params={'ids': too_many}).status_code == 400


def test_one_crop_is_read_by_its_id_with_the_outlines_and_the_whole_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted(by_ids=[record(5, class_name='car')])
    client = scripted_client(monkeypatch, script)
    body = client.get(f'{BASE}/crops/{5:032x}').json()
    assert body['crop_id'] == f'{5:032x}'
    assert body['class_name'] == 'car'
    assert 'image_path' not in body
    assert script.record_masks == [True]


def test_an_unknown_crop_is_a_404_and_a_malformed_id_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    client = scripted_client(monkeypatch, Scripted())
    assert client.get(f'{BASE}/crops/{5:032x}').status_code == 404
    assert client.get(f'{BASE}/crops/crop-1').status_code == 400
