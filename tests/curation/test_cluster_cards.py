"""``GET /clusters``: typed cards from the serving partition's rows, server-side sort and filter,
truncation, review counts and the filling answer."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
from pydantic import TypeAdapter

from curation._cluster_cards_helpers import (
    PARTITION,
    Record,
    card_row,
    cards_by_id,
    curation_client,
    list_cards,
    params,
    patch_record,
    uid,
)
from src.db.repos import cluster_card_reads as reads
from src.db.repos.sum_cluster_sql import CLUSTER_TABS
from src.schemas.curation.clusters import ClusterCard, ClusterListResponse
from src.services.curation import cluster_cards as cc, review_tab_clauses
from src.services.curation.cluster_cards import list_cluster_cards


def _card(cid: int, **over: Any) -> ClusterCard:
    base: dict[str, Any] = {
        'cluster_uid': str(uid(cid)),
        'size': 10,
        'validated_count': 0,
        'labelled_count': 10,
        'dominant_count': 10,
        'is_unlabeled': False,
        'representatives': [],
        'validation_state': 'none',
        'dominant_class_name': None,
        'label_agreement': None,
        'labelled_share': None,
        'updated_at': None,
        'detector_top_class': None,
        'detector_top_share': None,
        'detector_conf_mean': None,
        'review_counts': {},
        'needs_review_count': 0,
        'flags': [],
    }
    base.update(over)
    return base  # type: ignore[return-value]


def _fixture() -> list[ClusterCard]:
    return [
        _card(
            1,
            size=100,
            validated_count=100,
            validation_state='complete',
            label_agreement=0.95,
            detector_conf_mean=0.9,
            updated_at='2026-01-01T00:00:00.000Z',
            dominant_class_name='car',
            detector_top_class='car',
            detector_top_share=0.99,
        ),
        _card(
            2,
            size=50,
            validated_count=10,
            validation_state='partial',
            label_agreement=0.5,
            detector_conf_mean=0.3,
            needs_review_count=20,
            updated_at='2026-03-01T00:00:00.000Z',
            dominant_class_name='bus',
            detector_top_class='truck',
            detector_top_share=0.4,
            flags=['label_disagreement'],
        ),
        _card(
            3,
            size=50,
            needs_review_count=20,
            dominant_class_name=None,
            flags=['needs_review', 'unvalidated'],
        ),
        _card(
            4,
            size=10,
            validated_count=5,
            validation_state='partial',
            label_agreement=0.7,
            detector_conf_mean=0.6,
            needs_review_count=5,
            updated_at='2026-02-01T00:00:00.000Z',
            dominant_class_name='ant',
            detector_top_class='ant',
            detector_top_share=1.0,
            flags=['needs_review'],
        ),
    ]


def _ids(cards: list[ClusterCard]) -> list[int]:
    return [int(c['cluster_uid'][-12:]) for c in cards]


@pytest.mark.parametrize(
    ('sort', 'expected'),
    [
        ('needs_review_desc', [2, 3, 4, 1]),  # 2 and 3 tie: by cluster_uid
        ('size_desc', [1, 2, 3, 4]),
        ('size_asc', [4, 2, 3, 1]),
        ('label_agreement_asc', [2, 4, 1, 3]),  # unmeasured last
        ('detector_conf_asc', [2, 4, 1, 3]),
        ('unvalidated_desc', [3, 2, 4, 1]),  # size minus validated: 50, 40, 5, 0
        ('updated_desc', [2, 4, 1, 3]),
        ('dominant_class', [4, 2, 1, 3]),  # ant, bus, car, unnamed last
    ],
)
def test_each_sort_orders_the_fixture(sort: str, expected: list[int]) -> None:
    cards = _fixture()
    assert _ids(cc.sort_cards(cards, sort)) == expected
    # Input order never changes the result: ties break on cluster_uid.
    assert _ids(cc.sort_cards(list(reversed(cards)), sort)) == expected


def test_a_card_with_no_review_count_is_unknown_to_the_filter_and_sorts_last() -> None:
    """An uncounted queue is neither "to review" nor "nothing to review", and never ranks as 0."""
    cards = [*_fixture(), _card(5, needs_review_count=None)]
    assert 5 not in _ids(cc.filter_cards(cards, cc.ClusterListParams(needs_review=True)))
    assert 5 not in _ids(cc.filter_cards(cards, cc.ClusterListParams(needs_review=False)))
    assert _ids(cc.sort_cards(cards, 'needs_review_desc'))[-1] == 5


def test_every_served_sort_option_is_implemented() -> None:
    ids = [o[0] for o in cc.SORT_OPTIONS]
    assert len(set(ids)) == len(ids)
    for sort_id in ids:
        assert sorted(_ids(cc.sort_cards(_fixture(), sort_id))) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ('over', 'expected'),
    [
        ({'dominant_class': ('car', 'ant')}, [1, 4]),
        ({'dominant_class': ('Bus',)}, [2]),  # names normalise like the item filter
        ({'detector_class': ('truck',)}, [2]),
        ({'min_size': 50}, [1, 2, 3]),
        ({'max_size': 50}, [2, 3, 4]),
        ({'min_size': 20, 'max_size': 60}, [2, 3]),
        ({'validation_state': 'partial'}, [2, 4]),
        ({'validation_state': 'complete'}, [1]),
        ({'validation_state': 'none'}, [3]),
        ({'flags': ('needs_review',)}, [3, 4]),
        ({'flags': ('needs_review', 'label_disagreement')}, [2, 3, 4]),  # any of
        ({'needs_review': True}, [2, 3, 4]),
        ({'needs_review': False}, [1]),
    ],
)
def test_each_filter_removes_exactly_the_expected_cards(
    over: dict[str, Any], expected: list[int]
) -> None:
    got = cc.filter_cards(_fixture(), cc.ClusterListParams(**over))
    assert sorted(_ids(got)) == expected


# the card's numbers from the rows of the record


@pytest.mark.asyncio
async def test_the_dominant_class_is_the_top_labelled_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cards = await cards_by_id(monkeypatch, card_row(1, 10, [('van', 6), ('bus', 3)], labelled=9))
    card = cards[str(uid(1))]
    assert (card['dominant_class_name'], card['dominant_count']) == ('van', 6)
    assert card['label_agreement'] == pytest.approx(6 / 9)
    assert card['labelled_count'] == 9


@pytest.mark.asyncio
async def test_label_agreement_is_null_when_nothing_is_labelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = (await cards_by_id(monkeypatch, card_row(1, 4, [], labelled=0)))[str(uid(1))]
    assert card['label_agreement'] is None
    assert card['is_unlabeled'] is True
    assert card['dominant_class_name'] is None


@pytest.mark.asyncio
async def test_the_detector_share_is_its_top_class_among_members_with_a_detector_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = card_row(1, 12, detectors={'car': 6, 'truck': 2})
    card = (await cards_by_id(monkeypatch, row))[str(uid(1))]
    assert card['detector_top_class'] == 'car'
    assert card['detector_top_share'] == pytest.approx(6 / 8)


@pytest.mark.asyncio
async def test_a_cluster_without_detector_classes_has_none_not_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = (await cards_by_id(monkeypatch, card_row(1, 5)))[str(uid(1))]
    assert card['detector_top_class'] is None
    assert card['detector_top_share'] is None
    assert card['detector_conf_mean'] is None


@pytest.mark.asyncio
async def test_the_card_serves_the_mean_confidence_the_update_time_and_the_group_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    when = dt.datetime(2026, 5, 1, 12, tzinfo=dt.UTC)
    row = card_row(1, 10, conf=(0.5, 4), updated=when, dup_groups=3)
    card = (await cards_by_id(monkeypatch, row))[str(uid(1))]
    assert card['detector_conf_mean'] == pytest.approx(0.5)
    assert card['updated_at'] == when.isoformat()
    assert card['near_dup_group_count'] == 3


@pytest.mark.asyncio
async def test_a_class_names_the_card_else_the_detector_else_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cards = await cards_by_id(
        monkeypatch,
        card_row(1, 4, [('van', 4)], detectors={'car': 4}),
        card_row(2, 4, [], labelled=0, detectors={'car': 4}),
        card_row(3, 4, [], labelled=0),
    )
    assert cards[str(uid(1))]['display_name'] == 'van'
    assert cards[str(uid(1))]['display_name_kind'] == 'class'
    assert cards[str(uid(2))]['display_name'] == 'car'
    assert cards[str(uid(2))]['display_name_kind'] == 'detector'
    assert cards[str(uid(3))]['display_name_kind'] == 'none'


@pytest.mark.asyncio
async def test_an_uncounted_review_tab_is_left_out_never_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``all`` tab reads the probe results, so no cluster counts it: it is left out."""
    card = (
        await cards_by_id(monkeypatch, card_row(1, 5, review={'outliers': 2, 'mismatches': 0}))
    )[str(uid(1))]
    assert card['review_counts'] == {'outliers': 2, 'mismatches': 0}
    assert 'all' not in card['review_counts']


@pytest.mark.asyncio
async def test_the_interim_review_count_is_the_live_members_not_yet_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until owner question 14.3-1 is answered the chip counts ``n_live - validated_live``."""
    cards = await cards_by_id(
        monkeypatch,
        card_row(1, 5, validated=2),
        card_row(2, 4, validated=4),
    )
    assert cards[str(uid(1))]['needs_review_count'] == 3
    assert 'needs_review' in cards[str(uid(1))]['flags']
    assert cards[str(uid(2))]['needs_review_count'] == 0
    assert 'needs_review' not in cards[str(uid(2))]['flags']


@pytest.mark.asyncio
async def test_a_cluster_with_no_card_row_yet_counts_no_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = (await cards_by_id(monkeypatch, card_row(1, 5, review={})))[str(uid(1))]
    assert card['review_counts'] == {}


def test_the_counted_card_tabs_follow_the_order_the_fill_writes_review_n() -> None:
    """``review_n[i]`` is the tab ``CLUSTER_TABS[i]``: the card tabs are looked up by that position."""
    assert set(reads.CARD_TABS) <= set(reads.CLUSTER_REVIEW_TABS)
    assert set(reads.CARD_TABS) <= set(CLUSTER_TABS)
    assert 'all' not in reads.CARD_TABS  # reads the probe results: not counted per cluster
    assert set(reads.CLUSTER_REVIEW_TABS) <= set(review_tab_clauses.SIMPLE_TABS)
    assert reads.CLUSTER_REVIEW_TABS[0] == 'all'


# the list


@pytest.mark.asyncio
async def test_filters_and_sort_apply_before_representatives_paging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = Record(
        [
            card_row(1, 100, [('car', 100)]),
            card_row(2, 50, [('bus', 50)]),
            card_row(3, 10, [('car', 10)]),
        ]
    )
    patch_record(monkeypatch, record)
    resp = await list_cluster_cards(
        None,  # type: ignore[arg-type]
        params(per_cluster=2, dominant_class=('car',), sort='size_asc', limit=1, offset=1),
    )
    assert [c['size'] for c in resp['items']] == [10, 100]
    assert resp['total'] == 2
    # the second card of the filtered, sorted list is the only one that gets representatives
    assert record.calls['reps'] == [([uid(1)], 2)]
    assert resp['items'][0]['representatives'] == []
    assert len(resp['items'][1]['representatives']) == 1


@pytest.mark.asyncio
async def test_per_cluster_zero_reads_no_representatives(monkeypatch: pytest.MonkeyPatch) -> None:
    record = Record([card_row(1, 5)])
    patch_record(monkeypatch, record)
    await list_cluster_cards(None, params(per_cluster=0))  # type: ignore[arg-type]
    assert record.calls['reps'] == []


@pytest.mark.asyncio
async def test_truncated_when_the_read_hits_max_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [card_row(i, 10 - i) for i in range(1, 4)]
    assert (await list_cards(monkeypatch, rows, max_clusters=3))['truncated'] is True
    assert (await list_cards(monkeypatch, rows, max_clusters=4))['truncated'] is False


@pytest.mark.asyncio
async def test_truncation_reads_the_rows_not_the_filtered_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [card_row(1, 9, [('car', 9)]), card_row(2, 8, [('bus', 8)])]
    resp = await list_cards(monkeypatch, rows, max_clusters=2, dominant_class=('car',))
    assert resp['total'] == 1
    assert resp['truncated'] is True


@pytest.mark.asyncio
async def test_response_validates_and_serves_vocabularies(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = await list_cards(monkeypatch, [card_row(1, 5, detectors={'car': 5})], per_cluster=1)
    TypeAdapter(ClusterListResponse).validate_python(resp)
    assert resp['filling'] is False
    assert 'join_truncated' not in resp
    assert {o['id'] for o in resp['sort_options']} == {o[0] for o in cc.SORT_OPTIONS}
    assert resp['items'][0]['representatives'][0]['crop_id'] == uuid.UUID(int=1).hex


@pytest.mark.asyncio
async def test_an_item_filter_counts_the_cards_over_the_filtered_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.item_filter import ItemFilter

    record = Record([card_row(1, 3)])
    patch_record(monkeypatch, record)
    monkeypatch.setattr(cc, 'resolve_scope', _scope)
    await list_cluster_cards(None, params(item_filter=ItemFilter(min_blur_ratio=0.5)))  # type: ignore[arg-type]
    assert len(record.calls['filtered']) == 1
    assert record.calls['cards'] == []


async def _scope(*_a: Any, **_k: Any) -> Any:
    from src.db.queries.item_filter import FilterScope

    return FilterScope()


@pytest.mark.asyncio
async def test_no_item_filter_reads_the_card_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    record = Record([card_row(1, 3)])
    patch_record(monkeypatch, record)
    await list_cluster_cards(None, params())  # type: ignore[arg-type]
    assert len(record.calls['cards']) == 1
    assert record.calls['filtered'] == []


@pytest.mark.asyncio
async def test_a_filling_partition_answers_filling_and_reads_no_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The summaries of a partition still being filled are partial: no number is served for them."""
    record = Record([card_row(1, 3)], filling=True)
    patch_record(monkeypatch, record)
    resp = await list_cluster_cards(None, params(per_cluster=2))  # type: ignore[arg-type]
    assert resp['filling'] is True
    assert resp['items'] == []
    assert record.calls == {'cards': [], 'filtered': [], 'reps': []}


@pytest.mark.asyncio
async def test_no_serving_partition_is_empty_and_not_filling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_record(monkeypatch, Record([], serving=False))
    resp = await list_cluster_cards(None, params())  # type: ignore[arg-type]
    assert (resp['items'], resp['filling']) == ([], False)


def test_the_route_says_why_a_filling_list_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    client = curation_client(monkeypatch, Record([card_row(1, 3)], filling=True))
    body = client.get('/curation/projects/default/clusters', params={'per_cluster': 0}).json()
    assert body['filling'] is True
    assert body['empty_reason'] == 'filling'
    assert body['empty_message']


def test_the_route_serves_filtered_sorted_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    record = Record(
        [
            card_row(1, 100, [('car', 100)]),
            card_row(2, 50, [('bus', 50)]),
            card_row(3, 5, [('car', 5)]),
        ]
    )
    client = curation_client(monkeypatch, record)
    body = client.get(
        '/curation/projects/default/clusters',
        params={'per_cluster': 0, 'dominant_class': 'car', 'sort': 'size_asc'},
    ).json()
    assert [c['size'] for c in body['items']] == [5, 100]
    assert body['total'] == 2
    assert PARTITION  # the record answers one serving partition


def test_one_card_by_cluster_uid_and_a_malformed_uid_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = curation_client(monkeypatch, Record([card_row(1, 3), card_row(2, 4)]))
    got = client.get(f'/curation/projects/default/clusters/{uid(2)}', params={'per_cluster': 1})
    assert got.status_code == 200
    assert got.json()['size'] == 4
    assert client.get('/curation/projects/default/clusters/not-a-uid').status_code == 422


def test_a_cluster_the_partition_does_not_hold_is_404_and_a_filling_one_is_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = curation_client(monkeypatch, Record([card_row(1, 3)]))
    missing = client.get(f'/curation/projects/default/clusters/{uid(9)}')
    assert missing.status_code == 404
    assert missing.json()['detail']['error'] == 'cluster_not_found'
    client = curation_client(monkeypatch, Record([card_row(1, 3)], filling=True))
    filling = client.get(f'/curation/projects/default/clusters/{uid(1)}')
    assert filling.status_code == 409
    assert filling.json()['detail']['error'] == 'partition_filling'


@pytest.mark.asyncio
async def test_a_card_has_no_display_no_until_the_partition_names_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_record(monkeypatch, Record([]))

    async def numbers(_session: Any, _uids: Any) -> dict[str, int]:
        return {str(uid(1)): 7}

    monkeypatch.setattr(cc, 'display_numbers', numbers)
    named, unnamed = _card(1), _card(2)
    await cc.attach_display_nos(None, [named, unnamed])  # type: ignore[arg-type]
    assert (named['display_no'], unnamed['display_no']) == (7, None)


def test_the_route_serves_the_holdout_and_ignored_counts_the_record_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = Record([card_row(1, 5)])
    client = curation_client(monkeypatch, record)
    patch_record(monkeypatch, record, hidden={'test_holdout': 25, 'excluded': 4, 'capped': False})
    body = client.get('/curation/projects/default/clusters', params={'per_cluster': 0}).json()
    assert body['hidden'] == {'test_holdout': 25, 'excluded': 4, 'capped': False}
