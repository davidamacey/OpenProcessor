"""The detector filters of the shared item filter (``detector_class_name``,
``detector_conf_min`` / ``detector_conf_max``, ``review_tab``) and the
``detector_confidence`` sort of ``GET /crops``."""

from __future__ import annotations

from typing import Any

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from curation.crops_route_fakes import Scripted, assert_not_moved, refusing_client, scripted_client
from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos.item_reads import object_sort
from src.domain.item_filter import ItemFilter
from src.services.curation import review_queries, review_tab_clauses
from src.services.curation.item_filter import item_filter_clauses


URL = '/curation/projects/default'


def test_detector_class_names_match_the_stored_spellings() -> None:
    (clause,) = item_filter_clauses(
        ItemFilter(detector_class_names=['Traffic Light', 'car']), embedding=DEFAULT_WRITE_FIELDS
    )
    terms = {
        (field, spec['value'])
        for c in clause['bool']['should']
        for field, spec in c['term'].items()
    }
    assert {f for f, _ in terms} == {'detector_class_name'}
    assert {v for _, v in terms} >= {'traffic_light', 'traffic light', 'traffic-light', 'car'}


def test_detector_confidence_band_is_inclusive_below_and_exclusive_above() -> None:
    (clause,) = item_filter_clauses(
        ItemFilter(detector_conf_min=0.2, detector_conf_max=0.3), embedding=DEFAULT_WRITE_FIELDS
    )
    assert clause == {'range': {'detector_confidence': {'gte': 0.2, 'lt': 0.3}}}
    (low,) = item_filter_clauses(ItemFilter(detector_conf_min=0.9), embedding=DEFAULT_WRITE_FIELDS)
    assert low == {'range': {'detector_confidence': {'gte': 0.9}}}


@pytest.mark.parametrize(('lo', 'hi'), [(0.5, 0.5), (0.6, 0.5)])
def test_an_empty_detector_band_is_refused(lo: float, hi: float) -> None:
    with pytest.raises(ValueError, match='detector_conf_min'):
        item_filter_clauses(
            ItemFilter(detector_conf_min=lo, detector_conf_max=hi), embedding=DEFAULT_WRITE_FIELDS
        )


def test_review_tab_is_the_review_queues_own_clause() -> None:
    (clause,) = item_filter_clauses(
        ItemFilter(review_tab='outliers'), embedding=DEFAULT_WRITE_FIELDS
    )
    must, must_not, _reason = review_queries.build_tab_query(
        'outliers', vector_field='pe_embedding', include_test=False, text=None, max_rank=None
    )
    assert clause == {'bool': {'must': must, 'must_not': must_not}}


@pytest.mark.parametrize('tab', ['regions', 'nonsense'])
def test_review_tab_must_be_a_simple_tab(tab: str) -> None:
    with pytest.raises(ValueError, match='review_tab'):
        item_filter_clauses(ItemFilter(review_tab=tab), embedding=DEFAULT_WRITE_FIELDS)
    assert 'outliers' in review_tab_clauses.SIMPLE_TABS


# --- the object list: the route hands the filter to the record reader ------------------------


def _where(**fields: Any) -> str:
    return item_filter_sql(ItemFilter(**fields), FilterScope()).where


def test_the_detector_class_matches_the_stored_spellings_on_the_record() -> None:
    sql = item_filter_sql(ItemFilter(detector_class_names=['Traffic Light']), FilterScope())
    assert 'lower(s.detector_class_name) = ANY(' in sql.where
    assert ['traffic light', 'traffic-light', 'traffic_light'] in sql.params.values()


def test_the_detector_band_is_inclusive_below_and_exclusive_above_on_the_record() -> None:
    where = _where(detector_conf_min=0.5, detector_conf_max=0.8)
    assert 's.detector_confidence >= ' in where
    assert 's.detector_confidence < ' in where


def test_the_route_passes_the_detector_filters_and_sort_on(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    client.get(
        f'{URL}/crops',
        params={
            'detector_class_name': ['bus', 'Traffic Light'],
            'detector_conf_min': 0.5,
            'detector_conf_max': 0.8,
            'sort': 'detector_confidence:asc',
        },
    )
    call = script.page_calls[-1]
    assert call['filter'].detector_class_names == ['bus', 'Traffic Light']
    assert (call['filter'].detector_conf_min, call['filter'].detector_conf_max) == (0.5, 0.8)
    assert call['sort_id'] == 'detector_confidence:asc'


@pytest.mark.parametrize('direction', ['asc', 'desc'])
def test_the_detector_confidence_sort_puts_missing_values_last_and_ties_on_the_key(
    direction: str,
) -> None:
    """Ties break on the item key against the key's direction: the order of
    ``ix_item_state_detector_confidence`` (``detector_confidence DESC, item_key``)."""
    spec = object_sort(f'detector_confidence:{direction}').spec
    against = 'asc' if direction == 'desc' else 'desc'
    assert [(k.expr, k.direction, k.nullable) for k in spec.keys] == [
        ('s.detector_confidence', direction, True),
        ('s.item_key', against, False),
    ]


def test_a_review_tab_filter_on_the_object_list_waits_for_the_probe_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the tab reads the probe results, which lane S7b moves
    assert_not_moved(
        refusing_client(monkeypatch), 'probe', 'review_tab', review_tab='disagreements'
    )
