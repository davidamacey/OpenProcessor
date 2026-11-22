"""The detector filters of the shared item filter (``detector_class_name``,
``detector_conf_min`` / ``detector_conf_max``, ``review_tab``) and the
``detector_confidence`` sort of ``GET /crops``."""

from __future__ import annotations

from typing import Any

import pytest

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos.item_reads import object_sort
from src.domain.item_filter import ItemFilter


URL = '/curation/projects/default'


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
