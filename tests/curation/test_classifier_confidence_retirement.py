"""Retire ``classifier_raw_confidence`` entirely.

It was never written anywhere in the live code path (only the seed/test
harness wrote it), so the ``primary_low_conf`` review tab, the
``/crops?classifier_conf_lt`` filter, and any sort on it were permanent
no-ops. This module asserts the field is gone from every surface it used
to touch, and that the replacement logic (the stored ``confidence``
field, gated by classifier class_source) is what's actually built.
"""

from __future__ import annotations

from src.domain.ingest_class_sources import (
    classifier_class_sources,
    unlabeled_proposal_class_sources,
)
from src.routers.curation._item_models import ItemDoc
from src.services.curation.crop_browse import CROP_SORT_FIELDS


# =============================================================================
# Fully gone
# =============================================================================


def test_field_removed_from_wire_keys() -> None:
    assert 'classifier_raw_confidence' not in ItemDoc.model_fields


def test_field_removed_from_crop_sort_fields() -> None:
    assert 'classifier_raw_confidence' not in CROP_SORT_FIELDS


def test_classifier_conf_lt_filter_uses_confidence_field() -> None:
    from src.db.queries.item_filter import FilterScope, item_filter_sql
    from src.domain.item_filter import ItemFilter

    sql = item_filter_sql(ItemFilter(classifier_conf_lt=0.5), FilterScope())
    assert 'classifier_raw_confidence' not in sql.where
    assert 's.class_confidence < ' in sql.where
    assert sorted(classifier_class_sources()) in sql.params.values()
    assert sorted(unlabeled_proposal_class_sources()) in sql.params.values()
    assert 0.5 in sql.params.values()
