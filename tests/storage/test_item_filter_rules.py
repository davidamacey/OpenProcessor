"""The rule each moved item-filter field asks of the record, offline: the clause text and the bound
values. The route tests of ``GET /crops`` hand a filter to a scripted service
(``tests/curation/crops_route_fakes.py``); what a field means is stated here and run against rows in
the database tests (``tests/db/test_item_reads.py``)."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.domain.item_filter import ItemFilter


def _sql(**fields: object):
    return item_filter_sql(ItemFilter(**fields), FilterScope())


def _only_value(sql) -> object:
    (value,) = sql.params.values()
    return value


def test_an_import_id_matches_the_items_that_name_the_import() -> None:
    wanted = uuid.uuid4()
    sql = _sql(import_id=str(wanted))
    assert sql.where == f's.import_ids @> ARRAY[CAST(:{next(iter(sql.params))} AS uuid)]'
    assert _only_value(sql) == wanted


def test_a_label_source_and_a_class_source_are_equalities_on_the_item() -> None:
    sql = _sql(label_source='import', class_source='open_vocab_proposal')
    assert 's.label_source = :' in sql.where
    assert 's.class_source = :' in sql.where
    assert sorted(sql.params.values(), key=str) == ['import', 'open_vocab_proposal']


@pytest.mark.parametrize(('wanted', 'negated'), [(True, False), (False, True)])
def test_proposed_by_import_is_a_detection_that_names_an_import_in_both_directions(
    wanted: bool, negated: bool
) -> None:
    where = _sql(proposed_by_import=wanted).where
    assert 'd.item_key = s.item_key AND d.import_id IS NOT NULL' in where
    assert "a.kind <> 'import'" in where  # an imported label's own box is not a proposal
    assert where.startswith('NOT EXISTS') is negated


def test_a_dataset_split_is_the_split_of_the_photos_provenance() -> None:
    sql = _sql(dataset_split='val')
    assert 'FROM photo_provenance pv WHERE pv.photo_key = s.photo_key' in sql.where
    assert 'pv.dataset_split = :' in sql.where
    assert _only_value(sql) == 'val'


@pytest.mark.parametrize(('wanted', 'negated'), [(True, False), (False, True)])
def test_on_negative_frame_is_a_negative_provenance_row_in_both_directions(
    wanted: bool, negated: bool
) -> None:
    where = _sql(on_negative_frame=wanted).where
    assert "pv.label_state = 'negative'" in where
    assert where.startswith('NOT EXISTS') is negated


def test_the_import_fields_combine_as_one_conjunction() -> None:
    wanted = uuid.uuid4()
    sql = _sql(import_id=str(wanted), proposed_by_import=True, dataset_split='train')
    assert 's.import_ids @> ARRAY[' in sql.where
    assert 'd.import_id IS NOT NULL' in sql.where
    assert 'pv.dataset_split' in sql.where
    assert wanted in sql.params.values()


@pytest.mark.parametrize(('wanted', 'clause'), [(True, 'IS NOT NULL'), (False, 'IS NULL')])
def test_review_dismissed_asks_for_the_dismissal_time(wanted: bool, clause: str) -> None:
    assert _sql(review_dismissed=wanted).where == f's.review_dismissed_at {clause}'


def test_an_audit_outcome_is_a_validated_sample_with_that_verdict() -> None:
    sql = _sql(audit_outcome=['agree', 'both_wrong'])
    assert sql.where.startswith('s.audit_sample AND s.class_validated AND s.audit_outcome = ANY(')
    assert _only_value(sql) == ['agree', 'both_wrong']


def test_a_rank_limit_is_a_comparison_on_the_items_rank() -> None:
    sql = _sql(max_rank=2)
    assert sql.where.startswith('s.rank <= :')
    assert _only_value(sql) == 2
