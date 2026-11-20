"""The review-tab table: which tabs are counted, and that both readings of it agree (15b section 6.2)."""

from __future__ import annotations

from typing import Any

import pytest

from src.db.models.item_state import ItemStateRow
from src.domain import review_tabs, tallies
from src.services.curation import review_tab_clauses


def row(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {c.name: None for c in ItemStateRow.__table__.columns}
    base.update(
        excluded=False, holdout=False, class_validated=False, region_validated=False,
        region_count=0, region_rejected_count=0, needs_new_class=False, audit_sample=False,
        vlm_class_empty=False, combine_conflict=False,
    )  # fmt: skip
    return {**base, **over}


def test_every_tab_the_old_clause_builders_know_is_in_the_table() -> None:
    assert set(review_tab_clauses.SIMPLE_TABS) | {'regions'} == set(review_tabs.TABS)


@pytest.mark.parametrize('tab', ['model_disagreements', 'uncertainty', 'all', 'disagreements'])
def test_a_tab_that_reads_a_result_table_is_not_counted(tab: str) -> None:
    assert not review_tabs.counted(tab)
    assert 'result' in review_tabs.reads_of(tab)
    assert tab not in review_tabs.TALLIED_TABS


@pytest.mark.parametrize('tab', ['detector_disagreements', 'disagreements', 'model_disagreements'])
def test_a_tab_that_compares_with_the_class_name_reads_the_registry_so_it_is_not_counted(
    tab: str,
) -> None:
    assert 'registry' in review_tabs.reads_of(tab)
    assert not review_tabs.counted(tab)


@pytest.mark.parametrize('tab', ['primary_low_conf', 'classifier_blind_spots'])
def test_a_tab_named_by_the_deployments_class_sources_is_not_counted(tab: str) -> None:
    assert review_tabs.reads_of(tab) & {'classifier_sources', 'proposal_sources'}
    assert not review_tabs.counted(tab)


def test_the_membership_score_is_a_counted_read_but_not_one_state_row_can_answer() -> None:
    assert review_tabs.counted('outliers')
    assert 'outliers' not in review_tabs.TALLIED_TABS
    with pytest.raises(review_tabs.TabNotCountedError):
        review_tabs.matches('outliers', row())


@pytest.mark.parametrize(
    'tab', ['to_label', 'check_machine', 'mismatches', 'vlm_low_conf', 'new_class_proposals',
            'imported', 'audit', 'regions'],
)  # fmt: skip
def test_a_tab_that_reads_state_columns_only_is_counted_and_tallied(tab: str) -> None:
    assert review_tabs.reads_of(tab) == {'item'}
    assert review_tabs.counted(tab)
    assert tab in review_tabs.TALLIED_TABS


def test_every_column_a_tallied_tab_reads_is_a_counted_column_of_the_state_row() -> None:
    columns = {c.name for c in ItemStateRow.__table__.columns}
    for tab in review_tabs.TALLIED_TABS:
        for leaf in review_tabs._leaves(review_tabs.TABS[tab]):
            assert leaf.column in columns, (tab, leaf.column)
            assert leaf.column in tallies.COUNTED_ITEM_COLUMNS, (tab, leaf.column)


def test_the_queues_a_person_works_are_counted() -> None:
    for tab in ('to_label', 'check_machine', 'new_class_proposals', 'audit', 'regions'):
        assert review_tabs.counted(tab)


def test_the_default_exclusions_hold_for_every_default_tab() -> None:
    open_item = row(class_id=None)
    assert review_tabs.matches('to_label', open_item)
    for over in ({'class_validated': True}, {'excluded': True}, {'review_dismissed_at': 'then'}):
        assert not review_tabs.matches('to_label', {**open_item, **over})


def test_check_machine_is_a_class_no_person_set() -> None:
    assert review_tabs.matches('check_machine', row(class_id=2, class_source='yolo_model'))
    assert review_tabs.matches('check_machine', row(class_id=2, class_source=None))
    assert not review_tabs.matches('check_machine', row(class_id=2, class_source='human'))
    assert not review_tabs.matches('check_machine', row(class_id=None))


def test_a_new_class_proposal_needs_the_flag_or_the_pending_source_and_no_class_yet() -> None:
    assert review_tabs.matches('new_class_proposals', row(needs_new_class=True))
    assert review_tabs.matches('new_class_proposals', row(class_source='vlm_new_class_pending'))
    assert not review_tabs.matches('new_class_proposals', row(needs_new_class=True, class_id=3))
    assert not review_tabs.matches(
        'new_class_proposals', row(needs_new_class=True, vlm_class_empty=True)
    )


def test_the_imported_tab_inverts_the_validated_rule() -> None:
    assert review_tabs.matches('imported', row(class_source='external_label', class_validated=True))
    assert not review_tabs.matches('imported', row(class_source='external_label'))


def test_the_regions_tab_wants_an_accepted_box_or_a_rejected_candidate() -> None:
    assert review_tabs.matches('regions', row(region_status='detected', region_count=1))
    assert review_tabs.matches(
        'regions', row(region_status='verify_rejected', region_rejected_count=1)
    )
    assert not review_tabs.matches('regions', row(region_status='verify_rejected'))
    assert not review_tabs.matches(
        'regions', row(region_status='no_region_visible', region_count=1)
    )
    assert not review_tabs.matches(
        'regions', row(region_status='detected', region_count=1, region_validated=True)
    )


def test_the_sql_reading_names_the_same_leaves_as_the_python_reading() -> None:
    for tab in review_tabs.TALLIED_TABS:
        sql = review_tabs.sql_predicate(tab, 's')
        for leaf in review_tabs._leaves(review_tabs.TABS[tab]):
            assert f's.{leaf.column}' in sql
        assert sql.count('(') == sql.count(')')


def test_the_sql_of_an_uncounted_tab_is_refused() -> None:
    with pytest.raises(review_tabs.TabNotCountedError):
        review_tabs.sql_predicate('uncertainty')
