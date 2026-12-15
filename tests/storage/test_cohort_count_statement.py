"""The grouped cohort count's text (its plan runs in ``tests/db/test_cohort_counts.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from src.db.repos.cohort_counts import grouped_statement


if TYPE_CHECKING:
    from src.db.repos.cohort_counts import CountGroup


def test_the_count_groups_by_the_one_allowed_column_and_skips_items_without_it() -> None:
    sql = grouped_statement('s.class_validated', 'class_id')

    assert sql.startswith('SELECT s.class_id, count(*)::bigint FROM item_state s WHERE ')
    assert 's.project_id = :flt_project AND s.class_id IS NOT NULL AND s.class_validated' in sql
    assert sql.endswith('GROUP BY s.class_id ORDER BY count(*) DESC, 1 LIMIT :cohort_group_limit')


def test_the_detector_name_is_the_other_group_and_an_empty_filter_adds_no_conjunct() -> None:
    sql = grouped_statement('', 'detector_class_name')

    assert 'GROUP BY s.detector_class_name' in sql
    assert 'AND  ' not in sql
    assert 'WHERE s.project_id = :flt_project AND s.detector_class_name IS NOT NULL GROUP' in sql


def test_a_column_outside_the_allow_list_is_refused() -> None:
    with pytest.raises(KeyError):
        grouped_statement('', cast('CountGroup', 'class_name; DROP TABLE item_state'))
