"""``review_filter``: how a queue and the review-only filters become the item filter and the
literal conjuncts the record page reads."""

from __future__ import annotations

import pytest

from src.db.queries.item_filter import FilterNotMovedError
from src.services.curation.review_filters import ReviewFilters
from src.services.curation.review_listing import review_filter


def test_a_queue_sets_the_review_tab() -> None:
    f, extra = review_filter('to_label', ReviewFilters())
    assert f.review_tab == 'to_label'
    assert extra == []


def test_the_shared_filter_and_review_filters_merge() -> None:
    filters = ReviewFilters(min_blur_ratio=0.2, source='camera', on_negative_frame=False)
    f, _ = review_filter('check_machine', filters)
    assert (f.min_blur_ratio, f.source, f.on_negative_frame) == (0.2, 'camera', False)


def test_a_region_status_replaces_the_tab_predicate() -> None:
    f, extra = review_filter('regions', ReviewFilters(region_status='verify_rejected'))
    assert f.review_tab is None
    assert len(extra) == 1
    assert "region_status = 'verify_rejected'" in extra[0]


def test_the_default_region_status_keeps_the_tab() -> None:
    f, extra = review_filter('regions', ReviewFilters(region_status='all'))
    assert f.review_tab == 'regions'
    assert extra == []


def test_an_unknown_region_status_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown region_status'):
        review_filter('regions', ReviewFilters(region_status='bogus'))


def test_the_mistakenness_floor_keeps_unscored_items() -> None:
    _, extra = review_filter('to_label', ReviewFilters(min_mistakenness=0.5))
    assert 'NOT EXISTS' in extra[0]
    assert 'sc.score < 0.5' in extra[0]


def test_a_non_finite_floor_is_refused() -> None:
    with pytest.raises(ValueError, match='finite'):
        review_filter('to_label', ReviewFilters(min_mistakenness=float('nan')))


def test_combine_conflict_is_a_state_column() -> None:
    _, extra = review_filter('to_label', ReviewFilters(combine_conflict=True))
    assert extra == ['s.combine_conflict']


def test_hiding_near_duplicates_names_the_family_not_moved() -> None:
    with pytest.raises(FilterNotMovedError, match='near duplicates'):
        review_filter('to_label', ReviewFilters(hide_near_duplicates=True))
