"""``max_rank`` (subject size) is honoured on every review queue, and ``GET /review/tabs`` says
which filters each queue applies.

The queue's record statement is built by ``review_filter``; the route tests of the paging itself are
``tests/db/test_review_routes.py``.
"""

from __future__ import annotations

import pytest

from src.services.curation.review_filters import ReviewFilters
from src.services.curation.review_listing import review_filter
from src.services.curation.review_tabs import QUEUES, review_tab_catalog, tab_filters


# The regions queue exists only while a region profile is active (GH #51).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


@pytest.mark.parametrize('tab', QUEUES)
def test_max_rank_limits_every_queue(tab: str) -> None:
    f, _ = review_filter(tab, ReviewFilters(max_rank=1))
    assert f.max_rank == 1


@pytest.mark.parametrize('tab', QUEUES)
def test_no_max_rank_serves_every_rank(tab: str) -> None:
    f, _ = review_filter(tab, ReviewFilters())
    assert f.max_rank is None


def test_text_is_ignored_off_the_regions_queue() -> None:
    f, _ = review_filter('to_label', ReviewFilters(text='nothing-matches'))
    assert f.region_text is None


def test_the_catalog_serves_filters_per_queue() -> None:
    tabs = {t['id']: t for t in review_tab_catalog()}
    assert set(tabs) == set(QUEUES)
    for tab_id, tab in tabs.items():
        assert tab['filters'] == list(tab_filters(tab_id))
        assert 'max_rank' in tab['filters']
        assert isinstance(tab['filter_defaults'], dict)
    # text search is a regions-only filter: no other queue may advertise it.
    assert [t for t, spec in tabs.items() if 'text' in spec['filters']] == ['regions']
