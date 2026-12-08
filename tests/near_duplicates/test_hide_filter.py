"""``hide_near_duplicates`` on the semantic search and the review queues.

Both ask one conjunct of the near-duplicate family (``near_dups.hidden_clause``): the item is not a
non-representative dedup member of the current item-level run, so an item no run grouped stays.
The rows it keeps and hides are proved in ``tests/db/test_near_dup_filter.py``.
"""

from __future__ import annotations

from src.db.queries.item_filter import near_dups
from src.services.curation.review_filters import ReviewFilters
from src.services.curation.review_listing import review_filter
from src.services.curation.semantic_search import prepare_filter


def test_the_semantic_search_hides_through_the_family_clause() -> None:
    assert near_dups.hidden_clause() in prepare_filter(None, hide_near_duplicates=True).extra


def test_the_review_queue_hides_through_the_same_clause() -> None:
    _, extra = review_filter('to_label', ReviewFilters(hide_near_duplicates=True))
    assert extra == [near_dups.hidden_clause()]


def test_without_the_filter_nothing_is_hidden() -> None:
    assert 'near_dup' not in ' '.join(prepare_filter(None).extra)
    _, extra = review_filter('to_label', ReviewFilters())
    assert extra == []
