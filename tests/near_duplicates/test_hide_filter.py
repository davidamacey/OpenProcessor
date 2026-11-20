"""``hide_near_duplicates`` on the semantic search.

The search reads the record, whose near-duplicate groups move with lane S5: until then it refuses the
filter. The review queues build the hide clause in SQL (tests/db/test_review_routes.py proves the rows).
"""

from __future__ import annotations

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.curation.semantic_search import prepare_filter


def test_the_semantic_search_refuses_the_hide_filter_until_the_groups_move() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(None, hide_near_duplicates=True)
    assert raised.value.status_code == 400


def test_without_the_filter_nothing_is_hidden() -> None:
    assert 'near_dup' not in str(prepare_filter(None).extra)
