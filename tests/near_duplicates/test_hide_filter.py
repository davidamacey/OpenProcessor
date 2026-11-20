"""``hide_near_duplicates`` keeps a representative and an ungrouped document and hides the rest.

The review list is run against the documents; a tiny matcher reads the clause it builds, so the
test follows the clause, not its spelling. The semantic search reads the record, whose near-duplicate
groups move with lane S5: until then it refuses the filter.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.curation.semantic_search import prepare_filter


DOCS = {
    'representative': {'near_dup_is_representative': True},
    'member': {'near_dup_is_representative': False},
    'ungrouped': {},
}


def matches(clause: dict[str, Any], doc: dict[str, Any]) -> bool:
    if 'term' in clause:
        ((field, value),) = clause['term'].items()
        return doc.get(field) == value
    if 'exists' in clause:
        return doc.get(clause['exists']['field']) is not None
    if 'bool' in clause:
        body = clause['bool']
        must = body.get('must', []) + body.get('filter', [])
        must_not = body.get('must_not', [])
        should = body.get('should', [])
        if any(matches(c, doc) for c in ([must_not] if isinstance(must_not, dict) else must_not)):
            return False
        if not all(matches(c, doc) for c in must):
            return False
        return not should or any(matches(c, doc) for c in should)
    raise NotImplementedError(clause)


def kept(clauses: list[dict[str, Any]]) -> set[str]:
    return {name for name, doc in DOCS.items() if all(matches(c, doc) for c in clauses)}


async def _review_clauses(hide: bool) -> list[dict[str, Any]]:
    # imported here: review_request imports through review_filter_specs, which imports it back,
    # and only resolves when another curation module has been imported first
    from src.services.curation.review_filters import ReviewFilters
    from src.services.curation.review_request import build_review_request

    request = await build_review_request(
        'all', ReviewFilters(hide_near_duplicates=hide, include_test=True), None, None
    )
    bool_query = request.query['bool']
    return [c for c in bool_query.get('must', []) if 'near_dup_is_representative' in str(c)]


@pytest.mark.asyncio
async def test_the_review_list_hides_a_non_representative_member() -> None:
    assert kept(await _review_clauses(True)) == {'representative', 'ungrouped'}


def test_the_semantic_search_refuses_the_hide_filter_until_the_groups_move() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(None, hide_near_duplicates=True)
    assert raised.value.status_code == 400


@pytest.mark.asyncio
async def test_without_the_filter_nothing_is_hidden() -> None:
    assert await _review_clauses(False) == []
    assert 'near_dup' not in str(prepare_filter(None).extra)
