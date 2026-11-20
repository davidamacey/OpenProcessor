"""List pages say how many items they hide (test holdout, human-ignored)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.services.curation.hidden_counts import hidden_counts


def _os(holdout: int, excluded: int) -> AsyncMock:
    fake = AsyncMock()
    fake.search = AsyncMock(
        return_value={
            'aggregations': {
                'hidden': {
                    'buckets': {
                        'test_holdout': {'doc_count': holdout},
                        'excluded': {'doc_count': excluded},
                    }
                }
            }
        }
    )
    return fake


@pytest.mark.asyncio
async def test_counts_what_the_default_views_hide() -> None:
    fake = _os(25, 4)
    assert await hidden_counts(fake, [], include_test=False, include_excluded=False) == {
        'test_holdout': 25,
        'excluded': 4,
    }
    body: dict[str, Any] = fake.search.await_args.kwargs['body']
    assert body['size'] == 0


@pytest.mark.asyncio
async def test_counts_follow_the_requests_filter() -> None:
    fake = _os(3, 1)
    clause = {'term': {'class_name': 'car'}}
    await hidden_counts(fake, [clause], include_test=False, include_excluded=False)
    body: dict[str, Any] = fake.search.await_args.kwargs['body']
    assert body['query'] == {'bool': {'filter': [clause]}}


@pytest.mark.asyncio
async def test_what_the_page_includes_is_not_hidden() -> None:
    fake = _os(25, 4)
    assert await hidden_counts(fake, [], include_test=True, include_excluded=True) == {
        'test_holdout': 0,
        'excluded': 0,
    }
    fake.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_count_fails_the_page_instead_of_reporting_zero() -> None:
    fake = AsyncMock()
    fake.search = AsyncMock(side_effect=RuntimeError('down'))
    with pytest.raises(RuntimeError):
        await hidden_counts(fake, [], include_test=False, include_excluded=False)
