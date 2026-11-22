"""The rail's status: which queues exist and the total each holds, read from the record."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.queries.item_filter import FilterNotMovedError
from src.domain.list_totals import Total
from src.services.curation import review_listing, review_tab_status as rts
from src.services.curation.review_filters import ReviewFilters


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID(int=1)


def test_the_audit_queue_is_absent_without_a_pending_sample() -> None:
    assert rts.absent_queues(has_pending_audit=True) == {}
    absent = rts.absent_queues(has_pending_audit=False)
    assert list(absent) == ['audit']
    assert 'audit sample' in absent['audit'].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(('count', 'pending'), [(0, False), (3, True)])
async def test_a_pending_audit_is_the_summary_count_of_the_audit_tab(
    monkeypatch: pytest.MonkeyPatch, count: int, pending: bool
) -> None:
    seen: list[Any] = []

    async def tab_totals(
        _s: Any, _p: Any, tabs: list[str], *, include_test: bool
    ) -> dict[str, int]:
        seen.append((tabs, include_test))
        return {'audit': count}

    @asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    monkeypatch.setattr(rts, 'tab_totals', tab_totals)
    monkeypatch.setattr(rts, 'project_tx', project_tx)
    assert await rts.has_pending_audit(cast('AsyncSession', SimpleNamespace()), PROJECT) is pending
    assert seen == [(['audit'], True)]


@pytest.mark.asyncio
async def test_a_queue_of_an_unmoved_family_is_unavailable_and_never_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    async def resolve_scope(*_a: Any) -> Any:
        return SimpleNamespace(location_policy=None)

    async def list_total(*_a: Any, **_k: Any) -> Total:
        return Total(12)

    monkeypatch.setattr(review_listing, 'project_tx', project_tx)
    monkeypatch.setattr(review_listing, 'resolve_scope', resolve_scope)
    monkeypatch.setattr(review_listing, 'list_total', list_total)

    def filter_sql(f: Any, _scope: Any, extra: Any = ()) -> Any:
        if f.review_tab == 'disagreements':
            raise FilterNotMovedError('open_vocab', ('open_vocab_set',))  # a family still held back
        return 'TRUE'

    monkeypatch.setattr(review_listing, 'item_filter_sql', filter_sql)

    found = await review_listing.review_tab_totals(
        cast('AsyncSession', SimpleNamespace()),
        PROJECT,
        ['to_label', 'disagreements'],
        ReviewFilters(),
    )
    assert found['to_label'].total == Total(12)
    assert found['disagreements'].total is None
    assert 'has not moved' in (found['disagreements'].unavailable or '')

    found = await review_listing.review_tab_totals(
        cast('AsyncSession', SimpleNamespace()),
        PROJECT,
        ['to_label'],
        ReviewFilters(hide_near_duplicates=True),
    )
    assert found['to_label'].total == Total(12)
    assert found['to_label'].unavailable is None


@pytest.mark.asyncio
async def test_a_region_status_queue_counts_its_own_predicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under ``region_status`` the queue is not a tab, so its total must read the status predicate
    (a summary sum of the unfiltered filter would serve every item of the project)."""
    asked: list[Any] = []

    @asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    async def resolve_scope(*_a: Any) -> Any:
        return SimpleNamespace(location_policy=None)

    async def list_total(*_a: Any, **kw: Any) -> Total:
        asked.append(kw['extra_filter'])
        return Total(0)

    monkeypatch.setattr(review_listing, 'project_tx', project_tx)
    monkeypatch.setattr(review_listing, 'resolve_scope', resolve_scope)
    monkeypatch.setattr(review_listing, 'list_total', list_total)
    monkeypatch.setattr(review_listing, 'item_filter_sql', lambda *_a, **_k: 'TRUE')

    await review_listing.review_tab_totals(
        cast('AsyncSession', SimpleNamespace()),
        PROJECT,
        ['regions'],
        ReviewFilters(region_status='verify_rejected'),
    )
    assert len(asked) == 1
    assert "region_status = 'verify_rejected'" in asked[0][-1]
