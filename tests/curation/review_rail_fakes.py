"""The review rail (``GET /review/tabs``) answered without a database.

The rail reads three things from the record (the empty-state flags, whether an audit sample is
pending, each queue's total); the statements are proved on PostgreSQL by
``tests/db/test_review_routes.py``. A test of what the rail *serves* (the tab list, its filter
specs, its labels) asks this stand-in for the three reads and checks the route's own output.
"""

from __future__ import annotations

from typing import Any

from src.core.db_session import get_db
from src.domain.list_totals import Total
from src.services.curation.review_listing import TabTotal


def serve_review_rail(
    app: Any, monkeypatch: Any, *, pending_audit: bool = False, count: int = 0
) -> None:
    """Every queue holds ``count`` items, no audit sample is pending (unless ``pending_audit``)."""
    from src.routers.curation import review as review_router

    async def no_session() -> Any:
        yield None

    async def empty_state(_session: Any, _project: Any) -> dict[str, Any]:
        return {
            'has_probe_predictions': False,
            'has_item_scores': False,
            'has_unembedded_items': None,
            'suggested_reprocess': None,
        }

    async def audit_pending(_session: Any, _project: Any) -> bool:
        return pending_audit

    async def totals(
        _session: Any, _project: Any, tabs: list[str], _filters: Any
    ) -> dict[str, TabTotal]:
        return {tab: TabTotal(Total.exact(count), None) for tab in tabs}

    monkeypatch.setattr(review_router, 'current_project_id', lambda: 'project-id')
    monkeypatch.setattr(review_router.review_empty_reason, 'review_tabs_empty_state', empty_state)
    monkeypatch.setattr(review_router, 'has_pending_audit', audit_pending)
    monkeypatch.setattr(review_router, 'review_tab_totals', totals)
    app.dependency_overrides[get_db] = no_session
