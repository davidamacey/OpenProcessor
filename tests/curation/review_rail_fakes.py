"""The review rail (``GET /review/tabs``) answered without a database.

The rail reads three things from the record (the empty-state flags, whether an audit sample is
pending, each queue's total); the statements are proved on PostgreSQL by
``tests/db/test_review_routes.py``. A test of what the rail *serves* (the tab list, its filter
specs, its labels) asks this stand-in for the three reads and checks the route's own output.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.domain.list_totals import Total
from src.services.curation.review_listing import TabTotal
from tests.curation.field_coverage_fakes import bind_app


def serve_review_rail(
    app: Any, monkeypatch: Any, *, pending_audit: bool = False, count: int = 0, faces: bool = False
) -> None:
    """Every queue holds ``count`` items, no audit sample is pending (unless ``pending_audit``).

    ``faces`` says whether the project stores the face stage (the face filters are listed). The request has no
    session and a project id, and the sort options' field coverage reads the probe
    double of :func:`field_coverage_fakes.bind_app` (every field "not counted")."""
    from src.routers.curation import review as review_router

    async def empty_state(_session: Any, _project: Any) -> dict[str, Any]:
        return {
            'has_probe_predictions': False,
            'has_item_scores': False,
            'has_unembedded_items': None,
            'suggested_reprocess': None,
        }

    async def audit_pending(_session: Any, _project: Any) -> bool:
        return pending_audit

    async def serves_faces(_session: Any, _project: Any) -> bool:
        return faces

    async def totals(
        _session: Any, _project: Any, tabs: list[str], _filters: Any
    ) -> dict[str, TabTotal]:
        return {tab: TabTotal(Total.exact(count), None) for tab in tabs}

    monkeypatch.setattr(review_router.review_empty_reason, 'review_tabs_empty_state', empty_state)
    monkeypatch.setattr(review_router, 'has_pending_audit', audit_pending)
    monkeypatch.setattr(review_router, 'review_tab_totals', totals)
    monkeypatch.setattr(review_router, '_serves_faces', serves_faces)
    bind_app(app, monkeypatch)


@dataclass
class QueueCalls:
    """What ``GET /review/{tab}`` and ``/locate`` asked of the record: (tab, filters, keywords)."""

    pages: list[tuple[str, Any, dict[str, Any]]] = field(default_factory=list)
    locates: list[tuple[str, Any, dict[str, Any]]] = field(default_factory=list)


def serve_review_queue(
    app: Any,
    monkeypatch: Any,
    *,
    records: list[Any] | None = None,
    total: int | None = None,
    next_cursor: str | None = None,
    member: bool = True,
    on_ask: Callable[[str, Any], None] | None = None,
    **rail: Any,
) -> QueueCalls:
    """The queue pages and the locate of ``/review/{tab}`` answered from ``records``.

    Every call is recorded. ``on_ask(tab, filters)`` runs first, so a stand-in can raise what the
    record's own statement building raises (a ``ValueError`` for a bad filter). What the
    statements return is proved on PostgreSQL by ``tests/db/test_review_routes.py``."""
    from curation.crops_route_fakes import counts
    from src.routers.curation import review as review_router
    from src.services.curation.crop_listing import CropLocation, CropPage
    from src.services.curation.list_locate import Absent, ListLocation

    serve_review_rail(app, monkeypatch, **rail)
    calls = QueueCalls()
    held = list(records or [])
    n = len(held) if total is None else total

    async def page(_s: Any, _p: Any, tab: str, filters: Any, **kw: Any) -> CropPage:
        if on_ask is not None:
            on_ask(tab, filters)
        calls.pages.append((tab, filters, kw))
        return CropPage(held, next_cursor, counts(Total.exact(n)))

    async def locate(_s: Any, _p: Any, tab: str, filters: Any, **kw: Any) -> CropLocation:
        if on_ask is not None:
            on_ask(tab, filters)
        calls.locates.append((tab, filters, kw))
        where = ListLocation(0, n, None, 'after') if member else Absent('filtered_out')
        return CropLocation(where, Total.exact(n))

    monkeypatch.setattr(review_router, 'review_page', page)
    monkeypatch.setattr(review_router, 'review_locate_item', locate)
    return calls


def review_client() -> Any:
    """A client of the curation routers; the caller scripts the review services."""
    from curation.crops_route_fakes import crops_client

    return crops_client()
