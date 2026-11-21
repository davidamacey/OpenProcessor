"""The snapshot-gauge refresh loop runs outside any request, so it opens its own database session
and reads every active project's summaries in one deployment-scoped transaction (a fake session
stands in for the database; the real views are pinned by ``tests/db/test_project_counts.py``)."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest
from _fake_project_registry import StaticProjectRegistry, default_project_record
from _summary_session import SummarySession
from prometheus_client import REGISTRY

from src.services.curation import ops_metrics_refresh as refresh


pytestmark = pytest.mark.unbound


def _record(slug: str) -> Any:
    return dataclasses.replace(default_project_record(), slug=slug, id=uuid.uuid4())


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch) -> tuple[SummarySession, Any, Any, Any]:
    monkeypatch.setattr('src.services.detection.segmenter_http.first_segmenter_url', lambda: None)
    alpha, beta = _record('gauge-alpha'), _record('gauge-beta')
    session = SummarySession(
        region=[
            (alpha.id, 'pending_detection', 3),
            (beta.id, 'pending_detection', 8),
            (beta.id, 'pending_verification', 4),
        ]
    )
    return session, StaticProjectRegistry([alpha, beta]), alpha, beta


def _sample(name: str, **labels: str) -> float | None:
    return REGISTRY.get_sample_value(name, labels)


@pytest.mark.asyncio
async def test_refresh_sets_each_projects_depth_from_the_summaries(stack: Any) -> None:
    session, registry, _alpha, _beta = stack
    await refresh.refresh_once(session.session, registry.active_projects())

    assert _sample('op_queue_depth', queue='segment', project='gauge-alpha') == 3
    assert _sample('op_queue_depth', queue='segment', project='gauge-beta') == 8
    assert _sample('op_queue_depth', queue='label', project='gauge-alpha') == 0
    assert _sample('op_queue_depth', queue='label', project='gauge-beta') == 4
    assert len(session.statements) == 3


@pytest.mark.asyncio
async def test_gauges_appear_in_a_scrape(stack: Any) -> None:
    from src.core.metrics import render_metrics

    session, registry, _a, _b = stack
    await refresh.refresh_once(session.session, registry.active_projects())
    body = render_metrics()[0].decode()
    assert 'op_queue_depth{project="gauge-beta",queue="segment"} 8.0' in body
    assert 'op_opensearch_' not in body
    assert 'op_embedding_' not in body
