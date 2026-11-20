"""C3: `GET /review/{queue}`'s `empty_reason` on a zero-result page, and
`GET /review/tabs`'s `empty_state` summary.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.services.curation import review_empty_reason as rer


PROJECT = uuid.UUID(int=1)


def _session(*, scored: bool = False) -> Any:
    session = AsyncMock()
    session.execute.return_value = SimpleNamespace(scalar=lambda: scored)
    return session


@pytest.mark.asyncio
async def test_compute_empty_reason_item_scores_never_computed() -> None:
    reason = await rer.compute_empty_reason(
        'to_label', SimpleNamespace(min_mistakenness=0.5), _session(scored=False), PROJECT
    )
    assert reason == 'item scores never computed'


@pytest.mark.asyncio
async def test_compute_empty_reason_no_unclassified_proposals() -> None:
    reason = await rer.compute_empty_reason(
        'new_class_proposals', SimpleNamespace(min_mistakenness=None), _session(), PROJECT
    )
    assert reason == 'no unclassified proposals'


@pytest.mark.asyncio
async def test_compute_empty_reason_default_no_items_match() -> None:
    reason = await rer.compute_empty_reason(
        'to_label', SimpleNamespace(min_mistakenness=None), _session(), PROJECT
    )
    assert reason == 'no items match'


@pytest.mark.asyncio
@pytest.mark.parametrize(('probe', 'scored'), [(True, False), (False, True)])
async def test_review_tabs_empty_state_flags(
    monkeypatch: pytest.MonkeyPatch, probe: bool, scored: bool
) -> None:
    async def has_probe(_s: Any, _p: Any) -> bool:
        return probe

    async def has_scores(_s: Any, _p: Any, kind: str) -> bool:
        assert kind == 'mistakenness'
        return scored

    @asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    monkeypatch.setattr(rer, 'has_probe_predictions', has_probe)
    monkeypatch.setattr(rer, 'has_item_scores', has_scores)
    monkeypatch.setattr(rer, 'project_tx', project_tx)
    assert await rer.review_tabs_empty_state(_session(), PROJECT) == {
        'has_probe_predictions': probe,
        'has_item_scores': scored,
        'has_unembedded_items': None,
        'suggested_reprocess': None,
    }
