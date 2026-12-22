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

from src.domain.embedding_spaces import Target
from src.services.curation import review_empty_reason as rer


PROJECT = uuid.UUID(int=1)


def _session(*, scored: bool = False) -> Any:
    session = AsyncMock()
    session.execute.return_value = SimpleNamespace(scalar=lambda: scored)
    return session


@pytest.mark.asyncio
async def test_compute_empty_reason_item_scores_never_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rail_reads(monkeypatch, probe=False, scored=False, missing=0)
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


def _rail_reads(
    monkeypatch: pytest.MonkeyPatch, *, probe: bool, scored: bool, missing: int | None
) -> None:
    """Stand in for the reads of the rail's empty state; ``missing`` is the unembedded count of the
    primary item space (``None``: the project has no primary item space)."""

    async def has_probe(_s: Any, _p: Any) -> bool:
        return probe

    async def has_scores(_s: Any, _p: Any, kind: str) -> bool:
        assert kind == 'mistakenness'
        return scored

    async def primary(_s: Any, _p: Any, target: Target) -> Any:
        assert target is Target.ITEM
        return None if missing is None else SimpleNamespace(vector_table='vec.v1_i_x')

    async def count(_s: Any, _p: Any, **kw: Any) -> int:
        assert kw['cap'] == 1, 'an existence check reads one row'
        assert kw['table'] == 'vec.v1_i_x'
        assert kw['target'] is Target.ITEM
        return missing or 0

    @asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    monkeypatch.setattr(rer, 'has_probe_predictions', has_probe)
    monkeypatch.setattr(rer, 'has_item_scores', has_scores)
    monkeypatch.setattr(rer.embedding_spaces, 'get_primary_space', primary)
    monkeypatch.setattr(rer, 'count_unembedded', count)
    monkeypatch.setattr(rer, 'project_tx', project_tx)


@pytest.mark.asyncio
@pytest.mark.parametrize(('probe', 'scored'), [(True, False), (False, True)])
async def test_review_tabs_empty_state_flags(
    monkeypatch: pytest.MonkeyPatch, probe: bool, scored: bool
) -> None:
    _rail_reads(monkeypatch, probe=probe, scored=scored, missing=0)
    assert await rer.review_tabs_empty_state(_session(), PROJECT) == {
        'has_probe_predictions': probe,
        'has_item_scores': scored,
        'has_unembedded_items': False,
        'suggested_reprocess': None,
    }


@pytest.mark.asyncio
async def test_review_tabs_empty_state_offers_the_embed_request_for_unembedded_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rail_reads(monkeypatch, probe=False, scored=False, missing=1)
    state = await rer.review_tabs_empty_state(_session(), PROJECT)
    assert state['has_unembedded_items'] is True
    request = state['suggested_reprocess']
    assert request.scopes == ['embed']
    assert request.dry_run is True
    assert request.embed.only_missing is True


@pytest.mark.asyncio
async def test_a_project_without_a_primary_item_space_offers_no_embed_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rail_reads(monkeypatch, probe=False, scored=False, missing=None)
    state = await rer.review_tabs_empty_state(_session(), PROJECT)
    assert state['has_unembedded_items'] is None
    assert state['suggested_reprocess'] is None
