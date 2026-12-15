"""The selection summary's guard: a selection above the bulk limit is refused, never truncated.

The counts themselves are held by ``tests/db/test_selection_routes.py`` (real record, wave run)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.domain.list_totals import Total
from src.services.curation import selection_summary as mod
from src.services.curation.item_selection import ItemSelection, SelectionError
from tests._fake_args import fake_session


@pytest.fixture(autouse=True)
def _no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    async def where(*_a: Any) -> Any:
        return object()

    monkeypatch.setattr(mod, 'project_tx', tx)
    monkeypatch.setattr(mod, 'selection_where', where)


def _counted(monkeypatch: pytest.MonkeyPatch, total: Total) -> None:
    async def count(*_a: Any, **kw: Any) -> Total:
        assert kw['cap'] == mod.MAX_BULK_SELECTION
        return total

    monkeypatch.setattr(mod, 'count_items', count)


@pytest.mark.asyncio
async def test_over_the_bulk_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _counted(monkeypatch, Total.of_count(mod.MAX_BULK_SELECTION + 1, mod.MAX_BULK_SELECTION))
    sel = ItemSelection(crop_ids=[str(uuid.uuid4())])
    with pytest.raises(SelectionError, match='the limit is'):
        await mod.selection_summary(fake_session(object()), uuid.uuid4(), sel)


@pytest.mark.asyncio
async def test_a_count_that_did_not_finish_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _counted(monkeypatch, Total.not_counted())
    sel = ItemSelection(crop_ids=[str(uuid.uuid4())])
    with pytest.raises(SelectionError, match='narrow'):
        await mod.selection_summary(fake_session(object()), uuid.uuid4(), sel)


def test_summary_text_names_locked_items() -> None:
    assert mod.summary_text(3, 2, 1) == '3 detections in 2 images · 1 locked, skipped'
    assert mod.summary_text(1, 1, 0) == '1 detection in 1 image'
