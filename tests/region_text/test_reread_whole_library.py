"""A re-read of the whole library (an empty filter) builds its cohort; it is not a bulk selection."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.domain.item_filter import ItemFilter
from src.services.curation import item_selection, region_text_reread
from src.services.curation.item_selection import ItemSelection, filter_where


PROJECT = uuid.uuid4()


class _Session:
    """Enough of a session for an empty filter, which reads nothing from the database."""

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def test_the_selection_guard_still_refuses_an_empty_filter() -> None:
    with pytest.raises(ValidationError, match='empty filter selects every item'):
        ItemSelection(filter=ItemFilter())


@pytest.mark.asyncio
async def test_an_empty_filter_has_a_where_that_keeps_hold_out_items_out() -> None:
    where = await filter_where(_Session(), PROJECT, ItemFilter())  # type: ignore[arg-type]
    assert where.where, 'the hold-out and human-ignored clauses are the lock rule'


@pytest.mark.asyncio
async def test_the_reread_job_runs_with_an_empty_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    profile = SimpleNamespace(
        text_line_reader_model='r',
        text_line_reader_version='1',
        ocr_rec_model='o',
        ocr_rec_version='1',
    )

    @asynccontextmanager
    async def bound(_ctx: object):
        yield PROJECT

    async def one(*_a: object, **_k: object) -> object:
        return profile

    async def mode(*_a: object, **_k: object) -> str:
        return 'any'

    async def run(*_a: object, **_k: object) -> int:
        return 1

    async def finish(*_a: object, **_k: object) -> None:
        return None

    async def requeue(_cohort: object, base: object) -> object:
        seen['base'] = base
        return SimpleNamespace(updated=0, skipped=0)

    monkeypatch.setattr(region_text_reread, 'bound_job_project', bound)
    monkeypatch.setattr(region_text_reread, 'active_region_profile', one)
    monkeypatch.setattr(region_text_reread, 'project_mode', mode)
    monkeypatch.setattr(region_text_reread, 'text_admitted', lambda *_a, **_k: True)
    monkeypatch.setattr(region_text_reread, 'marks_identity_text', lambda _p: True)
    monkeypatch.setattr(region_text_reread, 'open_run', run)
    monkeypatch.setattr(region_text_reread, 'finish_run', finish)
    monkeypatch.setattr(region_text_reread, 'requeue_cohort', requeue)
    ctx = SimpleNamespace(params={'filter': None}, job_id=1, session=lambda: _Session())

    counts = await region_text_reread.run_reread_job(ctx)  # type: ignore[arg-type]

    assert counts == {'queued': 0, 'skipped': 0}
    assert seen['base'] is not None
    assert item_selection.filter_where is filter_where
