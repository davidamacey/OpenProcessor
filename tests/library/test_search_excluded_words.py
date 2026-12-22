"""A collection hit never tells what a title that may no longer be served says. PostgreSQL applies a typed
``-word`` to the stored words, so while a tightened location policy has machine titles waiting to be rewritten,
a collection left out for ``-sintra`` would say that its stored title names Sintra."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.memory_titles import load_templates
from src.services.library import search_collections as found
from src.services.library.memories.shown_titles import ShownTitles
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=77)
STORED = 'Trip to Sintra, June 2025'


@contextlib.asynccontextmanager
async def _tx(*_a: Any):
    yield


def _library(monkeypatch: pytest.MonkeyPatch, *, as_stored: bool) -> list[str]:
    """One memory stored as :data:`STORED`; the words each collection statement was asked for are returned."""
    asked: list[str] = []
    row = SimpleNamespace(
        entity_key=1,
        entity_id=uuid.UUID(int=1),
        kind='trip',
        name=STORED,
        machine_name=STORED,
        title_source='places',
        period_start=dt.date(2025, 6, 1),
    )

    async def find(_s: Any, _p: Any, words: str) -> list[Any]:
        asked.append(words)
        if '-sintra' in words.casefold():
            return []
        return [SimpleNamespace(**{**vars(row), 'kind': 'memory', 'snippet': None})]

    async def titles(*_a: Any) -> ShownTitles:
        return ShownTitles(None if as_stored else load_templates('en'))

    async def values(*_a: Any) -> Any:
        return SimpleNamespace(language='en')

    async def eligible(*_a: Any) -> Any:
        return SimpleNamespace(member_where=[], params={})

    async def counts(*_a: Any) -> dict[int, int]:
        return {1: 4}

    async def covers(*_a: Any) -> dict[int, int]:
        return {1: 9}

    async def pinned(*_a: Any) -> dict[int, str]:
        return {9: 'picture'}

    async def redactions(*_a: Any) -> dict[int, PhotoRedaction]:
        return {9: PhotoRedaction((), False)}

    async def stored(*_a: Any) -> list[Any]:
        return [row]

    monkeypatch.setattr(found, 'project_tx', _tx)
    monkeypatch.setattr(found.entity_words, 'find_collections', find)
    monkeypatch.setattr(found, 'shown_titles', titles)
    monkeypatch.setattr(found.settings, 'read_values', values)
    monkeypatch.setattr(found, 'eligibility', eligible)
    monkeypatch.setattr(found.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(found.memory_views, 'eligible_covers', covers)
    monkeypatch.setattr(found.memory_views, 'rows_by_keys', stored)
    monkeypatch.setattr(found, 'pin_pictures', pinned)
    monkeypatch.setattr(found, 'covers_by_key', redactions)
    monkeypatch.setattr(found, 'project_api_base', lambda: '/base')
    monkeypatch.setattr(found, 'picture_thumbnail_url', lambda base, _p: f'{base}/thumb')
    return asked


@pytest.mark.asyncio
async def test_an_excluded_word_does_not_drop_a_collection_by_a_title_that_may_not_be_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _library(monkeypatch, as_stored=False)

    hits = await found.collections_found(fake_session(None), PROJECT, 'trip -Sintra')

    assert asked == ['trip']
    assert [h.title for h in hits] == ['Trip, June 2025']


@pytest.mark.asyncio
async def test_only_excluded_words_find_no_collection_while_titles_wait_to_be_rewritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _library(monkeypatch, as_stored=False)

    assert await found.collections_found(fake_session(None), PROJECT, '-"sintra"') == []
    assert asked == []


@pytest.mark.asyncio
async def test_an_excluded_word_is_applied_to_titles_that_are_served_as_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _library(monkeypatch, as_stored=True)

    assert await found.collections_found(fake_session(None), PROJECT, 'trip -sintra') == []
    assert asked == ['trip -sintra']
