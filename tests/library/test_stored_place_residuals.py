"""The rest of a tightened location policy: a print's title and a title draft a phone posts late keep no finer a place
than the policy (the memory's own reads and searches are in ``test_stored_place_policy``). The database reads are
replaced; the rules are the code's own."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import library_memory_views as views, phone_hints as drafts_repo
from src.schemas.curation.library_prints import PrintSource
from src.schemas.curation.phone_titles import TitleDraftBatch, TitleFacts
from src.schemas.curation.wire_base import sample
from src.services.library import settings
from src.services.library.memories.eligibility import Eligibility
from src.services.library.prints import captions
from src.services.phone import title_facts, titles
from tests._fake_args import fake_session
from tests.library.test_stored_place_policy import (
    DAY,
    MEMORY,
    PLACED,
    PROJECT,
    TYPED,
    UNPLACED,
    Policy,
    _memory,
    _tx,
)


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> Policy:
    return Policy(monkeypatch)


async def _eligibility(*_a: Any) -> Eligibility:
    return Eligibility((), {})


async def _values(*_a: Any) -> settings.LibraryValues:
    return settings.LibraryValues()


async def _no_towns(*_a: Any) -> dict[int, str]:
    return {}


# --- a print's title ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy_name', 'name', 'typed_for_print', 'shown'),
    [
        ('store', PLACED, None, PLACED),
        ('drop', PLACED, None, UNPLACED),
        ('store_coarse', PLACED, None, UNPLACED),
        # a re-layout passes the title the document holds: the generator's own is not carried on
        ('drop', PLACED, PLACED, UNPLACED),
        ('drop', PLACED, TYPED, TYPED),
        ('drop', TYPED, None, TYPED),
    ],
)
def test_a_print_takes_a_memorys_title_only_as_the_policy_allows(
    policy: Policy,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    name: str,
    typed_for_print: str | None,
    shown: str,
) -> None:
    async def row(*_a: Any) -> views.MemoryRow:
        return _memory(name)

    async def empty(*_a: Any) -> list[Any]:
        return []

    policy.set(policy_name)
    monkeypatch.setattr(captions, 'eligibility', _eligibility)
    monkeypatch.setattr(captions, 'project_tx', _tx)
    monkeypatch.setattr(captions.views, 'memory_row', row)
    monkeypatch.setattr(captions.views, 'chapters', empty)
    monkeypatch.setattr(captions.library_memory_facts, 'top_places', empty)
    monkeypatch.setattr(captions.library_place_reads, 'photo_towns', _no_towns)
    monkeypatch.setattr(settings, 'read_values', _values)
    words = asyncio.run(
        captions.words_for(
            fake_session(),
            PROJECT,
            PrintSource(memory_id=str(MEMORY)),
            [],
            title=typed_for_print,
        )
    )
    assert words.title == shown


# --- a title draft posted late -----------------------------------------------------------------------------------


asked: list[str] = []
"""The policy each read of the facts was given."""


@pytest.fixture
def phone(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """One memory at revision 4 that wants a draft; yields the drafts that were stored."""
    stored: list[dict[str, Any]] = []
    asked.clear()
    memory = SimpleNamespace(
        entity_id=MEMORY, entity_key=9, revision=4, period_start=DAY, period_end=DAY
    )

    async def device(*_a: Any) -> int:
        return 1

    async def wanting(*_a: Any) -> list[Any]:
        return [memory]

    async def facts(_s: Any, _p: Any, _m: Any, _e: Any, read_under: str) -> dict[int, TitleFacts]:
        asked.append(read_under)
        return {9: TitleFacts.model_validate(sample(TitleFacts))}

    async def store(_s: Any, _p: Any, _d: int, rows: list[dict[str, Any]]) -> set[Any]:
        stored.extend(rows)
        return {MEMORY for _row in rows}

    monkeypatch.setattr(titles, 'async_session_factory', lambda: contextlib.nullcontext)
    monkeypatch.setattr(titles, 'project_tx', _tx)
    monkeypatch.setattr(titles, 'eligibility', _eligibility)
    monkeypatch.setattr(titles.acks, 'device_key', device)
    monkeypatch.setattr(drafts_repo, 'memories_wanting_drafts', wanting)
    monkeypatch.setattr(drafts_repo, 'store_drafts', store)
    monkeypatch.setattr(title_facts, 'read', facts)
    return stored


PHONES: Any = SimpleNamespace(title_drafts=True)


@pytest.mark.parametrize(
    ('read_under', 'posted_under', 'kept'),
    [
        ('store', 'store', True),
        ('store', 'store_coarse', False),
        ('store', 'drop', False),
        ('store_coarse', 'store_coarse', True),
        ('store_coarse', 'drop', False),
        ('drop', 'drop', True),
        ('drop', 'store', True),
    ],
)
def test_a_draft_written_from_finer_places_than_the_policy_allows_is_refused(
    policy: Policy, phone: list[dict[str, Any]], read_under: str, posted_under: str, kept: bool
) -> None:
    policy.set(read_under)
    page = asyncio.run(titles.requests(PROJECT, 'phone-1', None, None, PHONES))
    assert asked == [read_under]
    token = page.items[0].facts_revision
    assert token < 2**32  # the phone holds it in 32 bits
    policy.set(posted_under, cut=True)  # the events were cut again before the draft came
    batch = TitleDraftBatch.model_validate(
        {
            **sample(TitleDraftBatch),
            'items': [{'memory_id': str(MEMORY), 'facts_revision': token, 'draft': 'A day away'}],
        }
    )
    answer = asyncio.run(titles.store(PROJECT, batch, None, PHONES))
    assert answer.stored == int(kept)
    assert [r.code for r in answer.refused] == ([] if kept else ['title_facts_changed'])
    assert [r['revision'] for r in phone] == ([4] if kept else [])
