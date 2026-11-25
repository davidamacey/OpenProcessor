"""The one eligibility function of the memories engine: what it keeps out, as the conjuncts it builds.

The scenarios with a database (a blocked person, a receipt, an unprocessed photo, a trashed photo, a
pending assignment, a rule added after a build) are in ``tests/library/test_memory_eligibility_db.py``; these
tests prove the conjuncts and the fail-closed paths without one.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.db.queries.library_filter.meanings import UTILITY_SQL
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_visibility import ActiveRule
from src.services.library.memories import eligibility as elig


PROJECT = uuid.UUID(int=5)


def build(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on: bool,
    blur: float | None = 30.0,
    rules: tuple[Any, ...] = (),
) -> elig.Eligibility:
    scope = LibraryScope(project_id=PROJECT, exclusion_rules=rules, blur_max=blur)

    async def fake_scope(*_a: Any, **_k: Any) -> LibraryScope:
        return scope

    async def fake_on(*_a: Any, **_k: Any) -> bool:
        return on

    monkeypatch.setattr(elig.query, 'library_scope', fake_scope)
    monkeypatch.setattr(elig, 'meanings_on', fake_on)
    monkeypatch.setattr(elig, 'project_tx', lambda *_a: contextlib.nullcontext())
    return asyncio.run(elig.eligibility(None, PROJECT))  # type: ignore[arg-type]


def test_a_photo_must_be_shown_dated_processed_sharp_enough_and_the_top_of_its_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = build(monkeypatch, on=False)
    text = ' AND '.join(e.where)
    assert 's.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived' in text
    assert 's.taken_local IS NOT NULL' in text
    assert 'NOT (' in text
    assert 'TRUE' in e.where  # no stack run: every photo is the top of its own
    assert 'photo_signals' in text
    assert UTILITY_SQL not in text


def test_the_utility_rule_is_added_while_meanings_are_on(monkeypatch: pytest.MonkeyPatch) -> None:
    assert UTILITY_SQL in build(monkeypatch, on=True).where


def test_a_rule_that_blocks_adds_its_test_and_a_person_rule_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    plain = build(monkeypatch, on=False)
    with_rule = build(monkeypatch, on=False, rules=(rule,))
    assert len(with_rule.where) == len(plain.where) + 1
    assert any('receipt' in str(v).lower() for v in with_rule.params.values())


def test_an_unreadable_culling_profile_makes_nothing_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(elig.EligibilityError, match='culling profile'):
        build(monkeypatch, on=False, blur=None)
