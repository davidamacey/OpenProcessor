"""The digest a stored metadata report is checked against (audit M5): besides each hide rule's
revision it holds a fingerprint of the photos the view leaves out (their count and largest key), so
a face newly assigned to a hidden person, a new album member, new text or a moved capture time makes
the stored report stale even though no rule changed. A fingerprint that ran over its budget never
matches, so no stored report is served on a guess."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_view_reads
from src.services.library import exclusion_filters
from src.services.library.exclusion_filters import ViewFilter
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=3)
RULE = SimpleNamespace(
    rule_id=uuid.UUID(int=1),
    revision=2,
    updated_at=dt.datetime(2026, 11, 24, tzinfo=dt.UTC),
    subject_kind='date_range',
)


class _Found:
    def all(self) -> list[Any]:
        return [RULE]


class _Session:
    async def execute(self, *_a: Any, **_k: Any) -> _Found:
        return _Found()


def _digest(monkeypatch: pytest.MonkeyPatch, fingerprint: list[tuple[int, int]] | None) -> str:
    async def view(_s: object, _p: object) -> ViewFilter:
        return ViewFilter(where=('TRUE',), left_out='SELECT 1 AS photo_key')

    async def rows(*_a: Any) -> list[tuple[int, int]] | None:
        return fingerprint

    monkeypatch.setattr(exclusion_filters, 'view_filter', view)
    monkeypatch.setattr(library_view_reads, 'rows_in_budget', rows)
    return asyncio.run(exclusion_filters.view_digest(fake_session(_Session()), PROJECT))


def test_the_digest_moves_when_what_the_rules_hide_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _digest(monkeypatch, [(4, 120)])
    assert _digest(monkeypatch, [(4, 120)]) == before
    assert _digest(monkeypatch, [(5, 120)]) != before
    assert _digest(monkeypatch, [(4, 121)]) != before


def test_a_fingerprint_over_its_budget_never_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _digest(monkeypatch, None) != _digest(monkeypatch, None)
