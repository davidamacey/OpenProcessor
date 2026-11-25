"""A created output never shows a photo a person removed from view: the timeline keeps a photo only when
the exclusion rules allow it (``created_photo_keys``) and it is neither in the trash nor hidden (an
archived photo stays). The visible base is the library filter's own: the default list or the archive
list (``visibility_clause``), not a second hand-written clause."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import memory_timeline_reads as reads
from src.services.library import timelines


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=3)


def test_the_shown_statement_is_the_default_list_or_the_archive_list_of_the_filter() -> None:
    text = str(reads.SHOWN_SQL)
    assert f'({visibility_clause("default")}) OR ({visibility_clause("archived")})' in text
    assert 's.photo_key = ANY(' in text


def test_a_photo_is_eligible_when_the_rules_allow_it_and_it_is_not_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def scope(*_a: Any, **_k: Any) -> str:
        return 'scope'

    async def by_rules(_session: Any, _scope: Any, keys: list[int]) -> list[int]:
        seen['rules'] = keys
        return [k for k in keys if k != 2]

    async def shown(_session: Any, _project: Any, keys: list[int]) -> list[int]:
        seen['shown'] = keys
        return [k for k in keys if k != 3]

    monkeypatch.setattr(timelines.query, 'library_scope', scope)
    monkeypatch.setattr(timelines, 'created_photo_keys', by_rules)
    monkeypatch.setattr(timelines.reads, 'shown_photo_keys', shown)
    kept = asyncio.run(timelines.eligible_photo_keys(None, PROJECT, [1, 2, 3, 4]))  # type: ignore[arg-type]
    assert kept == {1, 4}
    assert seen['rules'] == [1, 2, 3, 4]
    assert seen['shown'] == [1, 3, 4]
