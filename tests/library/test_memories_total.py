"""``total`` of the memories list counts only the memories the list would serve: the ones with at least
one photo the eligibility passes now (INTERFACE section 7: a count never reveals hidden content). The
scenario against a database (every photo of the only memory archived) is in
``tests/library/test_memory_eligibility_db.py``."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_views as views
from src.schemas.curation.library_create import MemoriesQuery
from src.services.library.memories import detail
from src.services.library.memories.eligibility import Eligibility


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=9)
RULES = Eligibility(('s.first_rule', 's.second_rule'), {'xe_1': 11})


class FakeSession:
    def __init__(self, value: int) -> None:
        self.value = value
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.statements.append((str(statement), params))
        value = self.value
        return SimpleNamespace(scalar_one=lambda: value)


def test_the_count_probes_one_eligible_photo_per_memory_with_the_engines_conjuncts() -> None:
    session = FakeSession(3)
    counted = asyncio.run(
        views.total(
            session,  # type: ignore[arg-type]
            PROJECT,
            state='suggested',
            kind=None,
            stage='ready',
            where=RULES.where,
            params=RULES.params,
        )
    )
    assert counted == (3, False)
    ((sql, params),) = session.statements
    assert 'JOIN LATERAL' in sql
    assert 'AND s.first_rule AND s.second_rule' in sql
    assert sql.index('LIMIT 1') < sql.index('LIMIT :cap')
    assert params['xe_1'] == 11
    assert params['cap'] == views.TOTAL_CAP + 1


def test_a_count_past_the_cap_is_a_lower_bound() -> None:
    session = FakeSession(views.TOTAL_CAP + 1)
    counted = asyncio.run(
        views.total(session, PROJECT, state=None, kind=None, stage='ready', where=(), params={})  # type: ignore[arg-type]
    )
    assert counted == (views.TOTAL_CAP, True)


def _row(key: int) -> Any:
    return SimpleNamespace(
        entity_key=key,
        entity_id=uuid.UUID(int=key),
        kind='period',
        name=f'Memory {key}',
        subtitle=None,
        description=None,
        period_start=dt.date(2020, 1, key),
        period_end=dt.date(2020, 1, key + 1),
        mood=None,
        state='suggested',
        seen_at=None,
        stage='ready',
        n_new_photos=0,
    )


def test_the_list_counts_with_the_same_eligibility_it_filters_its_page_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def eligibility(_session: Any, _project: uuid.UUID) -> Eligibility:
        return RULES

    async def list_page(*_a: Any, **_k: Any) -> list[Any]:
        return [_row(1), _row(2)]

    async def counts(_s: Any, _p: Any, keys: list[int], where: Any, params: Any) -> dict[int, int]:
        seen['counts'] = (tuple(where), dict(params))
        return {1: 4}  # memory 2 has no eligible photo

    async def covers(_s: Any, _p: Any, keys: list[int], where: Any, params: Any) -> dict[int, int]:
        return {1: 100}

    async def pin(_s: Any, keys: list[int]) -> dict[int, str]:
        return {100: 'a' * 32}

    async def total(
        _s: Any, _p: Any, *, state: Any, kind: Any, stage: Any, where: Any, params: Any
    ) -> tuple[int, bool]:
        seen['total'] = (tuple(where), dict(params))
        return 1, False

    async def mark_seen(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(detail, 'eligibility', eligibility)
    monkeypatch.setattr(detail, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(detail.views, 'list_page', list_page)
    monkeypatch.setattr(detail.views, 'eligible_covers', covers)
    monkeypatch.setattr(detail.views, 'total', total)
    monkeypatch.setattr(detail.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(detail.photo_reads, 'pin_image_ids', pin)
    monkeypatch.setattr(detail.writes, 'mark_seen', mark_seen)
    answer = asyncio.run(detail.list_memories(None, PROJECT, MemoriesQuery(limit=10)))  # type: ignore[arg-type]
    assert [m.title for m in answer.memories] == ['Memory 1']
    assert answer.total == 1
    assert seen['total'] == seen['counts'] == (RULES.where, RULES.params)
