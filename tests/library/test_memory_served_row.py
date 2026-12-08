"""A memory fetched by its id is refused (404) when it is about a person a rule keeps out, or about a group with one
(``knowledge_graph_plan.md`` section 11, rule 3: the same rule the lists apply). The reads are replaced; the statement
is ``tests/storage/test_memory_excluded_subject_offline.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, cast

import pytest

from src.services.library.memories import served_row


PROJECT = uuid.UUID(int=5)
MEMORY = uuid.UUID(int=6)


class _Tx:
    def __init__(self, *_a: Any) -> None: ...

    async def __aenter__(self) -> None: ...

    async def __aexit__(self, *_a: Any) -> None: ...


def test_the_row_is_read_with_the_persons_a_rule_keeps_out(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def excluded(*_a: Any) -> frozenset[int]:
        return frozenset({4, 9})

    async def row(_s: Any, _p: Any, memory: Any, keep_out: Any) -> str:
        seen.append((memory, set(keep_out)))
        return 'row'

    monkeypatch.setattr(served_row, 'excluded_persons', excluded)
    monkeypatch.setattr(served_row, 'project_tx', _Tx)
    monkeypatch.setattr(served_row.views, 'memory_row', row)
    got: Any = asyncio.run(served_row.served_row(cast('Any', None), PROJECT, MEMORY))
    assert got == 'row'
    assert seen == [(MEMORY, {4, 9})]


def test_a_rule_that_cannot_be_read_refuses_instead_of_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(*_a: Any) -> frozenset[int]:
        msg = 'rules unreadable'
        raise RuntimeError(msg)

    monkeypatch.setattr(served_row, 'excluded_persons', broken)
    with pytest.raises(RuntimeError, match='unreadable'):
        asyncio.run(served_row.served_row(cast('Any', None), PROJECT, MEMORY))


def test_the_memory_page_and_the_candidates_answer_404_for_a_memory_the_row_read_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.core.exceptions import RequestRejectedError
    from src.services.library.memories import detail

    seen: list[Any] = []

    async def eligibility(*_a: Any) -> Any:
        return SimpleNamespace(excluded_persons=frozenset({4}))

    async def refused(_s: Any, _p: Any, _memory: Any, keep_out: Any) -> None:
        seen.append(set(keep_out))

    async def scope(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(project_id=PROJECT)

    monkeypatch.setattr(detail, 'eligibility', eligibility)
    monkeypatch.setattr(detail, 'project_tx', _Tx)
    monkeypatch.setattr(detail.views, 'memory_row', refused)
    monkeypatch.setattr(detail.query, 'library_scope', scope)
    monkeypatch.setattr(
        detail.query, 'build', lambda *_a, **_k: SimpleNamespace(where=(), params={})
    )
    for call in (
        detail.get_memory(cast('Any', None), PROJECT, str(MEMORY)),
        detail.candidates(cast('Any', None), PROJECT, str(MEMORY), None, 10),
    ):
        with pytest.raises(RequestRejectedError) as raised:
            asyncio.run(call)
        assert raised.value.status_code == 404
    assert seen == [{4}, {4}]
