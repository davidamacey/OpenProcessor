"""A send applies the exclusion rules again when it copies a page (audit L6, INTERFACE section 7:
created outputs obey the rules as they are when served). The photo keys travel in the job's
parameters, so a rule enabled between the request and the copy is applied by the page step: the
job's selection carries the library's created clauses (``still_sendable``), a photo they no longer
keep is not copied, and it is counted as left out by the rules.

The DB case is ``test_send_to_project_exclusions.py::test_a_rule_enabled_after_the_request_is_applied_at_the_copy``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_trash
from src.services.library import send_to_project
from src.services.projects.combine import source
from src.services.projects.combine.selection import SendSelection
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest

PROJECT = uuid.UUID(int=3)


def _selection(kept: list[int]) -> SendSelection:
    async def keep(_s: Any, project: uuid.UUID, keys: Sequence[int]) -> list[int]:
        assert project == PROJECT
        return [k for k in keys if k in kept]

    return SendSelection((1, 2, 3), include_items=False, existing_target=True, keep=keep)


def _rows(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    asked: list[Any] = []

    async def rows_of(_s: Any, _p: Any, keys: Sequence[int]) -> list[Any]:
        asked.append(list(keys))
        return [SimpleNamespace(photo_key=k) for k in keys]

    monkeypatch.setattr(source.combine_reads, 'source_photo_rows_of', rows_of)
    return asked


def test_a_page_reads_only_the_keys_the_rules_still_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _rows(monkeypatch)
    rows, last, exhausted, left_out = asyncio.run(
        source._photo_rows(fake_session(), PROJECT, (0, 10), _selection([1, 3]))
    )
    assert ([r.photo_key for r in rows], last, exhausted, left_out) == ([1, 3], 3, True, 1)
    assert asked == [[1, 3]]


def test_a_page_the_rules_take_whole_is_read_past_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _rows(monkeypatch)
    page = asyncio.run(
        source._read(fake_session(), PROJECT, 'lib', (0, 10), 'all', False, _selection([]))
    )
    assert (page.photos, page.last_key, page.exhausted, page.n_left_out_by_rules) == (
        (),
        3,
        True,
        3,
    )
    assert asked == []


def test_the_send_job_carries_the_created_clauses_of_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    async def job(ctx: Any, *, keep: Any = None) -> dict[str, Any]:
        seen.append((ctx, keep))
        return {}

    monkeypatch.setattr(send_to_project, 'run_send_job', job)
    ctx = SimpleNamespace(params={'send': _selection([]).to_params()})
    asyncio.run(send_to_project.run_library_send(fake_job_context(ctx)))
    assert seen == [(ctx, send_to_project.still_sendable)]


def test_still_sendable_keeps_what_the_created_clauses_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scope(_s: Any, project: uuid.UUID, *, positions: bool) -> str:
        return f'scope:{project}:{positions}'

    async def created(_s: Any, scope: str, keys: Sequence[int]) -> list[int]:
        return [k for k in keys if k != 2] if scope == f'scope:{PROJECT}:False' else []

    async def none_trashed(_s: Any, _p: uuid.UUID, _keys: Sequence[int]) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(send_to_project.query, 'library_scope', scope)
    monkeypatch.setattr(send_to_project, 'created_photo_keys', created)
    monkeypatch.setattr(library_trash, 'trashed_at_of', none_trashed)
    monkeypatch.setattr(library_trash, 'hidden_of', _hidden(set()))
    assert asyncio.run(send_to_project.still_sendable(fake_session(), PROJECT, [1, 2, 3])) == [1, 3]


def _hidden(now: set[int]) -> Any:
    async def hidden_of(_s: Any, _p: uuid.UUID, keys: Sequence[int]) -> set[int]:
        return now & set(keys)

    return hidden_of


def test_a_photo_hidden_after_the_request_stays_and_one_named_while_hidden_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scope(_s: Any, _p: uuid.UUID, *, positions: bool) -> str:
        return 'scope'

    async def created(_s: Any, _scope: str, keys: Sequence[int]) -> list[int]:
        return list(keys)

    async def none_trashed(_s: Any, _p: uuid.UUID, _keys: Sequence[int]) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(send_to_project.query, 'library_scope', scope)
    monkeypatch.setattr(send_to_project, 'created_photo_keys', created)
    monkeypatch.setattr(library_trash, 'trashed_at_of', none_trashed)
    monkeypatch.setattr(library_trash, 'hidden_of', _hidden({2, 3}))
    kept: list[Any] = []

    async def job(_ctx: Any, *, keep: Any = None) -> dict[str, Any]:
        kept.append(await keep(fake_session(), PROJECT, [1, 2, 3]))
        return {}

    monkeypatch.setattr(send_to_project, 'run_send_job', job)
    asked = SendSelection((1, 2, 3), include_items=False, existing_target=True, hidden_keys=(2,))
    assert SendSelection.from_params(asked.to_params()) == asked
    ctx = SimpleNamespace(params={'send': asked.to_params()})
    asyncio.run(send_to_project.run_library_send(fake_job_context(ctx)))
    assert kept == [[1, 2]]
