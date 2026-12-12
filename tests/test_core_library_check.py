"""``core_library_problem``: what the API looks at in place of creating the ``core`` library.

The check reads as the application role (the one secret the API holds) and answers with the part
that is missing, so ``/ready`` can serve it. The database calls are replaced where the module looks
them up; the real path against PostgreSQL is in ``tests/test_core_library.py`` (db marker).
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.embedding_spaces import Target
from src.services import core_library
from src.services.core_encoder import install_encoder


# the suite-wide fixture replaces the module attribute; the real check is kept from import time
real_problem = core_library.core_library_problem


PROJECT_ID = 'p-core'


class _Session:
    def __init__(self, tables: set[str]) -> None:
        self._tables = tables

    async def execute(self, _statement: Any, params: dict[str, str]) -> Any:
        return SimpleNamespace(scalar_one=lambda: params['name'] in self._tables)


def _space(space_key: str) -> Any:
    return SimpleNamespace(space_key=space_key, target=Target.FRAME)


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    row: Any,
    primary: dict[Target, str | None] | None = None,
    tables: set[str] | None = None,
    live: list[Any] | None = None,
) -> None:
    encoder = install_encoder()
    wanted = {
        Target.FRAME: encoder.frame.space,
        Target.ITEM: encoder.crop.space,
        Target.BOX: encoder.crop.space,
        Target.VIDEO_FRAME: encoder.frame.space,
        Target.VIDEO_TRACK: encoder.crop.space,
    }
    keys = primary if primary is not None else wanted

    @asynccontextmanager
    async def session_scope() -> Any:
        yield _Session(tables if tables is not None else {'vec.t_frame'})

    async def get_by_slug(_session: Any, _slug: str) -> Any:
        return row

    async def get_primary_space(_session: Any, _project: Any, target: Target) -> Any:
        key = keys.get(target)
        return None if key is None else _space(key)

    async def list_spaces(_session: Any, _project: Any, *, live_only: bool) -> list[Any]:
        assert live_only
        return live if live is not None else [_space('pe_core_l14_336_v1')]

    monkeypatch.setattr(core_library, 'async_session_factory', lambda: session_scope)
    monkeypatch.setattr(core_library, 'deployment_tx', lambda session, _why: _Scope(session))
    monkeypatch.setattr(core_library.repo, 'get_by_slug', get_by_slug)
    monkeypatch.setattr(core_library.spaces_repo, 'get_primary_space', get_primary_space)
    monkeypatch.setattr(core_library.spaces_repo, 'list_spaces', list_spaces)
    monkeypatch.setattr(core_library.vector_ddl, 'qualified_of', lambda _key, _space: 'vec.t_frame')


class _Scope:
    def __init__(self, session: Any) -> None:
        self._session = session

    async def __aenter__(self) -> Any:
        return self._session

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _row(*, reserved: bool = True) -> Any:
    return SimpleNamespace(id=PROJECT_ID, lock_key=7, reserved=reserved)


@pytest.fixture(autouse=True)
def _never_the_vector_role(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.embedding_spaces import ddl

    def no_vector_role(*_a: Any, **_k: Any) -> None:
        raise AssertionError('the check must never open the op_vector pool')

    monkeypatch.setattr(ddl, 'new_vector_async_engine', no_vector_role)


def test_a_complete_core_has_no_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, row=_row())
    assert asyncio.run(real_problem()) is None


def test_a_missing_core_is_named_with_the_step_that_makes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, row=None)
    problem = asyncio.run(real_problem())
    assert problem is not None
    assert 'does not exist yet' in problem
    assert 'db-migrate' in problem


def test_a_person_project_with_the_slug_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, row=_row(reserved=False))
    problem = asyncio.run(real_problem())
    assert problem is not None
    assert 'made by a person' in problem


@pytest.mark.parametrize(
    'target', [Target.FRAME, Target.ITEM, Target.BOX, Target.VIDEO_FRAME, Target.VIDEO_TRACK]
)
def test_a_space_of_another_encoder_or_none_is_named(
    monkeypatch: pytest.MonkeyPatch, target: Target
) -> None:
    encoder = install_encoder()
    primary: dict[Target, str | None] = {
        Target.FRAME: encoder.frame.space,
        Target.ITEM: encoder.crop.space,
        Target.BOX: encoder.crop.space,
        Target.VIDEO_FRAME: encoder.frame.space,
        Target.VIDEO_TRACK: encoder.crop.space,
        target: None,
    }
    _install(monkeypatch, row=_row(), primary=primary)
    problem = asyncio.run(real_problem())
    assert problem is not None
    assert f'no primary space as its {target.value} space' in problem
    assert f'OP_CORE_ENCODER={encoder.key}' in problem


def test_a_live_space_without_its_vector_table_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, row=_row(), tables=set())
    problem = asyncio.run(real_problem())
    assert problem is not None
    assert 'no vector table vec.t_frame' in problem
