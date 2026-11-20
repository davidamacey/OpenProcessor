"""A fresh install's ``default`` project gets its vector tables when bootstrap creates it, and an
existing row (made before the record store, or by another worker) is never given tables here."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import projects as repo
from src.services.projects import bootstrap


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fake_db(monkeypatch: pytest.MonkeyPatch, *, taken: bool) -> list[Any]:
    tables: list[Any] = []

    @asynccontextmanager
    async def _tx(_session: object, _why: str) -> AsyncIterator[None]:
        yield

    async def _create(_session: object, _new: object) -> str:
        if taken:
            raise repo.SlugTakenError('default')
        return 'row'

    async def _get(_session: object, _slug: str) -> str:
        return 'existing'

    async def _tables(record: Any) -> list[str]:
        tables.append(record)
        return []

    monkeypatch.setattr(bootstrap, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(bootstrap, 'deployment_tx', _tx)
    monkeypatch.setattr(bootstrap, 'create_with_default_spaces', _create)
    monkeypatch.setattr(repo, 'get_by_slug', _get)
    monkeypatch.setattr(bootstrap, 'record_from_row', lambda row: f'record:{row}')
    monkeypatch.setattr(bootstrap, 'create_vector_tables', _tables)
    return tables


@pytest.mark.asyncio
async def test_the_create_branch_creates_the_vector_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = _fake_db(monkeypatch, taken=False)
    assert await bootstrap.bootstrap_default_project() == 'record:row'  # type: ignore[comparison-overlap]
    assert tables == ['record:row']


@pytest.mark.asyncio
async def test_an_existing_default_project_is_given_no_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables = _fake_db(monkeypatch, taken=True)
    assert await bootstrap.bootstrap_default_project() == 'record:existing'  # type: ignore[comparison-overlap]
    assert tables == []
