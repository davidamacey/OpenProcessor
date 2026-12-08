"""``src.services.backup.command_line``: the targets and points the backup scripts read, in one deployment
transaction each, behind the service (a script may not open one itself)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy.exc import IntegrityError

from src.services.backup import command_line


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reasons: list[str] = []

    @asynccontextmanager
    async def tx(_session: object, reason: str) -> AsyncIterator[None]:
        reasons.append(reason)
        yield

    monkeypatch.setattr(command_line, 'async_session_factory', lambda: lambda: _Session())
    monkeypatch.setattr(command_line, 'deployment_tx', tx)
    return reasons


def test_each_read_opens_one_deployment_transaction_and_answers_the_rows(
    opened: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def list_all(_s: Any) -> list[str]:
        return ['local']

    async def estimates(_s: Any) -> dict[str, int]:
        return {'photos': 3}

    monkeypatch.setattr(command_line.targets_repo, 'list_all', list_all)
    monkeypatch.setattr(command_line.runs_repo, 'table_estimates', estimates)

    listed: Any = asyncio.run(command_line.list_targets())
    with_counts: Any = asyncio.run(command_line.targets_and_estimates(with_estimates=True))
    without: Any = asyncio.run(command_line.targets_and_estimates(with_estimates=False))
    assert listed == ['local']
    assert with_counts == (['local'], {'photos': 3})
    assert without == (['local'], {})
    assert len(opened) == 3
    assert all('deployment-wide' in reason for reason in opened)


def test_a_taken_name_is_a_named_error_not_a_database_error(
    opened: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def insert(*_a: Any) -> None:
        raise IntegrityError('INSERT', {}, Exception('uq_backup_targets_name'))

    monkeypatch.setattr(command_line.targets_repo, 'insert', insert)
    with pytest.raises(command_line.TargetNameTakenError):
        asyncio.run(command_line.add_target('local', 'local', '/backup/local/repository'))
    assert opened


def test_the_newest_point_is_the_first_of_the_page_or_none(
    opened: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pages: list[list[str]] = [['a', 'b'], []]

    async def points_page(_s: Any, key: int, after: int, limit: int) -> list[str]:
        assert (key, limit) == (7, 1)
        return pages.pop(0)

    monkeypatch.setattr(command_line.runs_repo, 'points_page', points_page)
    first: Any = asyncio.run(command_line.newest_point(7))
    second: Any = asyncio.run(command_line.newest_point(7))
    assert first == 'a'
    assert second is None
