"""The registry keeps its last snapshot only when the database is unreachable; any other error raises.

An error the registry does not expect (``actor_not_set`` from ``op_bind_scope``, a bug in a query) used to be
logged and swallowed, so a request bound against an old snapshot and nothing said why (chapter 13).
"""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    ProgrammingError,
    TimeoutError as PoolTimeoutError,
)

from src.services.projects.registry import ProjectRegistry


class _Source:
    """A registry source whose revision poll raises ``error``."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def read_revision(self) -> int:
        raise self.error

    def read_all(self):
        raise AssertionError('never reached')

    def read_one(self, slug: str):
        raise self.error


def _refresh(error: BaseException) -> ProjectRegistry:
    registry = ProjectRegistry(_Source(error))
    asyncio.run(registry.ensure_fresh())
    return registry


@pytest.mark.parametrize(
    'error',
    [
        ConnectionError('refused'),
        TimeoutError(),
        OperationalError('SELECT 1', {}, Exception('server closed the connection')),
        InterfaceError('SELECT 1', {}, Exception('connection is closed')),
        PoolTimeoutError('QueuePool limit reached'),
    ],
    ids=['connection', 'timeout', 'operational', 'interface', 'pool'],
)
def test_an_unreachable_database_keeps_the_snapshot_and_marks_it_stale(
    error: BaseException,
) -> None:
    registry = _refresh(error)
    assert registry.stale
    assert not registry.refreshed


@pytest.mark.parametrize(
    'error',
    [
        ProgrammingError('SELECT op_bind_scope()', {}, Exception('actor_not_set')),
        RuntimeError('a bug'),
        ValueError('a bad row'),
    ],
    ids=['actor_not_set', 'bug', 'bad_row'],
)
def test_any_other_error_raises(error: BaseException) -> None:
    with pytest.raises(type(error)):
        _refresh(error)
