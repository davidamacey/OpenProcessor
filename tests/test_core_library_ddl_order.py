"""``ensure_core_library`` makes the vector tables of a switched encoder after the space swap has
committed, never inside it (offline: every database step is a recorder).

The swap bumps ``projects.config_epoch``: an ``UPDATE`` of ``projects`` holds ``ROW EXCLUSIVE`` on it
until commit. ``CREATE TABLE ... REFERENCES projects`` (the vector table's project key) needs
``SHARE ROW EXCLUSIVE`` on ``projects``, which conflicts with it
(https://www.postgresql.org/docs/18/explicit-locking.html, table-level lock conflicts). The table
is made on the ``op_vector`` connection, a different session from the swap, so run inside the swap's
transaction it waits for the lock its own caller holds until ``lock_timeout`` ends the switch.
"""

from __future__ import annotations

import asyncio
import contextlib
import types
import uuid
from typing import TYPE_CHECKING, Any

from src.services import core_library


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest

_SWAP = 'align the core library'
_TABLES = 'create the core library vector tables'


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def test_the_vector_tables_are_made_after_the_space_swap_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    record: Any = types.SimpleNamespace(id=uuid.uuid4(), lock_key=7)

    @contextlib.asynccontextmanager
    async def tx(session: Any, reason: str) -> AsyncIterator[Any]:
        events.append(f'begin {reason}')
        yield session
        events.append(f'commit {reason}')

    async def lock(_session: Any) -> None:
        events.append('lock')

    async def create_or_read(_encoder: Any) -> Any:
        return object()

    async def versions(_session: Any, _encoder: Any) -> dict[str, Any]:
        return {}

    async def align(*_args: Any) -> None:
        events.append('swap spaces')

    async def list_spaces(*_args: Any, **_kwargs: Any) -> list[str]:
        return ['space']

    async def create_tables(lock_key: int, spaces: list[str]) -> list[str]:
        assert (lock_key, spaces) == (7, ['space'])
        events.append('create tables')
        return []

    monkeypatch.setattr(core_library, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(core_library, 'deployment_tx', tx)
    monkeypatch.setattr(core_library, 'install_encoder', lambda: object())
    monkeypatch.setattr(core_library, '_create_or_read', create_or_read)
    monkeypatch.setattr(core_library, 'record_from_row', lambda _row: record)
    monkeypatch.setattr(core_library.core_repo, 'lock_core_ensure', lock)
    monkeypatch.setattr(core_library, 'versions_of_encoder', versions)
    monkeypatch.setattr(core_library, '_align_spaces', align)
    monkeypatch.setattr(core_library.spaces_repo, 'list_spaces', list_spaces)
    monkeypatch.setattr(core_library, 'create_space_tables', create_tables)

    assert asyncio.run(core_library.ensure_core_library()) is record
    assert events == [
        f'begin {_SWAP}',
        'lock',
        'swap spaces',
        f'commit {_SWAP}',
        f'begin {_TABLES}',
        'lock',
        'create tables',
        f'commit {_TABLES}',
    ]
