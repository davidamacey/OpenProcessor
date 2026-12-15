"""The cap of 200 rules holds under concurrent writers (audit L8): the count of the rules is read
under the library's rule lock (``lock_rules``, a transaction-level advisory lock), which a create
and an undo of a delete take before the count, so two writers cannot both see room for one rule.

The DB case is ``test_exclusion_surfaces.py::test_two_creates_at_the_cap_leave_200_rules``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from src.services.library import exclusions
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=3)


class _Count:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def scalar_one(self) -> int:
        return 0


class _Session:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    async def execute(self, *_a: Any, **_k: Any) -> _Count:
        self.calls.append('count')
        return _Count(self.calls)


def test_the_room_for_a_rule_is_read_under_the_rule_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def lock(_s: Any, project: uuid.UUID) -> None:
        assert project == PROJECT
        calls.append('lock')

    monkeypatch.setattr(exclusions, 'lock_rules', lock)
    asyncio.run(exclusions._check_room(fake_session(_Session(calls)), PROJECT))
    assert calls == ['lock', 'count']
