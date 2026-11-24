"""Two undos of one rule delete never both run (audit L9).

The status of the operation is read once outside the undo's transaction, so two requests can both
see ``written``. ``undo_rule_delete`` therefore reads the status again under a row lock and the
second request answers 409 ``already_undone`` instead of hitting the unique ``rule_id`` index (500).
The DB case (two undos at once) is ``test_exclusion_surfaces.py::
test_two_undos_of_one_delete_never_raise_a_server_error`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.library import exclusions


PROJECT = uuid.UUID(int=7)
OP = uuid.UUID(int=11)
PARAMS = {
    'rule': {
        'rule_id': str(uuid.UUID(int=5)),
        'subject_kind': 'class',
        'subject': {'class_name': 'car'},
        'level': 'hide',
        'enabled': True,
        'note': None,
        'revision': 1,
    },
    'photo_keys': [],
    'n_photos': 0,
}


@contextlib.asynccontextmanager
async def _tx(_s: object, _p: object) -> Any:
    yield


class _Session:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    async def execute(self, *_a: Any, **_k: Any) -> Any:
        self.calls.append('insert')
        return None


def _stub(monkeypatch: pytest.MonkeyPatch, status: str | None, calls: list[str]) -> None:
    async def lock_status(_s: object, project: uuid.UUID, op_id: uuid.UUID) -> str | None:
        assert (project, op_id) == (PROJECT, OP)
        calls.append('status')
        return status

    async def lock_photos(_s: object, keys: list[int]) -> list[int]:
        calls.append('photos')
        return keys

    async def room(_s: object, _p: object) -> None:
        calls.append('room')

    async def save(*_a: Any, **_k: Any) -> None:
        calls.append('save')

    monkeypatch.setattr(exclusions, 'project_tx', _tx)
    monkeypatch.setattr(exclusions, 'lock_label_operation_status', lock_status)
    monkeypatch.setattr(exclusions, 'lock_photos', lock_photos)
    monkeypatch.setattr(exclusions, '_check_room', room)
    monkeypatch.setattr(exclusions, 'save_label_operation', save)


def test_an_undo_that_lost_the_race_answers_the_conflict_and_inserts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _stub(monkeypatch, 'undone', calls)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(
            exclusions.undo_rule_delete(_Session(calls), PROJECT, OP, PARAMS)  # type: ignore[arg-type]
        )
    assert (raised.value.status_code, raised.value.detail['error']) == (409, 'already_undone')
    assert calls == ['status']


def test_an_undo_of_a_written_delete_runs_after_it_took_the_status_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _stub(monkeypatch, 'written', calls)
    asyncio.run(
        exclusions.undo_rule_delete(_Session(calls), PROJECT, OP, PARAMS)  # type: ignore[arg-type]
    )
    assert calls == ['status', 'photos', 'room', 'insert', 'save']
