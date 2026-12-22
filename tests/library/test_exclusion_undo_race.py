"""The undo of a rule delete: one at a time (audit L9) and from the live claims (audit L5).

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
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)
OP = uuid.UUID(int=11)
RULE_ID = uuid.UUID(int=5)
PARAMS = {
    'rule': {
        'rule_id': str(RULE_ID),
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
        calls.append(f'photos {keys}')
        return keys

    async def live(_s: object, rule_id: str) -> list[int]:
        assert str(rule_id) == str(RULE_ID)
        calls.append('claims')
        return [3, 4]

    async def room(_s: object, _p: object) -> None:
        calls.append('room')

    async def rules(_s: object, project: uuid.UUID) -> None:
        assert project == PROJECT
        calls.append('rules')

    monkeypatch.setattr(exclusions, 'lock_rules', rules)

    async def save(*_a: Any, **_k: Any) -> None:
        calls.append('save')

    monkeypatch.setattr(exclusions, 'project_tx', _tx)
    monkeypatch.setattr(exclusions, 'lock_label_operation_status', lock_status)

    async def store(_s: object, _p: object, _keys: list[int]) -> None:
        calls.append('fold')

    monkeypatch.setattr(exclusions, 'live_decision_photos', live)
    monkeypatch.setattr(exclusions, 'store_photo_states', store)
    monkeypatch.setattr(exclusions, 'lock_photos', lock_photos)
    monkeypatch.setattr(exclusions, '_check_room', room)
    monkeypatch.setattr(exclusions, 'save_label_operation', save)

    async def phone_marks(_s: object, project: uuid.UUID, changes: list[Any]) -> None:
        assert project == PROJECT
        calls.append(f'phone marks {[(c["rule_id"], c["old"]) for c in changes]}')

    monkeypatch.setattr(exclusions.marks_job, 'start_rule_marks', phone_marks)


def test_an_undo_that_lost_the_race_answers_the_conflict_and_inserts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _stub(monkeypatch, 'undone', calls)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(exclusions.undo_rule_delete(fake_session(_Session(calls)), PROJECT, OP, PARAMS))
    assert (raised.value.status_code, raised.value.detail['error']) == (409, 'already_undone')
    assert calls == ['rules', 'status']


def test_an_undo_of_a_written_delete_runs_after_it_took_the_status_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _stub(monkeypatch, 'written', calls)
    asyncio.run(exclusions.undo_rule_delete(fake_session(_Session(calls)), PROJECT, OP, PARAMS))
    # the rule lock before any photo lock: a switch to drop holds it while it waits for the writers
    assert calls == [
        'rules',
        'status',
        'claims',
        'photos [3, 4]',
        'room',
        'insert',
        'fold',
        'save',
        f'phone marks {[(str(RULE_ID), None)]}',
    ]


def test_an_undo_refolds_the_photos_of_the_live_claims_not_the_list_stored_at_the_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit L5: a decision made while the delete ran is in no stored list; its claim is."""
    calls: list[str] = []
    _stub(monkeypatch, 'written', calls)
    folded: list[list[int]] = []

    async def store(_s: object, _p: object, keys: list[int]) -> None:
        folded.append(keys)

    monkeypatch.setattr(exclusions, 'store_photo_states', store)
    stored = {**PARAMS, 'photo_keys': [99], 'n_photos': 1}
    n = asyncio.run(exclusions.undo_rule_delete(fake_session(_Session(calls)), PROJECT, OP, stored))
    assert (n, folded) == (2, [[3, 4]])
