"""The policy of text on an object: modes, the ceiling, no row, a stale revision (offline).

The database is replaced by two stand-ins (the row read and the row write); the row-level writes are
proved against PostgreSQL by ``tests/db/test_identity_text_policy.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic import ValidationError

from src.db.repos.identity_text_policies import PolicyRevisionConflictError, PolicyRow
from src.schemas.curation.library_identity_text import IdentityTextPolicyUpdate
from src.services.curation import identity_text_policy as service


PROJECT = uuid.UUID(int=1)


@asynccontextmanager
async def _tx(_session: object, _project: uuid.UUID) -> Any:
    yield


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'row': None, 'rows': {}, 'puts': []}

    async def read(_session: object, project: uuid.UUID) -> PolicyRow | None:
        return state['rows'].get(project, state['row'])

    async def put(_session: object, project: uuid.UUID, **kwargs: Any) -> PolicyRow:
        state['puts'].append({'project': project, **kwargs})
        if state.get('conflict') is not None:
            raise PolicyRevisionConflictError(state['conflict'])
        return PolicyRow(
            kwargs['mode'], kwargs['raw_retention_days'], kwargs['expected_revision'] + 1
        )

    monkeypatch.setattr(service, 'project_tx', _tx)
    monkeypatch.setattr(service, 'read_policy', read)
    monkeypatch.setattr(service, 'put_policy', put)
    return state


def update(mode: str, revision: int = 0) -> IdentityTextPolicyUpdate:
    return IdentityTextPolicyUpdate(mode=mode, expected_revision=revision)


@pytest.mark.asyncio
async def test_a_project_with_no_row_reads_as_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'raw')
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.mode, policy.effective_mode, policy.revision) == ('raw', 'raw', 0)
    assert policy.modes_offered == ['off', 'raw']


@pytest.mark.asyncio
async def test_a_project_with_no_row_under_an_off_ceiling_is_effectively_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.mode, policy.effective_mode, policy.revision) == ('raw', 'off', 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ceiling', 'mode', 'effective'),
    [('raw', 'raw', 'raw'), ('raw', 'off', 'off'), ('off', 'off', 'off')],
)
async def test_the_effective_mode_is_the_lower_of_mode_and_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    stand_ins: dict[str, Any],
    ceiling: str,
    mode: str,
    effective: str,
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', ceiling)
    stand_ins['row'] = PolicyRow(mode, None, 4)
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.mode, policy.ceiling, policy.effective_mode) == (mode, ceiling, effective)


@pytest.mark.asyncio
async def test_a_stored_raw_under_an_off_ceiling_is_effectively_off(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    stand_ins['row'] = PolicyRow('raw', None, 2)
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert policy.mode == 'raw'
    assert policy.effective_mode == 'off'


@pytest.mark.asyncio
async def test_a_mode_above_the_ceiling_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    with pytest.raises(service.PolicyRefusedError) as raised:
        await service.change_policy(None, PROJECT, update('raw'))  # type: ignore[arg-type]
    assert (raised.value.status, raised.value.code) == (422, 'identity_text_mode_above_ceiling')
    assert stand_ins['puts'] == []


@pytest.mark.asyncio
async def test_raw_to_off_is_one_write_that_carries_the_revision(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'raw')
    policy = await service.change_policy(None, PROJECT, update('off', revision=3))  # type: ignore[arg-type]
    assert policy.mode == 'off'
    assert policy.revision == 4
    assert [p['expected_revision'] for p in stand_ins['puts']] == [3]


@pytest.mark.asyncio
async def test_a_stale_revision_is_a_409_naming_the_current_one(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'raw')
    stand_ins['conflict'] = 7
    with pytest.raises(service.PolicyRefusedError) as raised:
        await service.change_policy(None, PROJECT, update('raw', revision=2))  # type: ignore[arg-type]
    assert (raised.value.status, raised.value.code) == (409, 'revision_conflict')
    assert '7' in str(raised.value)


SOURCE, TARGET = uuid.UUID(int=10), uuid.UUID(int=11)


@pytest.mark.asyncio
async def test_a_clone_copies_the_mode_and_the_retention_to_a_target_with_no_row(
    stand_ins: dict[str, Any],
) -> None:
    stand_ins['rows'][SOURCE] = PolicyRow('raw', 90, 5)
    assert await service.clone_policy(None, SOURCE, TARGET) is True  # type: ignore[arg-type]
    (put,) = stand_ins['puts']
    assert (put['project'], put['mode'], put['raw_retention_days']) == (TARGET, 'raw', 90)
    assert put['expected_revision'] == 0


@pytest.mark.asyncio
async def test_a_clone_over_a_target_row_carries_the_targets_revision(
    stand_ins: dict[str, Any],
) -> None:
    stand_ins['rows'][SOURCE] = PolicyRow('off', None, 2)
    stand_ins['rows'][TARGET] = PolicyRow('raw', 30, 6)
    await service.clone_policy(None, SOURCE, TARGET)  # type: ignore[arg-type]
    assert stand_ins['puts'][0]['expected_revision'] == 6


@pytest.mark.asyncio
async def test_a_source_with_no_row_leaves_the_target_without_one(
    stand_ins: dict[str, Any],
) -> None:
    assert await service.clone_policy(None, SOURCE, TARGET) is False  # type: ignore[arg-type]
    assert stand_ins['puts'] == []


@pytest.mark.parametrize('mode', ['keyed', 'RAW', '', 'hash'])
def test_any_other_mode_value_is_a_422_of_the_wire_model(mode: str) -> None:
    with pytest.raises(ValidationError):
        update(mode)
