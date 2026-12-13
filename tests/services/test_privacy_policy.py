"""The privacy settings: modes, the ceiling, no row, display actions, a stale revision (offline).

The database is replaced by stand-ins (the row read and the row write); the row-level writes are
proved against PostgreSQL by ``tests/db/test_privacy_policy_db.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos.privacy_policies import PolicyRevisionConflictError, PolicyRow
from src.domain import redaction
from src.domain.privacy_display import PrivacyValues
from src.schemas.curation.privacy import PrivacyUpdate, SurfaceActions
from src.services.curation import privacy_policy as service
from src.services.system_capabilities import PlateTextStatus


PROJECT = uuid.UUID(int=1)
JOB = uuid.UUID(int=99)


@asynccontextmanager
async def _tx(_session: object, _project: uuid.UUID) -> Any:
    yield


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'row': None,
        'rows': {},
        'puts': [],
        'library': True,
        'starts': [],
        'available': True,
        'passes': [],
        'video_passes': [],
        'faces_enabled': True,
    }

    async def read(_session: object, project: uuid.UUID) -> PolicyRow | None:
        return state['rows'].get(project, state['row'])

    async def put(_session: object, project: uuid.UUID, **kwargs: Any) -> PolicyRow:
        state['puts'].append({'project': project, **kwargs})
        if state.get('conflict') is not None:
            raise PolicyRevisionConflictError(state['conflict'])
        return PolicyRow(
            kwargs['plate_mode'],
            kwargs['raw_retention_days'],
            kwargs['expected_revision'] + 1,
            kwargs['actions'],
        )

    async def is_library(_session: object, _project: uuid.UUID) -> bool:
        return state['library']

    async def start(_session: object, kind: str, project: uuid.UUID, **kwargs: Any) -> Any:
        state['starts'].append((kind, project, kwargs))
        if state.get('busy'):
            raise RequestRejectedError(409, {'error': 'job_busy', 'message': 'a text job runs'})
        return SimpleNamespace(job=SimpleNamespace(id=JOB))

    async def passes(project: uuid.UUID, revision: int) -> bool:
        state['passes'].append((project, revision))
        if state.get('pass_error') is not None:
            raise state['pass_error']
        return True

    async def video_passes(project: uuid.UUID, revision: int) -> bool:
        state['video_passes'].append((project, revision))
        if state.get('video_pass_error') is not None:
            raise state['video_pass_error']
        return True

    async def values(_session: object, _project: uuid.UUID) -> Any:
        return SimpleNamespace(faces_enabled=state['faces_enabled'])

    async def status() -> PlateTextStatus:
        state['status_reads'] = state.get('status_reads', 0) + 1
        return PlateTextStatus(
            state['available'],
            None if state['available'] else 'model_not_built',
            'install it',
            'pair',
        )

    monkeypatch.setattr(service, 'plate_text_status', status)
    monkeypatch.setattr(service, 'project_tx', _tx)
    monkeypatch.setattr(service, 'project_is_library', is_library)
    monkeypatch.setattr(service, 'start_job', start)
    monkeypatch.setattr(service, 'read_policy', read)
    monkeypatch.setattr(service, 'put_policy', put)
    monkeypatch.setattr(service, 'read_values', values)
    monkeypatch.setattr(service.plate_job, 'start_for_mode_on', passes)
    monkeypatch.setattr(service.objects_job, 'start_for_mode_on', video_passes)
    return state


SHOW = SurfaceActions(in_app='show', shares='show', exports='show')


def update(
    mode: str,
    revision: int = 0,
    *,
    faces: SurfaceActions = SHOW,
    plates: SurfaceActions = SHOW,
) -> PrivacyUpdate:
    return PrivacyUpdate(plate_mode=mode, faces=faces, plates=plates, expected_revision=revision)


@pytest.mark.asyncio
async def test_a_project_with_no_row_reads_as_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.plate_mode, policy.effective_mode, policy.revision) == ('raw', 'raw', 0)
    assert policy.modes_offered == ['off', 'raw']


@pytest.mark.asyncio
async def test_the_settings_say_whether_this_build_covers_what_leaves_the_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (await service.get_policy(None, PROJECT)).outbound_covers is False  # type: ignore[arg-type]
    monkeypatch.setattr(redaction, 'OUTBOUND_COVERS_ENABLED', True)
    assert (await service.get_policy(None, PROJECT)).outbound_covers is True  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_project_with_no_row_under_an_off_ceiling_is_effectively_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.plate_mode, policy.effective_mode, policy.revision) == ('raw', 'off', 0)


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
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', ceiling)
    stand_ins['row'] = PolicyRow(mode, None, 4)
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert (policy.plate_mode, policy.ceiling, policy.effective_mode) == (mode, ceiling, effective)


@pytest.mark.asyncio
async def test_a_stored_raw_under_an_off_ceiling_is_effectively_off(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    stand_ins['row'] = PolicyRow('raw', None, 2)
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert policy.plate_mode == 'raw'
    assert policy.effective_mode == 'off'


@pytest.mark.asyncio
async def test_a_mode_above_the_ceiling_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    with pytest.raises(service.PolicyRefusedError) as raised:
        await service.change_policy(None, PROJECT, update('raw'))  # type: ignore[arg-type]
    assert (raised.value.status, raised.value.code) == (422, 'plate_text_mode_above_ceiling')
    assert stand_ins['puts'] == []


@pytest.mark.asyncio
async def test_raw_to_off_is_one_write_that_carries_the_revision(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    policy = await service.change_policy(None, PROJECT, update('off', revision=3))  # type: ignore[arg-type]
    assert policy.plate_mode == 'off'
    assert policy.revision == 4
    assert [p['expected_revision'] for p in stand_ins['puts']] == [3]


@pytest.mark.asyncio
async def test_a_stale_revision_is_a_409_naming_the_current_one(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['conflict'] = 7
    with pytest.raises(service.PolicyRefusedError) as raised:
        await service.change_policy(None, PROJECT, update('raw', revision=2))  # type: ignore[arg-type]
    assert (raised.value.status, raised.value.code) == (409, 'revision_conflict')
    assert '7' in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize('before', [None, PolicyRow('raw', None, 3)])
async def test_a_library_turned_off_queues_its_purge_and_names_the_job(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any], before: PolicyRow | None
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = before
    policy = await service.change_policy(
        None,  # type: ignore[arg-type]
        PROJECT,
        update('off', revision=0 if before is None else before.revision),
    )
    (start,) = stand_ins['starts']
    assert start[:2] == ('plate_text_purge', PROJECT)
    assert start[2] == {'requested_by': 'api'}
    assert policy.purge_job_id == str(JOB)
    assert policy.effective_mode == 'off'


@pytest.mark.asyncio
async def test_turning_plates_back_on_starts_the_video_pass_too_with_the_same_revision(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('off', None, 4)
    await service.change_policy(None, PROJECT, update('raw', revision=4))  # type: ignore[arg-type]
    assert stand_ins['video_passes'] == [(PROJECT, 5)]


@pytest.mark.asyncio
async def test_a_plate_pass_that_cannot_start_does_not_stop_the_video_pass(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('off', None, 4)
    stand_ins['pass_error'] = RequestRejectedError(503, {'error': 'queue_unavailable'})
    await service.change_policy(None, PROJECT, update('raw', revision=4))  # type: ignore[arg-type]
    assert stand_ins['video_passes'] == [(PROJECT, 5)]


@pytest.mark.asyncio
async def test_a_video_pass_that_cannot_start_leaves_the_write_in_place(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('off', None, 4)
    stand_ins['video_pass_error'] = RequestRejectedError(503, {'error': 'queue_unavailable'})
    policy = await service.change_policy(None, PROJECT, update('raw', revision=4))  # type: ignore[arg-type]
    assert policy.plate_mode == 'raw'
    assert stand_ins['passes'] == [(PROJECT, 5)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ceiling', 'before', 'mode', 'library'),
    [
        ('raw', PolicyRow('raw', None, 1), 'raw', True),  # stays raw
        ('raw', PolicyRow('off', None, 1), 'off', True),  # was already off
        ('off', PolicyRow('raw', None, 1), 'off', True),  # the ceiling made it off already
        ('raw', PolicyRow('raw', None, 1), 'off', False),  # a workspace is purged by the command
        ('raw', PolicyRow('off', None, 1), 'raw', True),  # loosening queues no purge
    ],
)
async def test_nothing_is_queued_unless_a_library_turns_to_off(
    monkeypatch: pytest.MonkeyPatch,
    stand_ins: dict[str, Any],
    ceiling: str,
    before: PolicyRow,
    mode: str,
    library: bool,
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', ceiling)
    stand_ins['row'], stand_ins['library'] = before, library
    policy = await service.change_policy(None, PROJECT, update(mode, revision=1))  # type: ignore[arg-type]
    assert stand_ins['starts'] == []
    assert policy.purge_job_id is None


@pytest.mark.asyncio
async def test_a_busy_text_job_leaves_the_write_in_place_and_no_job_named(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['busy'] = True
    policy = await service.change_policy(None, PROJECT, update('off'))  # type: ignore[arg-type]
    assert policy.plate_mode == 'off'
    assert policy.purge_job_id is None
    assert len(stand_ins['puts']) == 1
    assert len(stand_ins['starts']) == 1


@pytest.mark.asyncio
async def test_a_refused_write_queues_nothing(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['conflict'] = 7
    with pytest.raises(service.PolicyRefusedError):
        await service.change_policy(None, PROJECT, update('off', revision=2))  # type: ignore[arg-type]
    assert stand_ins['starts'] == []


SOURCE, TARGET = uuid.UUID(int=10), uuid.UUID(int=11)


@pytest.mark.asyncio
async def test_a_clone_copies_the_mode_and_the_retention_to_a_target_with_no_row(
    stand_ins: dict[str, Any],
) -> None:
    stand_ins['rows'][SOURCE] = PolicyRow('raw', 90, 5)
    assert await service.clone_policy(None, SOURCE, TARGET) is True  # type: ignore[arg-type]
    (put,) = stand_ins['puts']
    assert (put['project'], put['plate_mode'], put['raw_retention_days']) == (TARGET, 'raw', 90)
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


@pytest.mark.asyncio
async def test_a_library_cannot_turn_plate_reading_on_without_the_detector(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['available'] = False
    with pytest.raises(service.PolicyRefusedError) as raised:
        await service.change_policy(None, PROJECT, update('raw'))  # type: ignore[arg-type]
    assert (raised.value.status, raised.value.code) == (409, 'plate_text_unavailable')
    assert str(raised.value) == 'install it'
    assert stand_ins['puts'] == []


@pytest.mark.asyncio
async def test_turning_plate_reading_off_never_needs_the_detector(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['available'] = False
    policy = await service.change_policy(None, PROJECT, update('off'))  # type: ignore[arg-type]
    assert policy.plate_mode == 'off'
    assert stand_ins.get('status_reads', 0) == 0


@pytest.mark.asyncio
async def test_a_workspace_brings_its_own_detector_so_it_is_not_refused(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins.update(available=False, library=False)
    policy = await service.change_policy(None, PROJECT, update('raw'))  # type: ignore[arg-type]
    assert policy.plate_mode == 'raw'
    assert stand_ins.get('status_reads', 0) == 0


@pytest.mark.asyncio
async def test_a_library_may_turn_it_on_when_the_detector_is_installed(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    policy = await service.change_policy(None, PROJECT, update('raw'))  # type: ignore[arg-type]
    assert policy.plate_mode == 'raw'
    assert stand_ins['status_reads'] == 1


@pytest.mark.asyncio
async def test_a_project_with_no_row_shows_every_action_and_its_face_switch(
    stand_ins: dict[str, Any],
) -> None:
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert policy.faces == SHOW
    assert policy.plates == SHOW
    assert policy.faces_enabled is True
    stand_ins['faces_enabled'] = False
    assert (await service.get_policy(None, PROJECT)).faces_enabled is False  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_workspace_has_no_face_switch_to_report(stand_ins: dict[str, Any]) -> None:
    stand_ins['library'] = False
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert policy.faces_enabled is None


@pytest.mark.asyncio
async def test_a_stored_row_serves_its_actions_by_subject_and_surface(
    stand_ins: dict[str, Any],
) -> None:
    stand_ins['row'] = PolicyRow(
        'raw', None, 2, PrivacyValues(face_in_app='blur', plate_shares='hide', plate_exports='blur')
    )
    policy = await service.get_policy(None, PROJECT)  # type: ignore[arg-type]
    assert policy.faces == SurfaceActions(in_app='blur', shares='show', exports='show')
    assert policy.plates == SurfaceActions(in_app='show', shares='hide', exports='blur')


@pytest.mark.asyncio
async def test_the_write_carries_all_six_actions_by_column(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    body = update(
        'raw',
        faces=SurfaceActions(in_app='blur', shares='hide', exports='show'),
        plates=SurfaceActions(in_app='show', shares='blur', exports='hide'),
    )
    policy = await service.change_policy(None, PROJECT, body)  # type: ignore[arg-type]
    (put,) = stand_ins['puts']
    assert put['actions'] == PrivacyValues(
        face_in_app='blur',
        face_shares='hide',
        face_exports='show',
        plate_in_app='show',
        plate_shares='blur',
        plate_exports='hide',
    )
    assert policy.faces.shares == 'hide'
    assert policy.plates.exports == 'hide'


@pytest.mark.asyncio
async def test_turning_plates_back_on_starts_the_plate_pass_with_the_new_revision(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('off', None, 4)
    await service.change_policy(None, PROJECT, update('raw', revision=4))  # type: ignore[arg-type]
    assert stand_ins['passes'] == [(PROJECT, 5)]
    assert stand_ins['starts'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ceiling', 'before', 'mode', 'library'),
    [
        ('raw', PolicyRow('raw', None, 1), 'raw', True),  # was on already
        ('raw', None, 'raw', True),  # no row reads as on
        ('raw', PolicyRow('raw', None, 1), 'off', True),  # turning off
        ('raw', PolicyRow('off', None, 1), 'off', True),  # off stays off
        ('raw', PolicyRow('off', None, 1), 'raw', False),  # a workspace has no library plate pass
        ('off', PolicyRow('raw', None, 1), 'off', True),  # the ceiling keeps it off
    ],
)
async def test_the_plate_pass_starts_only_when_a_library_goes_from_off_to_on(
    monkeypatch: pytest.MonkeyPatch,
    stand_ins: dict[str, Any],
    ceiling: str,
    before: PolicyRow | None,
    mode: str,
    library: bool,
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', ceiling)
    stand_ins['row'], stand_ins['library'] = before, library
    await service.change_policy(None, PROJECT, update(mode, revision=1))  # type: ignore[arg-type]
    assert stand_ins['passes'] == []
    assert stand_ins['video_passes'] == []


@pytest.mark.asyncio
async def test_a_pass_that_cannot_start_leaves_the_write_in_place(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('off', None, 1)
    stand_ins['pass_error'] = RequestRejectedError(503, {'error': 'queue_unavailable'})
    policy = await service.change_policy(None, PROJECT, update('raw', revision=1))  # type: ignore[arg-type]
    assert policy.plate_mode == 'raw'
    assert len(stand_ins['puts']) == 1


@pytest.mark.asyncio
async def test_a_clone_copies_the_display_actions_with_the_mode(stand_ins: dict[str, Any]) -> None:
    actions = PrivacyValues(face_shares='blur', plate_exports='hide')
    stand_ins['rows'][SOURCE] = PolicyRow('raw', 30, 5, actions)
    await service.clone_policy(None, SOURCE, TARGET)  # type: ignore[arg-type]
    assert stand_ins['puts'][0]['actions'] == actions


@pytest.mark.parametrize(
    'bad', [{'in_app': 'cover'}, {'shares': 'Hide'}, {'exports': None}, {'in_app': ''}]
)
def test_an_action_outside_the_three_is_a_422_of_the_wire_model(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SurfaceActions.model_validate(
            {'in_app': 'show', 'shares': 'show', 'exports': 'show', **bad}
        )


def test_a_write_that_leaves_an_action_out_is_a_422_not_a_reset_to_show() -> None:
    with pytest.raises(ValidationError):
        SurfaceActions.model_validate({'in_app': 'blur', 'shares': 'blur'})
    with pytest.raises(ValidationError):
        PrivacyUpdate.model_validate({'plate_mode': 'raw', 'expected_revision': 0})


BLUR_SHARES = SurfaceActions(in_app='show', shares='blur', exports='show')


@pytest.mark.asyncio
async def test_a_changed_display_action_starts_the_sweep_of_the_burned_copies(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('raw', None, 3, PrivacyValues())
    await service.change_policy(None, PROJECT, update('raw', 3, faces=BLUR_SHARES))  # type: ignore[arg-type]
    (start,) = stand_ins['starts']
    assert start[:2] == ('outbound_sweep', PROJECT)
    assert start[2]['idempotency_key'] == f'outbound_sweep:{PROJECT}:revision:4'


@pytest.mark.asyncio
async def test_the_first_row_with_an_action_that_is_not_show_starts_it_too(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    await service.change_policy(None, PROJECT, update('raw', 0, plates=BLUR_SHARES))  # type: ignore[arg-type]
    assert [s[0] for s in stand_ins['starts']] == ['outbound_sweep']


@pytest.mark.asyncio
async def test_a_write_that_changes_no_action_starts_no_sweep(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['row'] = PolicyRow('raw', None, 3, PrivacyValues(face_shares='blur'))
    await service.change_policy(None, PROJECT, update('raw', 3, faces=BLUR_SHARES))  # type: ignore[arg-type]
    assert stand_ins['starts'] == []


@pytest.mark.asyncio
async def test_a_workspace_has_no_burned_copies_to_sweep(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any]
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['library'] = False
    await service.change_policy(None, PROJECT, update('raw', 0, faces=BLUR_SHARES))  # type: ignore[arg-type]
    assert stand_ins['starts'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('busy', [True, False])
async def test_a_sweep_that_cannot_start_leaves_the_write_in_place(
    monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, Any], busy: bool
) -> None:
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'raw')
    stand_ins['busy'] = busy
    if not busy:

        async def broken(*_a: Any, **_k: Any) -> Any:
            raise OSError('queue down')

        monkeypatch.setattr(service, 'start_job', broken)
    policy = await service.change_policy(None, PROJECT, update('raw', 0, faces=BLUR_SHARES))  # type: ignore[arg-type]
    assert policy.faces.shares == 'blur'
