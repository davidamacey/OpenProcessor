"""Chapter 11 backup: the policy constants and the wire models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from src.domain import backup_policy as policy
from src.schemas.curation import backup as wire
from src.schemas.curation.backup import WIRE_MODELS
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample


REPO = Path(__file__).resolve().parents[2]
MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'BackupOverview',
    'BackupTarget',
    'BackupTargetPatch',
    'BackupSchedule',
    'RetentionPolicy',
    'BackupIncludes',
    'BackupRun',
    'BackupRuns',
    'RestorePoint',
    'RestorePoints',
    'BackupVerifyRequest',
    'BackupVerifyResult',
    'RestoreRequest',
    'KeptDatabase',
    'MaintenanceState',
}


# --- the policy constants -----------------------------------------------------------------
def test_the_dump_policy_is_the_card_default() -> None:
    assert policy.DUMP_FORMAT == 'custom'
    assert policy.DUMP_COMPRESSION == 'none'
    assert policy.EXCLUDE_TABLE_DATA == ('events',)
    assert policy.RESTORE_JOBS == 4
    assert policy.VERIFY_SAMPLE == 200


def test_the_restore_timings_and_space_factor() -> None:
    assert policy.DRAIN_S == 35
    assert policy.QUIESCE_S == 600
    assert policy.EXECUTOR_STALL_S == 300
    assert policy.SPACE_FACTOR == 1.5


def test_the_backup_targets_defaults_are_those_of_the_interface() -> None:
    assert policy.DEFAULT_TIME_ZONE == 'UTC'
    assert policy.DEFAULT_SCHEDULE_HOUR == 3
    assert policy.DEFAULT_EVERY_HOURS == 24
    assert (policy.DEFAULT_KEEP_DAILY, policy.DEFAULT_KEEP_WEEKLY, policy.DEFAULT_KEEP_MONTHLY) == (
        14,
        8,
        12,
    )
    assert policy.DEFAULT_VERIFY_EVERY_DAYS == 7
    assert (policy.DEFAULT_CHECK_NEXT_GROUP, policy.DEFAULT_CHECK_GROUPS) == (1, 28)
    assert policy.DEFAULT_INCLUDE_ORIGINALS is False
    assert policy.DEFAULT_INCLUDE_STATE_FILES is True
    assert policy.DEFAULT_INCLUDE_PROMOTED_MODELS is True
    assert policy.DEFAULT_INCLUDE_INSTALL_FILES is False
    assert policy.DEFAULT_ENABLED is True


def test_the_bounds_of_the_interface_check_constraints() -> None:
    assert (policy.SCHEDULE_HOUR_MIN, policy.SCHEDULE_HOUR_MAX) == (0, 23)
    assert (policy.EVERY_HOURS_MIN, policy.EVERY_HOURS_MAX) == (1, 168)
    assert (policy.KEEP_MIN, policy.KEEP_MAX) == (0, 1000)
    assert policy.TARGET_NAME_PATTERN == r'^[a-z0-9][a-z0-9_-]{0,31}$'


def test_the_verify_interval_has_a_bound() -> None:
    assert (policy.VERIFY_EVERY_DAYS_MIN, policy.VERIFY_EVERY_DAYS_MAX) == (1, 365)


# --- the wire models ----------------------------------------------------------------------


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(sample(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**sample(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field_and_round_trips(model: type[BaseModel]) -> None:
    body = sample(model)
    assert set(body) == set(model.model_fields)
    assert model.model_validate(body).model_dump(mode='json', exclude_unset=True) == body


REQUIRED_BY_DESIGN = {
    'RestoreRequest': {'target_id', 'run_id', 'confirm'},
    'BackupRuns': {'next_cursor', 'total'},
    'RestorePoints': {'next_cursor', 'total'},
}


@MODELS
def test_defaults_round_trip(model: type[BaseModel]) -> None:
    required = {n for n, f in model.model_fields.items() if f.is_required()}
    assert required == REQUIRED_BY_DESIGN.get(model.__name__, set())
    if required:
        return
    made = model.model_validate({})
    assert model.model_validate(made.model_dump(mode='json')) == made


def test_the_models_are_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED


def test_no_field_name_ends_in_key_and_no_id_is_an_integer() -> None:
    for model in WIRE_MODELS:
        for name, field in model.model_fields.items():
            assert not name.endswith('_key'), f'{model.__name__}.{name}'
            if name.endswith('_id'):
                assert field.annotation in (str, str | None), f'{model.__name__}.{name}'


def test_the_models_are_not_wire_models_of_another_module() -> None:
    import importlib

    from scripts.codegen.export_api_contracts import LIBRARY_MODEL_MODULES

    others = {
        m.__name__
        for name in LIBRARY_MODEL_MODULES
        if name != wire.__name__
        for m in importlib.import_module(name).WIRE_MODELS
    }
    assert not others & EXPECTED


def test_a_restore_without_a_confirmation_is_refused() -> None:
    with pytest.raises(ValidationError, match='confirm'):
        wire.RestoreRequest.model_validate({'target_id': 'a', 'run_id': 'b'})
    with pytest.raises(ValidationError, match='confirm'):
        wire.RestoreRequest.model_validate({'target_id': 'a', 'run_id': 'b', 'confirm': None})


def test_the_confirmation_is_a_plain_string_the_service_compares() -> None:
    field = wire.RestoreRequest.model_fields['confirm']
    assert field.annotation is str
    assert not field.metadata
    typed = ' Monday 30 November 2026, 03:09 '
    assert wire.RestoreRequest(target_id='a', run_id='b', confirm=typed).confirm == typed


@pytest.mark.parametrize(
    ('name', 'values'),
    [
        ('BackupTargetKind', {'local', 's3', 'rest'}),
        (
            'BackupTargetState',
            {
                'ok',
                'never_run',
                'overdue',
                'failing',
                'target_missing',
                'target_full',
                'wrong_password',
                'not_verified',
            },
        ),
        (
            'BackupRunKind',
            {'backup', 'verify', 'prune', 'restore', 'restore_undo', 'restore_discard'},
        ),
        ('BackupRunStatus', {'running', 'succeeded', 'failed', 'partial'}),
        (
            'BackupErrorCode',
            {
                'target_missing',
                'target_full',
                'wrong_password',
                'repository_locked',
                'dump_failed',
                'source_unreadable',
                'verify_mismatch',
                'not_enough_space',
                'pooler_in_path',
                'schema_too_new',
                'backup_queue_paused',
                'backup_interrupted',
                'restore_running',
                'kept_database_exists',
                'jobs_still_running',
            },
        ),
        ('MaintenanceLevel', {'off', 'read_only', 'offline'}),
    ],
)
def test_a_literal_list_is_the_one_of_the_interface(name: str, values: set[str]) -> None:
    listed = get_args(getattr(wire, name))
    assert set(listed) == values
    assert len(listed) == len(values)


def _values(model: type[BaseModel], field: str) -> set[Any]:
    """The literal values a field accepts, through an optional."""
    found: set[Any] = set()
    stack: list[Any] = [model.model_fields[field].annotation]
    while stack:
        annotation = stack.pop()
        if annotation is type(None):
            continue
        args = get_args(annotation)
        if args and get_origin(annotation) is Literal:
            found.update(args)
        else:
            stack.extend(args)
    return found


def test_the_fields_use_those_literal_lists() -> None:
    assert _values(wire.BackupTarget, 'kind') == set(get_args(wire.BackupTargetKind))
    assert _values(wire.BackupTarget, 'state') == set(get_args(wire.BackupTargetState))
    assert _values(wire.BackupRun, 'kind') == set(get_args(wire.BackupRunKind))
    assert _values(wire.BackupRun, 'status') == set(get_args(wire.BackupRunStatus))
    assert _values(wire.MaintenanceState, 'level') == set(get_args(wire.MaintenanceLevel))
    assert _values(wire.BackupRun, 'error_code') == set(get_args(wire.BackupErrorCode))
    assert _values(wire.BackupVerifyResult, 'error_code') == set(get_args(wire.BackupErrorCode))


def test_the_lists_are_counted_pages_with_their_rows() -> None:
    assert issubclass(wire.BackupRuns, CountedPage)
    assert issubclass(wire.RestorePoints, CountedPage)
    assert 'runs' in wire.BackupRuns.model_fields
    assert 'points' in wire.RestorePoints.model_fields


def test_the_defaults_are_the_policy_defaults() -> None:
    schedule = wire.BackupSchedule()
    assert (schedule.time_zone, schedule.schedule_hour, schedule.every_hours) == (
        policy.DEFAULT_TIME_ZONE,
        policy.DEFAULT_SCHEDULE_HOUR,
        policy.DEFAULT_EVERY_HOURS,
    )
    keep = wire.RetentionPolicy()
    assert (keep.keep_daily, keep.keep_weekly, keep.keep_monthly) == (14, 8, 12)
    includes = wire.BackupIncludes()
    assert (
        includes.originals,
        includes.state_files,
        includes.promoted_models,
        includes.install_files,
        includes.sources,
    ) == (False, True, True, False, [])
    assert wire.BackupTarget().verify_every_days == policy.DEFAULT_VERIFY_EVERY_DAYS
    assert wire.MaintenanceState().level == 'off'


def test_a_default_list_is_not_shared_between_instances() -> None:
    first, second = wire.BackupIncludes(), wire.BackupIncludes()
    first.sources.append('src-1')
    assert second.sources == []


@pytest.mark.parametrize(
    ('model', 'body'),
    [
        (wire.BackupSchedule, {'schedule_hour': 24}),
        (wire.BackupSchedule, {'schedule_hour': -1}),
        (wire.BackupSchedule, {'every_hours': 0}),
        (wire.BackupSchedule, {'every_hours': 169}),
        (wire.RetentionPolicy, {'keep_daily': -1}),
        (wire.RetentionPolicy, {'keep_monthly': 1001}),
        (wire.BackupTargetPatch, {'schedule_hour': 24}),
        (wire.BackupTargetPatch, {'keep_weekly': 1001}),
        (wire.BackupTargetPatch, {'verify_every_days': 0}),
    ],
)
def test_the_bounds_of_the_target_checks_are_enforced(
    model: type[BaseModel], body: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(body)


def test_an_empty_patch_changes_nothing() -> None:
    patch = wire.BackupTargetPatch.model_validate({})
    assert patch.model_dump(exclude_none=True) == {}


def test_a_patch_cannot_carry_a_credential_or_a_repository() -> None:
    for name in ('repository', 'password', 'secret', 'access_key', 'name', 'kind'):
        with pytest.raises(ValidationError, match='extra_forbidden'):
            wire.BackupTargetPatch.model_validate({name: 'x'})


def test_a_target_answer_has_no_credential_field() -> None:
    names = set(wire.BackupTarget.model_fields)
    assert not {n for n in names if any(w in n for w in ('password', 'secret', 'credential'))}


# --- the exporter and the generated contracts ---------------------------------------------


def test_the_backup_module_is_in_the_exporter_list() -> None:
    from scripts.codegen.export_api_contracts import LIBRARY_MODEL_MODULES

    assert 'src.schemas.curation.backup' in LIBRARY_MODEL_MODULES


def test_the_typescript_contract_holds_the_overview_and_the_maintenance_state() -> None:
    text = (REPO / 'contracts' / 'ts' / 'libraryWire.ts').read_text()
    assert 'export interface BackupOverview' in text
    assert 'export interface MaintenanceState' in text
