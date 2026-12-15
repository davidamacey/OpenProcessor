"""Targets of the backup page: the served words and colours, the patch checks and the wire a row becomes.

Offline: the rows are built by hand, no database. The database statements are in ``tests/db/test_backup_plans.py``
and ``tests/db/test_backup_targets_db.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid
from pathlib import Path
from typing import get_args

import pytest
from botocore.exceptions import BotoCoreError

from src.core.exceptions import RequestRejectedError
from src.db.repos.backup_runs import RunRow
from src.db.repos.backup_targets import TargetRow
from src.domain import backup_words as words
from src.schemas.curation import backup as wire
from src.schemas.curation.backup import BackupTargetPatch
from src.services.backup import targets
from tests._fake_args import fake_session


REPO = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 11, 30, 12, 0, tzinfo=dt.UTC)
TARGET_ID = uuid.UUID('7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64')


def _target(**over: object) -> TargetRow:
    base: dict[str, object] = {
        'target_key': 1,
        'target_id': TARGET_ID,
        'name': 'local',
        'kind': 'local',
        'repository': '/backup/local/repository',
        'enabled': True,
        'time_zone': 'Europe/Lisbon',
        'schedule_hour': 3,
        'every_hours': 24,
        'keep_daily': 14,
        'keep_weekly': 8,
        'keep_monthly': 12,
        'include_originals': False,
        'include_state_files': True,
        'include_promoted_models': True,
        'include_install_files': False,
        'include_sources': [],
        'verify_every_days': 7,
        'check_next_group': 1,
        'check_groups': 28,
    }
    base.update(over)
    return TargetRow(**base)  # type: ignore[arg-type]


def _run(**over: object) -> RunRow:
    base: dict[str, object] = {
        'run_key': 10,
        'run_id': uuid.UUID('2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92'),
        'target_key': 1,
        'target_id': TARGET_ID,
        'job_id': None,
        'kind': 'backup',
        'status': 'succeeded',
        'started_at': NOW - dt.timedelta(minutes=19),
        'finished_at': NOW - dt.timedelta(minutes=9),
        'db_snapshot': 'a1b2c3d4',
        'files_snapshots': ['e5f6a7b8'],
        'schema_revision': '0034_library_backup',
        'manifest': {'row_counts': {'photos': 52_310}, 'bytes_total': 48_000_000_000},
        'bytes_added': 184_000_000,
        'error_code': None,
        'verified_at': None,
        'verify': None,
        'forgotten_at': None,
        'detail': None,
    }
    base.update(over)
    return RunRow(**base)  # type: ignore[arg-type]


# --- the words and colours are closed over the wire's own lists ---------------------------------


def test_every_error_word_names_a_code_of_the_wire_list() -> None:
    assert set(words.ERROR_WORDS) <= set(get_args(wire.BackupErrorCode))


def test_this_lanes_codes_have_words() -> None:
    mine = {
        'target_missing',
        'target_full',
        'wrong_password',
        'repository_locked',
        'dump_failed',
        'source_unreadable',
    }
    assert mine <= set(words.ERROR_WORDS)


def test_every_state_and_run_status_has_a_tone_of_the_wire_list() -> None:
    tones = set(get_args(wire.BackupTone))
    assert set(words.TARGET_STATE_TONES) == set(get_args(wire.BackupTargetState))
    assert set(words.RUN_STATUS_TONES) == set(get_args(wire.BackupRunStatus))
    assert set(words.TARGET_STATE_TONES.values()) <= tones
    assert set(words.RUN_STATUS_TONES.values()) <= tones


def test_a_failure_is_never_coloured_as_good() -> None:
    assert words.RUN_STATUS_TONES['failed'] == 'bad'
    assert words.RUN_STATUS_TONES['succeeded'] == 'ok'
    for state in ('failing', 'target_missing', 'target_full', 'wrong_password'):
        assert words.TARGET_STATE_TONES[state] == 'bad'


def test_the_wire_carries_a_tone_on_a_target_and_on_a_run() -> None:
    assert 'tone' in wire.BackupTarget.model_fields
    assert 'tone' in wire.BackupRun.model_fields


# --- the words of a moment ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('seconds', 'said'),
    [
        (5, 'just now'),
        (9 * 60, '9 minutes ago'),
        (60, '1 minute ago'),
        (3 * 3600, '3 hours ago'),
        (3600, '1 hour ago'),
        (2 * 86400 + 5, '2 days ago'),
        (86400, '1 day ago'),
    ],
)
def test_ago_words(seconds: int, said: str) -> None:
    assert words.ago_words(seconds) == said


# --- what is left out is said ------------------------------------------------------------------------


def _left_out(**over: object) -> list[str]:
    args: dict[str, object] = {
        'originals': False,
        'bucket': False,
        'state_files': True,
        'promoted_models': True,
        'install_files': False,
        'sources': 0,
    }
    args.update(over)
    return words.not_included(**args)  # type: ignore[arg-type]


def test_thumbnails_and_the_secrets_folder_are_always_named_as_left_out() -> None:
    said = ' '.join(_left_out())
    assert 'Thumbnails' in said
    assert 'keys and passwords' in said


def test_originals_off_is_said_and_originals_on_is_not() -> None:
    assert any('uploaded photos' in s for s in _left_out(originals=False))
    assert not any('uploaded photos are not copied' in s.lower() for s in _left_out(originals=True))


def test_a_bucket_store_says_the_bucket_protects_the_originals() -> None:
    said = ' '.join(_left_out(bucket=True))
    assert 'bucket' in said


def test_a_switched_off_include_is_named() -> None:
    said = ' '.join(_left_out(state_files=False, promoted_models=False))
    assert 'trained models' in said.lower() or 'training' in said.lower()
    assert 'promoted' in said.lower() or 'models' in said.lower()


# --- the patch checks -------------------------------------------------------------------------------------


def _patch(**fields: object) -> BackupTargetPatch:
    return BackupTargetPatch.model_validate(fields)


def test_an_empty_patch_changes_nothing() -> None:
    assert targets.checked_patch(_patch(), bucket=False, known_sources=set()) == {}


def test_a_patch_names_only_the_fields_sent() -> None:
    changed = targets.checked_patch(
        _patch(schedule_hour=5, keep_daily=30, enabled=False), bucket=False, known_sources=set()
    )
    assert changed == {'schedule_hour': 5, 'keep_daily': 30, 'enabled': False}


def test_a_time_zone_this_build_does_not_know_is_refused_with_its_sentence() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        targets.checked_patch(_patch(time_zone='Mars/Olympus'), bucket=False, known_sources=set())
    assert raised.value.status_code == 422
    assert 'Mars/Olympus' in json.dumps(raised.value.detail)


def test_a_known_time_zone_passes() -> None:
    assert targets.checked_patch(
        _patch(time_zone='Europe/Lisbon'), bucket=False, known_sources=set()
    ) == {'time_zone': 'Europe/Lisbon'}


def test_a_source_that_does_not_exist_is_refused_by_id() -> None:
    known = str(uuid.uuid4())
    missing = str(uuid.uuid4())
    with pytest.raises(RequestRejectedError) as raised:
        targets.checked_patch(
            _patch(include_sources=[known, missing]), bucket=False, known_sources={known}
        )
    assert raised.value.status_code == 422
    assert missing in json.dumps(raised.value.detail)


def test_sources_that_exist_are_kept_once_and_in_order() -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    changed = targets.checked_patch(
        _patch(include_sources=[b, a, b]), bucket=False, known_sources={a, b}
    )
    assert changed == {'include_sources': [b, a]}


def test_originals_on_a_bucket_store_is_refused_with_the_served_sentence() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        targets.checked_patch(_patch(include_originals=True), bucket=True, known_sources=set())
    assert raised.value.status_code == 409
    assert words.BUCKET_ORIGINALS_REFUSAL in json.dumps(raised.value.detail)


def test_originals_off_is_fine_on_a_bucket_store() -> None:
    assert targets.checked_patch(
        _patch(include_originals=False), bucket=True, known_sources=set()
    ) == {'include_originals': False}


def test_a_patch_cannot_make_a_retention_that_keeps_nothing() -> None:
    row = _target(keep_daily=1, keep_weekly=0, keep_monthly=0)
    with pytest.raises(RequestRejectedError) as raised:
        targets.checked_patch(_patch(keep_daily=0), bucket=False, known_sources=set(), current=row)
    assert raised.value.status_code == 422


# --- what a row becomes on the wire -----------------------------------------------------------------------


def _facts(**over: object) -> targets.TargetFacts:
    return targets.TargetFacts(
        last_run=over.get('last_run'),  # type: ignore[arg-type]
        last_success=over.get('last_success'),  # type: ignore[arg-type]
        last_verified=over.get('last_verified'),  # type: ignore[arg-type]
        last_good=over.get('last_good', over.get('last_verified')),  # type: ignore[arg-type]
    )


def test_a_target_that_never_ran_says_so() -> None:
    served = targets.target_wire(_target(), _facts(), bucket=False, now=NOW)
    assert served.state == 'never_run'
    assert served.tone == 'neutral'
    assert served.last_run is None
    assert served.state_message


def test_a_good_last_run_is_ok_and_shows_when_it_ran() -> None:
    done = _run()
    checked = _run(verified_at=NOW - dt.timedelta(hours=2))
    served = targets.target_wire(
        _target(),
        _facts(last_run=done, last_success=done, last_verified=checked),
        bucket=False,
        now=NOW,
    )
    assert served.state == 'ok'
    assert served.tone == 'ok'
    assert served.place_label == 'A folder on this server'
    assert '9 minutes ago' in served.state_message
    assert 'restore test last passed 2 hours ago' in served.state_message
    assert served.last_success_at == '2026-11-30T11:51:00Z'
    assert served.bytes_total == 48_000_000_000
    assert served.last_run is not None
    assert served.last_run.tone == 'ok'
    assert served.last_run.run_id == str(done.run_id)
    assert served.last_run.target_id == str(TARGET_ID)


@pytest.mark.parametrize('code', ['target_missing', 'target_full', 'wrong_password'])
def test_the_three_target_refusals_are_the_target_state(code: str) -> None:
    failed = _run(status='failed', error_code=code, manifest=None, bytes_added=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.state == code
    assert served.tone == 'bad'
    assert served.state_message == words.ERROR_WORDS[code]


def test_any_other_failed_last_run_is_failing_with_its_words() -> None:
    failed = _run(status='failed', error_code='dump_failed', manifest=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.state == 'failing'
    assert words.ERROR_WORDS['dump_failed'] in served.state_message
    assert served.last_run is not None
    assert served.last_run.error_code == 'dump_failed'
    assert served.last_run.message == words.ERROR_WORDS['dump_failed']
    assert served.last_run.tone == 'bad'


def test_a_failed_last_run_after_a_good_one_is_failing_not_ok() -> None:
    good = _run(run_key=9)
    failed = _run(run_key=10, status='failed', error_code='source_unreadable', manifest=None)
    served = targets.target_wire(
        _target(), _facts(last_run=failed, last_success=good), bucket=False, now=NOW
    )
    assert served.state == 'failing'
    assert served.last_success_at is not None


def test_a_running_last_run_does_not_hide_the_last_good_backup() -> None:
    good = _run(run_key=9)
    running = _run(run_key=10, status='running', finished_at=None, manifest=None, bytes_added=None)
    checked = _run(verified_at=NOW - dt.timedelta(hours=2))
    served = targets.target_wire(
        _target(),
        _facts(last_run=running, last_success=good, last_verified=checked),
        bucket=False,
        now=NOW,
    )
    assert served.state == 'ok'
    assert served.last_run is not None
    assert served.last_run.status == 'running'
    assert served.last_run.tone == 'neutral'


def test_a_failing_place_says_what_to_do_next_and_offers_the_runs() -> None:
    failed = _run(status='failed', error_code='dump_failed', manifest=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.state_message.endswith(words.FAILING_NEXT)
    assert served.see_runs_label == words.SEE_RUNS
    assert served.copies_unavailable is None


@pytest.mark.parametrize('code', ['target_missing', 'target_full', 'wrong_password'])
def test_a_refused_place_offers_the_runs_where_the_refusal_is_told(code: str) -> None:
    failed = _run(status='failed', error_code=code, manifest=None, bytes_added=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.see_runs_label == words.SEE_RUNS


def test_a_good_place_has_no_runs_link_and_its_copies_can_be_used() -> None:
    done = _run()
    served = targets.target_wire(
        _target(), _facts(last_run=done, last_success=done), bucket=False, now=NOW
    )
    assert served.see_runs_label is None
    assert served.copies_unavailable is None


def test_a_place_that_never_ran_says_there_is_nothing_to_check_or_restore() -> None:
    served = targets.target_wire(_target(), _facts(), bucket=False, now=NOW)
    assert served.copies_unavailable == words.COPIES_UNAVAILABLE['never_run']
    assert 'nothing to check' in (served.copies_unavailable or '')


@pytest.mark.parametrize('code', ['target_missing', 'wrong_password'])
def test_a_place_that_cannot_be_read_says_why_its_copies_cannot_be_used(code: str) -> None:
    failed = _run(status='failed', error_code=code, manifest=None, bytes_added=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.copies_unavailable == words.COPIES_UNAVAILABLE[code]


def test_a_full_place_can_still_be_read() -> None:
    failed = _run(status='failed', error_code='target_full', manifest=None, bytes_added=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.copies_unavailable is None


def test_checking_is_the_main_act_only_when_no_copy_has_been_checked_lately() -> None:
    done = _run(
        started_at=NOW - dt.timedelta(minutes=19), finished_at=NOW - dt.timedelta(minutes=9)
    )
    unchecked = targets.target_wire(
        _target(), _facts(last_run=done, last_success=done), bucket=False, now=NOW
    )
    assert unchecked.state == 'not_verified'
    assert unchecked.primary_act == 'check'
    checked = _run(verified_at=NOW - dt.timedelta(hours=2))
    healthy = targets.target_wire(
        _target(),
        _facts(last_run=done, last_success=done, last_verified=checked),
        bucket=False,
        now=NOW,
    )
    assert healthy.state == 'ok'
    assert healthy.primary_act == 'run'
    assert targets.target_wire(_target(), _facts(), bucket=False, now=NOW).primary_act == 'run'


def test_a_failing_place_asks_for_the_recent_backups_first() -> None:
    failed = _run(status='failed', error_code='dump_failed', manifest=None, bytes_added=None)
    served = targets.target_wire(_target(), _facts(last_run=failed), bucket=False, now=NOW)
    assert served.state == 'failing'
    assert served.primary_act == 'runs'


def test_the_repository_is_shown_without_credentials_and_there_is_no_secret_field() -> None:
    served = targets.target_wire(_target(), _facts(), bucket=False, now=NOW)
    assert served.repository == '/backup/local/repository'
    assert not [f for f in wire.BackupTarget.model_fields if 'password' in f or 'secret' in f]


def test_a_target_serves_its_schedule_retention_includes_and_what_is_left_out() -> None:
    served = targets.target_wire(
        _target(include_originals=True, include_sources=['s1']), _facts(), bucket=False, now=NOW
    )
    assert served.schedule.time_zone == 'Europe/Lisbon'
    assert served.retention.keep_monthly == 12
    assert served.includes.originals is True
    assert served.includes.sources == ['s1']
    assert served.verify_every_days == 7
    assert any('Thumbnails' in s for s in served.not_included)


def test_a_bucket_store_reports_why_originals_are_not_copied() -> None:
    served = targets.target_wire(_target(), _facts(), bucket=True, now=NOW)
    assert any('bucket' in s for s in served.not_included)
    assert served.warnings == []


def test_a_place_that_does_not_copy_the_uploaded_photos_warns_of_it_once() -> None:
    served = targets.target_wire(_target(include_originals=False), _facts(), bucket=False, now=NOW)
    assert len(served.warnings) == 1
    assert served.warnings[0].startswith('Your uploaded photos are not copied')
    assert served.warnings[0] not in served.not_included
    assert any('Thumbnails' in s for s in served.not_included)


def test_a_place_that_copies_the_uploaded_photos_has_no_warning() -> None:
    served = targets.target_wire(_target(include_originals=True), _facts(), bucket=False, now=NOW)
    assert served.warnings == []


def test_a_verified_run_is_served_as_the_last_good_backup() -> None:
    done = _run(
        finished_at=NOW - dt.timedelta(days=5),
        verified_at=NOW - dt.timedelta(days=2),
        verify={
            'passed': True,
            'error_code': None,
            'message': 'Every count matched.',
            'finished_at': '2026-11-28T12:00:00Z',
            'read_subset': '3/28',
            'tables_checked': 84,
            'originals_sampled': 200,
            'originals_matched': 200,
        },
    )
    served = targets.target_wire(
        _target(),
        _facts(last_run=done, last_success=done, last_verified=done),
        bucket=False,
        now=NOW,
    )
    assert served.last_verified_at == '2026-11-25T12:00:00Z'
    assert served.last_run is not None
    assert served.last_run.verify is not None
    assert served.last_run.verify.passed is True


def test_the_last_good_backup_is_the_newest_made_not_the_last_tested() -> None:
    made_later = _run(
        run_key=12, finished_at=NOW - dt.timedelta(days=1), verified_at=NOW - dt.timedelta(days=1)
    )
    made_earlier = _run(
        run_key=11, finished_at=NOW - dt.timedelta(days=5), verified_at=NOW - dt.timedelta(hours=1)
    )
    served = targets.target_wire(
        _target(),
        _facts(
            last_run=made_later,
            last_success=made_later,
            last_verified=made_earlier,
            last_good=made_later,
        ),
        bucket=False,
        now=NOW,
    )
    assert served.last_verified_at == '2026-11-29T12:00:00Z'


# --- the kept database ----------------------------------------------------------------------------


def test_a_restore_that_kept_the_old_database_is_served_with_its_size_and_words() -> None:
    restore = _run(
        kind='restore',
        detail={
            'kept_database': {'size_bytes': 21_000_000_000, 'created_at': '2026-11-30T04:10:00Z'}
        },
    )
    kept = targets.kept_database_wire(restore)
    assert kept is not None
    assert kept.run_id == str(restore.run_id)
    assert kept.size_bytes == 21_000_000_000
    assert '21 GB' in kept.sentence
    assert '21 GB' in kept.discard_message
    assert kept.undo_message
    assert kept.lost_by_undo is None


def test_undoing_a_restore_says_what_the_library_gained_since_it_finished() -> None:
    restore = _run(
        kind='restore',
        detail={
            'kept_database': {'size_bytes': 21_000_000_000, 'created_at': '2026-11-30T04:10:00Z'},
            'restored_counts': {'photos': 52_000, 'claims': 3_000},
        },
    )
    kept = targets.kept_database_wire(restore, {'photos': 52_120, 'claims': 3_040})
    assert kept is not None
    assert kept.lost_by_undo == 'About 120 photos and 40 decisions you added since the restore.'


def test_undoing_says_nothing_of_a_loss_when_the_counts_are_not_known() -> None:
    restore = _run(
        kind='restore',
        detail={
            'kept_database': {'size_bytes': 1, 'created_at': '2026-11-30T04:10:00Z'},
            'restored_counts': {'photos': -1, 'claims': 3_000},
        },
    )
    kept = targets.kept_database_wire(restore, {'photos': 52_120, 'claims': 3_040})
    assert kept is not None
    assert kept.lost_by_undo is None


@pytest.mark.parametrize('kind', ['restore_undo', 'restore_discard'])
def test_after_an_undo_or_a_discard_nothing_is_kept(kind: str) -> None:
    assert targets.kept_database_wire(_run(kind=kind, detail={'source_run_id': 'x'})) is None


def test_no_restore_at_all_keeps_nothing() -> None:
    assert targets.kept_database_wire(None) is None


# --- the contract names the routes ------------------------------------------------------------------


def test_the_contract_holds_the_overview_and_the_patch_route() -> None:
    contract = json.loads((REPO / 'contracts/openapi/curation.json').read_text(encoding='utf-8'))
    paths = contract['paths']
    assert 'get' in paths['/curation/backup']
    assert 'patch' in paths['/curation/backup/targets/{target_id}']


# --- the client of a target ---------------------------------------------------------------------------


def test_a_targets_client_reads_its_password_and_the_credential_files_that_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = tmp_path / 'op_backup'
    (secrets / 'offsite').mkdir(parents=True)
    (secrets / 'offsite' / 'repository_password').write_text('pw', encoding='utf-8')
    (secrets / 'offsite' / 'AWS_ACCESS_KEY_ID').write_text('id', encoding='utf-8')
    (secrets / 'offsite' / 'notes.txt').write_text('ignored', encoding='utf-8')
    monkeypatch.setattr(targets, 'BACKUP_SECRETS_DIR', secrets)
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
    client = targets.restic_client_for(
        _target(name='offsite', kind='s3', repository='s3:https://s3.example/bucket')
    )
    repo = client._repo  # the one way to see what the client was built with
    assert repo.password_file == secrets / 'offsite' / 'repository_password'
    assert set(repo.credential_files) == {'AWS_ACCESS_KEY_ID'}
    assert repo.cache_dir == tmp_path / 'scratch' / 'backup' / 'cache'
    assert repo.cache_dir.is_dir()


# --- a partial run names what it left out ---------------------------------------------------------------


def _partial(*paths: str) -> RunRow:
    return _run(
        status='partial',
        manifest={'row_counts': {'photos': 1}, 'unreadable': list(paths)},
    )


def test_a_partial_run_names_the_files_that_were_erased_while_it_ran() -> None:
    sha = 'a' * 64
    served = targets.run_wire(_partial(f'/data/store/projects/1/originals/aa/{sha}'))
    assert served.status == 'partial'
    assert served.tone == 'warn'
    assert sha in served.message
    assert '1 file' in served.message
    assert 'is not in this copy' in served.message


def test_a_partial_run_names_at_most_five_and_counts_the_rest() -> None:
    names = [f'{c}' * 64 for c in 'abcdefg']
    served = targets.run_wire(
        _partial(*(f'/data/store/projects/1/originals/xx/{n}' for n in names))
    )
    assert names[4] in served.message
    assert names[5] not in served.message
    assert '7 files' in served.message
    assert 'and 2 more' in served.message


def test_a_partial_run_with_no_recorded_names_still_says_it_is_partial() -> None:
    served = targets.run_wire(_run(status='partial', manifest=None))
    assert served.message == words.PARTIAL


# --- how a target is added ----------------------------------------------------------------------------


def test_the_command_served_for_adding_a_target_is_the_one_the_command_line_documents() -> None:
    usage = Path('scripts/lib/cli_core.sh').read_text()
    assert targets.ADD_TARGET_COMMAND.removeprefix('./openprocessor ') in usage
    assert targets.ADD_TARGET_COMMAND not in targets.ADD_TARGET_HINT


def test_what_a_place_leaves_out_names_no_operator_tool() -> None:
    left = ' '.join(
        words.not_included(
            originals=False,
            bucket=False,
            state_files=False,
            promoted_models=False,
            install_files=False,
            sources=0,
        )
    )
    for internal in ('Prometheus', 'Grafana', 'Loki', 'compose', 'secrets folder'):
        assert internal not in left


def test_the_default_local_target_reads_this_server_and_a_named_one_keeps_its_name() -> None:
    default = targets.target_wire(_target(), _facts(), bucket=False, now=NOW)
    named = targets.target_wire(_target(name='Office NAS'), _facts(), bucket=False, now=NOW)
    assert (default.name, default.display_name) == ('local', 'This server')
    assert (named.name, named.display_name) == ('Office NAS', 'Office NAS')


# --- the versioning of a bucket store ----------------------------------------------------------------------


class _Store:
    def __init__(self, status: str | None = None, error: Exception | None = None) -> None:
        self.status = status
        self.error = error

    def versioning_status(self) -> str | None:
        if self.error is not None:
            raise self.error
        return self.status


def _facts_of(monkeypatch: pytest.MonkeyPatch, store: _Store) -> targets.BucketFacts:
    monkeypatch.setattr(targets, 's3_store', lambda _settings: store)
    monkeypatch.setattr(targets, 'store_s3_settings', lambda: None)
    return targets._versioning_blocking()


def test_an_enabled_bucket_reports_enabled_with_no_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _facts_of(monkeypatch, _Store('Enabled')) == targets.BucketFacts('enabled', None)


def test_a_suspended_bucket_reports_suspended_and_says_changes_are_not_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _facts_of(monkeypatch, _Store('Suspended'))
    assert got.versioning == 'suspended'
    assert got.message is not None
    assert 'paused' in got.message


def test_a_bucket_that_never_had_versioning_reports_off_and_says_nothing_can_be_recovered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _facts_of(monkeypatch, _Store(None))
    assert got.versioning == 'off'
    assert got.message is not None
    assert 'cannot be recovered' in got.message


def test_a_failed_read_is_unknown_with_the_reason_never_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _facts_of(monkeypatch, _Store(error=BotoCoreError()))
    assert got.versioning == 'unknown'
    assert got.message is not None
    assert 'BotoCoreError' in got.message


def test_the_target_serves_the_bucket_facts_and_a_non_bucket_target_serves_null() -> None:
    facts = targets.BucketFacts('off', 'sentence')
    served = targets.target_wire(_target(), _facts(), bucket=True, now=NOW, bucket_facts=facts)
    assert (served.bucket_versioning, served.bucket_versioning_message) == ('off', 'sentence')
    plain = targets.target_wire(_target(), _facts(), bucket=False, now=NOW)
    assert (plain.bucket_versioning, plain.bucket_versioning_message) == (None, None)


def test_a_store_that_is_not_a_bucket_is_never_asked() -> None:
    assert asyncio.run(targets.read_bucket_facts(bucket=False)) is None


# --- a second `backup now` while a job holds the backup group --------------------------------------

ACTIVE_JOB = uuid.UUID('5d3c1b2a-7e4f-4a60-9b8d-0c1e2f3a4b5c')


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _busy_start(monkeypatch: pytest.MonkeyPatch, *, kind: str | None, readable: bool) -> None:
    async def target_or_404(_session: object, _target_id: str) -> TargetRow:
        return _target()

    async def start_job(*_a: object, **_k: object) -> None:
        raise RequestRejectedError(
            409, {'error': 'job_busy', 'message': 'busy', 'active_job_id': str(ACTIVE_JOB)}
        )

    async def get_job(*_a: object, **_k: object) -> object:
        if not readable:
            raise RequestRejectedError(404, {'error': 'job_not_found', 'message': 'no such job'})
        return type('View', (), {'kind': kind})()

    monkeypatch.setattr(targets, 'deployment_tx', lambda *_a, **_k: _Tx())
    monkeypatch.setattr(targets, 'target_or_404', target_or_404)
    monkeypatch.setattr(targets, 'start_job', start_job)
    monkeypatch.setattr(targets, 'get_job', get_job)
    monkeypatch.setattr(targets, 'acting_person', lambda: 7)


def test_a_second_backup_now_answers_the_running_backup_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _busy_start(monkeypatch, kind=targets.JOB_KIND, readable=True)
    ref = asyncio.run(targets.start_run(fake_session(object()), str(TARGET_ID)))
    assert ref.id == str(ACTIVE_JOB)


@pytest.mark.parametrize(('kind', 'readable'), [('backup_verify', True), (None, False)])
def test_a_busy_job_the_caller_cannot_poll_is_a_409_not_a_dead_id(
    monkeypatch: pytest.MonkeyPatch, kind: str | None, readable: bool
) -> None:
    _busy_start(monkeypatch, kind=kind, readable=readable)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(targets.start_run(fake_session(object()), str(TARGET_ID)))
    assert raised.value.status_code == 409
