"""The dump out of the repository and the restore order, without a database (the real restore is in
``tests/db/test_backup_dump_restore_db.py``, pending the wave run).

What is checked here is what must hold before anything is created or written: a dump of a schema this build does not
know is refused, the live database is never named by accident, a full scratch folder stops before ``restic dump``,
a failed ``restic dump`` leaves no partial file, and ``pg_restore`` is started with the argument list and the
password file the restore needs (PostgreSQL 18 ``pg_restore``: ``-j`` takes a file; ``--exit-on-error``).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import stat
import uuid
from collections import namedtuple
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from src.clients.restic import ResticFailedError
from src.config.database import DatabaseSettings
from src.db import engine as db_engine
from src.db.repos.backup_databases import DatabaseSpec
from src.db.repos.backup_runs import RunRow
from src.db.schema_check import MIGRATIONS_DIR
from src.services.backup import dump_restore
from src.services.backup.dump_restore import (
    LiveDatabaseError,
    NotEnoughSpaceError,
    RestoreFailedError,
    SchemaTooNewError,
    Server,
)


if TYPE_CHECKING:
    from pathlib import Path

SPEC = DatabaseSpec('op_owner', 'UTF8', 'libc', 'en_US.utf8', 'en_US.utf8', None)
SNAPSHOT = 'a1b2c3d4'


def _head() -> str:
    from alembic.script import ScriptDirectory

    return str(ScriptDirectory(str(MIGRATIONS_DIR)).get_current_head())


def _settings(tmp_path: Path, **changes: Any) -> DatabaseSettings:
    password = tmp_path / 'super_password'
    password.write_text('super-secret-pw\n', encoding='utf-8')
    return replace(
        DatabaseSettings.from_env(),
        host='scratch.test',
        direct_host='scratch.test',
        port=5499,
        super_password_file=password,
        **changes,
    )


def _server(tmp_path: Path, **changes: Any) -> Server:
    return Server(_settings(tmp_path, **changes), bootstrap_roles=True)


def _run(manifest: dict[str, Any] | None, snapshot: str | None = SNAPSHOT) -> RunRow:
    return RunRow(
        run_key=1,
        run_id=uuid.uuid4(),
        target_key=1,
        target_id=uuid.uuid4(),
        job_id=None,
        kind='backup',
        status='succeeded',
        started_at=dt.datetime.now(dt.UTC),
        finished_at=None,
        db_snapshot=snapshot,
        files_snapshots=[],
        schema_revision=None,
        manifest=manifest,
        bytes_added=None,
        error_code=None,
        verified_at=None,
        verify=None,
        forgotten_at=None,
        detail=None,
    )


class NoServerError(AssertionError):
    """A test that must not reach a server did."""


@pytest.fixture
def no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise NoServerError('a connection was opened')

    monkeypatch.setattr(db_engine.psycopg, 'connect', refuse)
    monkeypatch.setattr(dump_restore.subprocess, 'run', refuse)


# ---- a dump of a newer schema is refused before anything is created ---------------------------------------


def test_this_builds_own_head_is_a_known_revision() -> (
    None
):  # smoke: this builds own head is a known revision
    dump_restore.require_known_revision(_head())


@pytest.mark.parametrize('revision', ['9999_from_the_future', '', None])
def test_a_revision_this_build_does_not_know_is_schema_too_new(revision: str | None) -> None:
    with pytest.raises(SchemaTooNewError) as caught:
        dump_restore.require_known_revision(revision)
    assert caught.value.code == 'schema_too_new'


def test_a_newer_dump_is_refused_before_any_connection_or_child(
    tmp_path: Path, no_server: None
) -> None:
    dump = tmp_path / 'openprocessor.dump'
    dump.write_bytes(b'PGDMP')
    with pytest.raises(SchemaTooNewError):
        dump_restore.restore_into(
            _server(tmp_path), 'openprocessor_verify_x', dump, SPEC, schema_revision='9999_future'
        )


# ---- the live database is never named by accident ---------------------------------------------------------


def test_the_live_database_name_is_refused_on_any_server(tmp_path: Path, no_server: None) -> None:
    live = DatabaseSettings.from_env().name
    with pytest.raises(LiveDatabaseError):
        dump_restore.restore_into(
            _server(tmp_path),
            live,
            tmp_path / 'd.dump',
            SPEC,
            schema_revision=_head(),
        )
    with pytest.raises(LiveDatabaseError):
        dump_restore.count_tables(_server(tmp_path), live)


def test_the_live_server_is_refused_under_another_name_without_the_flag(
    tmp_path: Path, no_server: None
) -> None:
    live = DatabaseSettings.from_env()
    server = Server(
        replace(_settings(tmp_path), direct_host=live.direct_host, port=live.port), False
    )
    with pytest.raises(LiveDatabaseError):
        dump_restore.restore_into(
            server, 'openprocessor_restore_1', tmp_path / 'd.dump', SPEC, schema_revision=_head()
        )
    with pytest.raises(LiveDatabaseError):
        dump_restore.count_tables(server, 'openprocessor_restore_1')


def test_the_live_flag_lets_the_restore_name_the_live_server(
    tmp_path: Path, no_server: None
) -> None:
    live = DatabaseSettings.from_env()
    server = Server(
        replace(_settings(tmp_path), direct_host=live.direct_host, port=live.port), False
    )
    with pytest.raises(NoServerError):  # past the refusal, at the first connection
        dump_restore.restore_into(
            server,
            'openprocessor_restore_1',
            tmp_path / 'd.dump',
            SPEC,
            schema_revision=_head(),
            allow_live=True,
        )


# ---- the dump out of the repository -----------------------------------------------------------------------


class FakeSource:
    def __init__(self, *, partial: bool = False, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, str, Path]] = []
        self.partial = partial
        self.error = error

    def dump(self, snapshot: str, file: str, target: Path, *, timeout_s: float) -> None:
        self.calls.append((snapshot, file, target))
        if self.partial:
            target.write_bytes(b'half a dump')
        if self.error is not None:
            raise self.error
        target.write_bytes(b'PGDMP whole')


def test_the_run_dump_is_written_into_the_scratch_folder(tmp_path: Path) -> None:
    source = FakeSource()
    path = dump_restore.dump_to_scratch(
        source, _run({'database_size_bytes': 10}), tmp_path / 'scratch'
    )
    assert path == tmp_path / 'scratch' / 'openprocessor.dump'
    assert source.calls == [(SNAPSHOT, '/openprocessor.dump', path)]
    assert path.read_bytes() == b'PGDMP whole'


def test_a_full_scratch_folder_refuses_before_restic_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple('usage', 'total used free')  # the shape shutil returns
    monkeypatch.setattr(
        'src.clients.storage.scratch.shutil.disk_usage', lambda _p: usage(100, 100, 5)
    )
    source = FakeSource()
    with pytest.raises(NotEnoughSpaceError) as caught:
        dump_restore.dump_to_scratch(source, _run({'database_size_bytes': 10_000}), tmp_path)
    assert caught.value.code == 'not_enough_space'
    assert source.calls == []
    assert not (tmp_path / 'openprocessor.dump').exists()


def test_a_failed_restic_dump_leaves_no_partial_file(tmp_path: Path) -> None:
    source = FakeSource(partial=True, error=ResticFailedError('restic dump failed'))
    with pytest.raises(ResticFailedError):
        dump_restore.dump_to_scratch(source, _run({'database_size_bytes': 10}), tmp_path)
    assert source.calls
    assert not (tmp_path / 'openprocessor.dump').exists()


def test_a_run_without_a_database_snapshot_is_not_dumped(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='no database snapshot'):
        dump_restore.dump_to_scratch(FakeSource(), _run({}, snapshot=None), tmp_path)


# ---- pg_restore ---------------------------------------------------------------------------------------


def test_pg_restore_runs_as_the_superuser_with_jobs_and_exit_on_error(tmp_path: Path) -> None:
    dump = tmp_path / 'openprocessor.dump'
    argv = dump_restore.restore_command(_server(tmp_path), 'openprocessor_verify_x', dump)
    assert argv[0] == 'pg_restore'
    assert argv[argv.index('--username') + 1] == 'op_super'
    assert argv[argv.index('--host') + 1] == 'scratch.test'
    assert argv[argv.index('--port') + 1] == '5499'
    assert argv[argv.index('--dbname') + 1] == 'openprocessor_verify_x'
    assert argv[argv.index('--jobs') + 1] == '4'
    assert '--exit-on-error' in argv
    assert '--no-password' in argv
    assert '--single-transaction' not in argv  # incompatible with --jobs
    assert argv[-1] == str(dump)
    assert 'super-secret-pw' not in ' '.join(argv)


def _fake_pg_restore(folder: Path, *, exit_code: int, stderr: str = '') -> Path:
    """A ``pg_restore`` that writes what it was given to ``seen.json`` and exits."""
    script = folder / 'bin' / 'pg_restore'
    script.parent.mkdir(exist_ok=True)
    seen = folder / 'seen.json'
    script.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, sys\n'
        'passfile = os.environ.get("PGPASSFILE")\n'
        f'json.dump({{"argv": sys.argv[1:], "env": sorted(os.environ), "passfile": passfile,\n'
        '           "pass_mode": oct(os.stat(passfile).st_mode & 0o777),\n'
        f'           "pass_text": open(passfile).read()}}, open({str(seen)!r}, "w"))\n'
        f'sys.stderr.write({stderr!r})\n'
        f'sys.exit({exit_code})\n',
        encoding='utf-8',
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script.parent


def test_pg_restore_gets_the_superuser_in_a_password_file_that_is_removed_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = _fake_pg_restore(tmp_path, exit_code=0)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    work = tmp_path / 'work'
    work.mkdir()
    dump = work / 'openprocessor.dump'
    dump.write_bytes(b'PGDMP')
    dump_restore._run_pg_restore(_server(tmp_path), 'openprocessor_verify_x', dump, 30.0)
    seen = json.loads((tmp_path / 'seen.json').read_text(encoding='utf-8'))
    assert seen['pass_mode'] == '0o600'
    assert seen['pass_text'].startswith(
        'scratch.test:5499:openprocessor_verify_x:op_super:super-secret-pw'
    )
    assert 'PGPASSWORD' not in seen['env']
    assert [p.name for p in work.iterdir()] == ['openprocessor.dump']  # the password file is gone


def test_a_pg_restore_failure_is_a_restore_failed_error_with_its_complaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = _fake_pg_restore(
        tmp_path, exit_code=1, stderr='pg_restore: error: unexpected end of file'
    )
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    dump = tmp_path / 'openprocessor.dump'
    dump.write_bytes(b'PGDMP')
    with pytest.raises(RestoreFailedError, match='unexpected end of file'):
        dump_restore._run_pg_restore(_server(tmp_path), 'openprocessor_verify_x', dump, 30.0)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith('pgpass-')]


def test_a_pg_restore_that_runs_too_long_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / 'bin' / 'pg_restore'
    script.parent.mkdir()
    script.write_text('#!/bin/sh\nexec sleep 30\n', encoding='utf-8')
    script.chmod(0o755)
    monkeypatch.setenv('PATH', f'{script.parent}:{os.environ["PATH"]}')
    dump = tmp_path / 'openprocessor.dump'
    dump.write_bytes(b'PGDMP')
    with pytest.raises(RestoreFailedError, match='longer than'):
        dump_restore._run_pg_restore(_server(tmp_path), 'openprocessor_verify_x', dump, 0.5)
