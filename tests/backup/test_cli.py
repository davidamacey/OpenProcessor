"""``scripts/backup/cli.py``: what the command line decides without a database or a repository."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from scripts.backup import cli, gateway
from src.services.backup import targets


if TYPE_CHECKING:
    from pathlib import Path


class _Row:
    def __init__(
        self, name: str, kind: str = 'local', repository: str = '/backup/local/repository'
    ):
        self.name, self.kind, self.repository = name, kind, repository


def _as_gateway(stand_in: object) -> gateway.Gateway:
    """A stand-in that has only the methods the command under test calls, as the gateway it declares."""
    return cast('gateway.Gateway', stand_in)


def _point(run_id: str) -> gateway.Point:
    return gateway.Point(run_id, f'point {run_id}', 10, True, f'phrase {run_id}', '')


@pytest.mark.parametrize(
    ('repository', 'kind'),
    [
        ('s3:s3.example.com/bucket', 's3'),
        ('rest:https://host:8000/repo', 'rest'),
        ('/backup/local/repository', 'local'),
        ('/backup/local', 'local'),
        ('/backup/nas/repository', 'local'),
        ('/backup/nas', 'local'),
    ],
)
def test_the_kind_comes_from_the_repository(repository: str, kind: str) -> None:
    assert cli.kind_of(repository) == kind


@pytest.mark.parametrize(
    'repository', ['/etc/passwd', '/backup/localx/repo', '/backup/nasx/repo', 'sftp:host:/x', 's3']
)
def test_a_repository_the_worker_cannot_reach_is_refused(repository: str) -> None:
    with pytest.raises(cli.CliError):
        cli.kind_of(repository)


def test_the_recovery_sheet_names_files_and_never_a_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = 'hunter2-never-printed'
    folder = tmp_path / 'bucket'
    folder.mkdir()
    (folder / 'repository_password').write_text(secret)
    (folder / 'AWS_SECRET_ACCESS_KEY').write_text(secret)
    monkeypatch.setattr(targets, 'BACKUP_SECRETS_DIR', tmp_path)
    rows: Any = [_Row('local'), _Row('bucket', 's3', 's3:s3.example.com/b')]
    sheet = cli.recovery_sheet(rows, {'bucket': cli._credential_files('bucket')})
    assert secret not in sheet
    assert 'secrets/backup/local/repository_password' in sheet
    assert 'secrets/backup/bucket/AWS_SECRET_ACCESS_KEY' in sheet
    assert '`secrets/`' in sheet
    assert '`.env`' in sheet


def test_the_recovery_sheet_names_the_hosts_folder_not_the_containers() -> None:
    rows: Any = [
        _Row('local'),
        _Row('nas', 'local', '/backup/nas/repository'),
        _Row('bucket', 's3', 's3:s3.example.com/b'),
    ]
    hosts = {cli.LOCAL_ROOT: '/srv/library-backup/', cli.NAS_ROOT: '/mnt/share'}
    sheet = cli.recovery_sheet(rows, {}, hosts)
    assert 'where it is:   /srv/library-backup/repository' in sheet
    assert 'where it is:   /mnt/share/repository' in sheet
    assert 'where it is:   s3:s3.example.com/b' in sheet
    assert 'where it is:   /backup' not in sheet


def test_the_host_folder_comes_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, 'bind_script_actor', lambda _reason: None)
    monkeypatch.setattr(cli, '_all', lambda: [_Row('local')])
    assert cli.main(['recovery-sheet', '--host-dir', '/srv/lib']) == 0
    assert 'where it is:   /srv/lib/repository' in capsys.readouterr().out


def test_latest_is_the_newest_point_and_an_unknown_id_is_refused() -> None:
    points = [_point('b'), _point('a')]
    assert cli.pick_point(points, 'latest').run_id == 'b'
    assert cli.pick_point(points, 'a').run_id == 'a'
    with pytest.raises(cli.CliError):
        cli.pick_point(points, 'zzz')
    with pytest.raises(cli.CliError):
        cli.pick_point([], 'latest')


def test_a_bad_target_name_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, '_write', lambda work: pytest.fail('wrote a row'))
    code = cli.main(['target', 'add', 'Bad Name', '--repository', '/backup/local/x'])
    assert code == cli.EXIT_REFUSED
    assert 'a-z' in capsys.readouterr().err


def test_several_targets_need_a_choice() -> None:
    class Two:
        def targets(self) -> list[gateway.Target]:
            return [gateway.Target('1', 'local'), gateway.Target('2', 'bucket')]

    with pytest.raises(cli.CliError, match='--target'):
        cli._choose(_as_gateway(Two()), None)
    assert cli._choose(_as_gateway(Two()), 'bucket').target_id == '2'


def test_a_failed_job_exits_one_with_its_reason(capsys: pytest.CaptureFixture[str]) -> None:
    class Gate:
        def job(self, _id: str) -> gateway.JobState:
            return gateway.JobState('failed', '', 'target_missing', 'The disk is not there.', {})

    assert cli._follow(_as_gateway(Gate()), 'j', 'backup') == cli.EXIT_FAILED
    assert 'The disk is not there.' in capsys.readouterr().out


@pytest.mark.parametrize(('status', 'code', 'told'), [('completed', 0, True), ('failed', 1, False)])
def test_a_finished_backup_says_which_files_it_does_not_hold(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    code: int,
    told: bool,
) -> None:
    class Gate:
        def targets(self) -> list[gateway.Target]:
            return [gateway.Target('1', 'local')]

        def start_run(self, _target: gateway.Target) -> str:
            return 'j'

        def job(self, _id: str) -> gateway.JobState:
            return gateway.JobState(status, '', None, None, {})

    monkeypatch.setattr(cli, '_gateway', lambda _args: Gate())
    assert cli.cmd_now(cast('Any', type('Args', (), {'target': None}))) == code
    out = capsys.readouterr().out
    assert ('`secrets/`' in out) is told
    assert ('`.env`' in out) is told


def test_offline_is_not_an_option_of_restore() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(['restore', 'latest', '--offline'])


def test_direct_selects_the_direct_gateway_and_needs_no_api_key() -> None:
    args = cli.build_parser().parse_args(['now', '--direct'])
    assert isinstance(cli._gateway(args), gateway.DirectGateway)


@pytest.mark.parametrize(('given', 'expected'), [(['--run', 'run-7'], 'run-7'), ([], None)])
def test_verify_asks_for_the_restore_point_named_by_run(
    monkeypatch: pytest.MonkeyPatch, given: list[str], expected: str | None
) -> None:
    """``--run`` once shared its name with the handler the parser stores (``run=cmd_verify``), so the
    gateway was handed the function."""
    asked: list[Any] = []

    class _Gate:
        def start_verify(self, target: Any, run_id: str | None) -> str:
            asked.append(run_id)
            return 'job-1'

    monkeypatch.setattr(cli, '_gateway', lambda _args: _Gate())
    monkeypatch.setattr(cli, '_choose', lambda _gate, _name: _Row('local'))
    monkeypatch.setattr(cli, '_follow', lambda _gate, _job, _what: 0)
    args = cli.build_parser().parse_args(['verify', '--direct', *given])
    assert args.run is cli.cmd_verify
    assert cli.cmd_verify(args) == 0
    assert asked == [expected]


def test_a_database_that_never_answers_is_a_refusal_not_a_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def never(*_a: Any, **_k: Any) -> None:
        await asyncio.sleep(3600)

    monkeypatch.setattr(cli, 'DATABASE_READ_TIMEOUT_S', 0.2)
    monkeypatch.setattr(cli.command_line, 'list_targets', never)
    with pytest.raises(cli.CliError, match='database did not answer'):
        asyncio.run(cli._bounded_list())
