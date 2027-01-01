"""An upgrade takes a restore point (`backup now` to the default target) before any file or schema
changes, whether the stack is running or stopped, and refuses to go on when it fails.

The new release's `start` runs `db-migrate`, which migrates the schema; the dump taken here is the
only way back. A stopped stack (`openprocessor stop`, then `upgrade`) used to skip the dump because
`compose ps -q postgres` lists running containers only.
Docs: https://docs.docker.com/reference/cli/docker/compose/ps/ (`-a` includes stopped containers),
https://restic.readthedocs.io/en/stable/040_backup.html.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import RELEASE, add_release, install, installed_version, private_release
from test_image_tag_mode import _local_images


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed
    from installer_snapshots import Restore

NEXT = 'v9.9.10'


def _compose_calls(shimmed: Shimmed) -> list[str]:
    return [
        ln.split(' -p ', 1)[-1]
        for ln in shimmed.log.read_text().splitlines()
        if ln.startswith('docker compose')
    ]


def _backups(shimmed: Shimmed) -> list[str]:
    """The restore points the upgrade asked for: one `backup now` run of the server half each."""
    return [c for c in _compose_calls(shimmed) if 'scripts.backup.cli now ' in c]


def _upgrade(shimmed: Shimmed, tmp_path: Path, *left_by_the_install: str):
    """An install, the state it left behind (flags of the docker shim), then the upgrade."""
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    for flag in left_by_the_install:
        shimmed.flag(flag)
    shimmed.log.write_text('')
    return install(shimmed, '--version', NEXT, '--yes')


def test_a_running_postgres_is_dumped_before_the_files_change(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_backups(shimmed)) == 1
    assert not any(' up -d --wait postgres' in c for c in _compose_calls(shimmed))


def test_a_stopped_postgres_is_started_alone_dumped_and_stopped_again(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_stopped_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_backups(shimmed)) == 1
    calls = _compose_calls(shimmed)
    up = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait postgres'))
    dump = next(
        i for i, c in enumerate(calls) if 'scripts.backup.cli now --offline --target local' in c
    )
    stop = next(i for i, c in enumerate(calls) if c.endswith(' stop postgres'))
    assert up < dump < stop


def test_an_install_that_never_started_has_nothing_to_dump(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert not _backups(shimmed)
    assert not _backups(shimmed)


def test_a_failed_dump_stops_the_upgrade_before_anything_changes(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_stopped_container')
    shimmed.flag('backup_cli_fail')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode != 0
    assert 'files, .env and state were not changed' in done.stderr + done.stdout
    assert installed_version(shimmed.root / 'inst') == RELEASE
    assert any(c.endswith(' stop postgres') for c in _compose_calls(shimmed))


def test_a_stopped_stack_whose_container_was_removed_is_still_dumped(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """`openprocessor stop` is `compose down`: no container, the data volume stays."""
    done = _upgrade(shimmed, tmp_path, 'postgres_volume')
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_backups(shimmed)) == 1
    calls = _compose_calls(shimmed)
    up = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait postgres'))
    dump = next(
        i for i, c in enumerate(calls) if 'scripts.backup.cli now --offline --target local' in c
    )
    rm = next(i for i, c in enumerate(calls) if c.endswith(' rm -s -f postgres'))
    assert up < dump < rm
    assert not any(c.endswith(' stop postgres') for c in calls)
    assert not (shimmed.state / 'postgres_container').exists()


def test_a_data_dir_install_with_no_container_is_dumped(shimmed: Shimmed, tmp_path: Path) -> None:
    data = tmp_path / 'opdata'
    (data / 'postgres').mkdir(parents=True)
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    with (shimmed.root / 'inst' / '.env').open('a') as fh:
        fh.write(f'OP_DATA_DIR={data}\n')
    shimmed.log.write_text('')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_backups(shimmed)) == 1


def test_a_failed_start_of_a_removed_postgres_stops_the_upgrade(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    done = _upgrade(shimmed, tmp_path, 'postgres_volume', 'pg_up_fail')
    assert done.returncode != 0
    assert 'files, .env and state were not changed' in done.stderr + done.stdout
    assert installed_version(shimmed.root / 'inst') == RELEASE
    assert not _backups(shimmed)
    assert any(c.endswith(' rm -s -f postgres') for c in _compose_calls(shimmed))


def test_the_dump_of_a_data_dir_install_starts_postgres_with_the_data_dir_overlay(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """Without the overlay postgres comes up on a new empty named volume and `pg_dump` finds no role."""
    data = tmp_path / 'opdata'
    (data / 'postgres').mkdir(parents=True)
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    with (inst / '.env').open('a') as fh:
        fh.write(f'OP_DATA_DIR={data}\n')
    shimmed.log.write_text('')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2000:]
    calls = _compose_calls(shimmed)
    up = next(c for c in calls if c.endswith(' up -d --wait postgres'))
    assert (
        f'-f {inst.resolve()}/docker-compose.yml -f {inst.resolve()}/deploy/compose/docker-compose.data-dir.yml'
        in up
    )


def test_with_the_api_running_the_dump_is_the_direct_tool_not_the_api_with_a_key(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """The installer has no API key (the backup routes are admin routes). The server half's `--offline`
    is the same direct call as `--direct` and is known to every release that has a backup command; `--direct`
    is not (an older install's tool answers "unrecognized arguments")."""
    shimmed.flag('postgres_container')
    shimmed.flag('api_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    calls = _backups(shimmed)
    assert len(calls) == 1
    assert 'now --offline --target local' in calls[0]
    assert '--direct' not in ' '.join(_compose_calls(shimmed))


def test_the_dump_never_starts_the_migration(shimmed: Shimmed, tmp_path: Path) -> None:
    """The restore point is of the data as the running release left it. Starting backup-worker through its
    `depends_on` would run db-migrate first, so the point would be taken after the schema changed."""
    shimmed.flag('postgres_stopped_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    calls = _compose_calls(shimmed)
    assert 'db-migrate' not in ' '.join(calls)
    worker_up = [c for c in calls if c.endswith(' backup-worker') and ' up ' in c]
    assert worker_up
    assert all(' --no-deps ' in c for c in worker_up)
    (dump,) = _backups(shimmed)
    assert ' run --rm --no-deps ' in dump
    # its own dependencies are satisfied first: valkey (and postgres) before the worker
    i_valkey = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait valkey'))
    i_worker = next(i for i, c in enumerate(calls) if c in worker_up)
    assert i_valkey < i_worker < calls.index(dump)


def test_what_the_dump_started_is_stopped_again(shimmed: Shimmed, tmp_path: Path) -> None:
    shimmed.flag('postgres_stopped_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    calls = _compose_calls(shimmed)
    dump = calls.index(_backups(shimmed)[0])
    stops = [c.rsplit(' ', 1)[-1] for c in calls[dump:] if ' stop ' in c]
    assert stops[:3] == ['backup-worker', 'valkey', 'postgres']


def test_a_running_worker_and_valkey_are_left_running(shimmed: Shimmed, tmp_path: Path) -> None:
    shimmed.flag('postgres_container')
    shimmed.flag('valkey_container')
    shimmed.flag('backup-worker_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    calls = _compose_calls(shimmed)
    assert len(_backups(shimmed)) == 1
    dump = calls.index(_backups(shimmed)[0])
    window = calls[: dump + 3]
    assert not any(
        (' up ' in c or ' stop ' in c) and ('backup-worker' in c or 'valkey' in c) for c in window
    )


def test_the_dump_uses_the_images_of_the_install_not_the_new_ones(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """The backup tables are in the database: the new release's code does not know the schema the running
    release left (its migration has not run), so the old images take the point even when the caller
    exported the new tag."""
    shimmed.flag('postgres_container')
    _local_images(shimmed, 'newrepo', 'newtag')
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    shimmed.log.write_text('')
    done = install(
        shimmed,
        '--version',
        NEXT,
        '--yes',
        OP_IMAGE_TAG='newtag',
        OP_IMAGE_REPO='newrepo',
        OP_API_IMAGE='newrepo/openprocessor:newtag',
    )
    assert done.returncode == 0, done.stderr[-2000:]
    log = (shimmed.state / 'run_env.log').read_text()
    assert 'run OP_IMAGE_TAG=<unset> OP_IMAGE_REPO=<unset> OP_API_IMAGE=<unset>' in log
    # the queue consumer started for the dump is the old release's too, not the exported new image
    ups = (shimmed.state / 'up_env.log').read_text().splitlines()
    dump_ups = [ln for ln in ups if ' valkey ' in ln or ' backup-worker ' in ln]
    assert dump_ups, ups
    assert all(
        'OP_IMAGE_TAG=<unset> OP_IMAGE_REPO=<unset> OP_API_IMAGE=<unset>' in ln for ln in dump_ups
    ), dump_ups


def test_an_install_without_a_backup_place_is_upgraded_with_a_clear_warning(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_container')
    shimmed.flag('backup_no_place')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert not _backups(shimmed)
    text = done.stderr + done.stdout
    assert 'no backup place' in text
    assert 'backup init' in text
    assert installed_version(shimmed.root / 'inst') == NEXT


def _mark_release_installer(shimmed: Shimmed, tmp_path: Path) -> None:
    """Make the installer of the release about to be built differ from the one that runs: it says so when it runs.
    Edits this test's own copy of the release, never the shared one."""
    private_release(shimmed, tmp_path)
    script = shimmed.release / 'raw' / RELEASE / 'setup-openprocessor.sh'
    text = script.read_text()
    assert '    parse_args "$@"\n' in text
    script.write_text(
        text.replace(
            '    parse_args "$@"\n',
            '    echo "RELEASE-INSTALLER-RAN" >&2\n    parse_args "$@"\n',
            1,
        )
    )


def test_an_upgrade_is_run_by_the_release_installer_not_the_installed_copy(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_container')
    assert install(shimmed).returncode == 0
    _mark_release_installer(shimmed, tmp_path)
    add_release(shimmed, tmp_path, NEXT)
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stderr.count('RELEASE-INSTALLER-RAN') == 1
    assert 'handing the upgrade to the verified' in done.stderr + done.stdout
    assert installed_version(shimmed.root / 'inst') == NEXT
    assert len(_backups(shimmed)) == 1


def _mark_install_unfinished(shimmed: Shimmed) -> None:
    """The state an install stopped during model setup leaves: files placed, health never run."""
    state = shimmed.root / 'inst' / '.install' / 'state.json'
    state.write_text(state.read_text().replace('"health": "ok"', '"health": "not-run"'))
    assert '"health": "not-run"' in state.read_text()


def test_a_rerun_of_an_install_that_never_finished_resumes_without_a_backup(
    shimmed: Shimmed,
    restore: Restore,
) -> None:
    """A half-installed dir has no data worth a restore point and no schema for the dump to read."""
    restore('installed', shimmed)
    _mark_install_unfinished(shimmed)
    shimmed.flag('postgres_volume')
    shimmed.flag('backup_cli_fail')
    shimmed.log.write_text('')
    done = install(shimmed)
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'could not back up' not in done.stderr + done.stdout
    assert 'never finished' in done.stdout + done.stderr
    assert not _backups(shimmed)
    assert '"health": "ok"' in (shimmed.root / 'inst' / '.install' / 'state.json').read_text()


def test_an_unfinished_upgrade_that_has_a_backup_is_still_backed_up(
    shimmed: Shimmed, restore: Restore
) -> None:
    restore('installed', shimmed)
    _mark_install_unfinished(shimmed)
    (shimmed.root / 'inst' / 'backups' / '20260101T000000Z').mkdir(parents=True)
    shimmed.flag('postgres_volume')
    shimmed.flag('backup_cli_fail')
    done = install(shimmed)
    assert done.returncode != 0
    assert 'could not back up the current install' in done.stderr + done.stdout
