"""An upgrade dumps the database before any file or schema changes, whether the stack is running
or stopped, and refuses to go on when the dump fails.

The new release's `start` runs `db-migrate`, which migrates the schema; the dump taken here is the
only way back. A stopped stack (`openprocessor stop`, then `upgrade`) used to skip the dump because
`compose ps -q postgres` lists running containers only.
Docs: https://docs.docker.com/reference/cli/docker/compose/ps/ (`-a` includes stopped containers),
https://www.postgresql.org/docs/current/app-pgdump.html.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import RELEASE
from test_lifecycle import _add_release, _installed_version, install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

NEXT = 'v9.9.10'


def _compose_calls(shimmed: Shimmed) -> list[str]:
    return [
        ln.split(' -p ', 1)[-1]
        for ln in shimmed.log.read_text().splitlines()
        if ln.startswith('docker compose')
    ]


def _dumps(inst: Path) -> list[Path]:
    return sorted((inst / 'db-backups').glob('openprocessor-*.dump'))


def _upgrade(shimmed: Shimmed, tmp_path: Path):
    _add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    shimmed.log.write_text('')
    return install(shimmed, '--version', NEXT, '--yes')


def test_a_running_postgres_is_dumped_before_the_files_change(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_dumps(shimmed.root / 'inst')) == 1
    assert not any(' up -d --wait postgres' in c for c in _compose_calls(shimmed))


def test_a_stopped_postgres_is_started_alone_dumped_and_stopped_again(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_stopped_container')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_dumps(shimmed.root / 'inst')) == 1
    calls = _compose_calls(shimmed)
    up = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait postgres'))
    dump = next(i for i, c in enumerate(calls) if 'exec -T postgres pg_dump' in c)
    stop = next(i for i, c in enumerate(calls) if c.endswith(' stop postgres'))
    assert up < dump < stop


def test_an_install_that_never_started_has_nothing_to_dump(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert not _dumps(shimmed.root / 'inst')
    assert not any('pg_dump' in c for c in _compose_calls(shimmed))


def test_a_failed_dump_stops_the_upgrade_before_anything_changes(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_stopped_container')
    shimmed.flag('pg_dump_fail')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode != 0
    assert 'nothing was changed' in done.stderr + done.stdout
    assert _installed_version(shimmed.root / 'inst') == RELEASE
    assert any(c.endswith(' stop postgres') for c in _compose_calls(shimmed))


def test_a_stopped_stack_whose_container_was_removed_is_still_dumped(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """`openprocessor stop` is `compose down`: no container, the data volume stays."""
    shimmed.flag('postgres_volume')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_dumps(shimmed.root / 'inst')) == 1
    calls = _compose_calls(shimmed)
    up = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait postgres'))
    dump = next(i for i, c in enumerate(calls) if 'exec -T postgres pg_dump' in c)
    rm = next(i for i, c in enumerate(calls) if c.endswith(' rm -s -f postgres'))
    assert up < dump < rm
    assert not any(c.endswith(' stop postgres') for c in calls)
    assert not (shimmed.state / 'postgres_container').exists()


def test_a_data_dir_install_with_no_container_is_dumped(shimmed: Shimmed, tmp_path: Path) -> None:
    data = tmp_path / 'opdata'
    (data / 'postgres').mkdir(parents=True)
    _add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    with (shimmed.root / 'inst' / '.env').open('a') as fh:
        fh.write(f'OP_DATA_DIR={data}\n')
    shimmed.log.write_text('')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(_dumps(shimmed.root / 'inst')) == 1


def test_a_failed_start_of_a_removed_postgres_stops_the_upgrade(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_volume')
    shimmed.flag('pg_up_fail')
    done = _upgrade(shimmed, tmp_path)
    assert done.returncode != 0
    assert 'nothing was changed' in done.stderr + done.stdout
    assert _installed_version(shimmed.root / 'inst') == RELEASE
    assert not _dumps(shimmed.root / 'inst')
    assert any(c.endswith(' rm -s -f postgres') for c in _compose_calls(shimmed))


def test_the_dump_of_a_data_dir_install_starts_postgres_with_the_data_dir_overlay(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """Without the overlay postgres comes up on a new empty named volume and `pg_dump` finds no role."""
    data = tmp_path / 'opdata'
    (data / 'postgres').mkdir(parents=True)
    _add_release(shimmed, tmp_path, NEXT)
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
        f'-f {inst.resolve()}/docker-compose.yml -f {inst.resolve()}/docker-compose.data-dir.yml'
        in up
    )
