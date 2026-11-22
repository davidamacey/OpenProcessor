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
