"""An upgrade that stops part way is resumed by running the installer again; nothing is lost.

Found on a real install: an upgrade backed up the install, switched the files and `.env` to the new images and
then stopped in model setup, before `db-migrate`. The database was still at the old schema. The re-run took its
pre-upgrade dump from the install's own `.env`, which now named the new images, and the new image refused the old
schema (`schema_not_current`): the upgrade could not go on and could not start over. The installer now records the
upgrade in `.install/state.json` when the backup is whole, and a re-run resumes from that backup instead of
dumping again. The record goes once the new release has migrated the database and passed its health check.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest
from installer_harness import PROJECT, RELEASE, add_release, install, installed_version
from installer_snapshots import LATER, NEXT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed
    from installer_snapshots import Restore

RECORD = ('upgrade_from_version', 'upgrade_from_image_tag', 'upgrade_backup')


def _state(inst: Path) -> dict[str, object]:
    return json.loads((inst / '.install' / 'state.json').read_text())


def _compose_calls(shimmed: Shimmed) -> list[str]:
    return [
        ln.split(' -p ', 1)[-1]
        for ln in shimmed.log.read_text().splitlines()
        if ln.startswith('docker compose')
    ]


def _dumps(shimmed: Shimmed) -> list[str]:
    return [c for c in _compose_calls(shimmed) if 'scripts.backup.cli now ' in c]


def _backup_worker_ups(shimmed: Shimmed) -> list[str]:
    return [c for c in _compose_calls(shimmed) if ' up ' in c and c.endswith(' backup-worker')]


def test_an_upgrade_that_stops_after_the_files_switched_leaves_a_record_of_where_it_started(
    shimmed: Shimmed, restore: Restore
) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    state = _state(inst)
    assert state['version'] == NEXT
    assert state['upgrade_from_version'] == RELEASE
    (backup,) = (inst / 'backups').iterdir()
    assert state['upgrade_backup'] == f'backups/{backup.name}'
    assert 'upgrade_from_image_tag' in state
    # the backup is the install as it was: its own state holds the old version and no record
    kept = json.loads((backup / '.install' / 'state.json').read_text())
    assert kept['version'] == RELEASE
    assert not any(k in kept for k in RECORD)


@pytest.mark.parametrize('target', [NEXT, LATER], ids=['same-release', 'later-release'])
def test_a_rerun_of_an_interrupted_upgrade_resumes_without_a_new_dump(
    shimmed: Shimmed, restore: Restore, target: str
) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    (backup,) = (inst / 'backups').iterdir()
    # what the real defect looked like: the only image that reads the backup tables refuses the schema
    shimmed.flag('backup_cli_fail')
    shimmed.flag('postgres_volume')
    (shimmed.state / 'postgres_container').unlink(missing_ok=True)
    done = install(shimmed, '--version', target, '--yes')
    text = done.stderr + done.stdout
    assert done.returncode == 0, text[-2500:]
    assert not _dumps(shimmed)
    assert not _backup_worker_ups(shimmed)
    assert not any(c.endswith(' up -d --wait postgres') for c in _compose_calls(shimmed))
    assert 'could not back up' not in text
    assert (
        f'an earlier upgrade from {RELEASE} stopped before it finished; resuming it, '
        f'keeping the backup taken at {inst}/backups/{backup.name}'
    ) in text
    assert installed_version(inst) == target
    assert [b.name for b in (inst / 'backups').iterdir()] == [backup.name]


def test_a_completed_upgrade_clears_the_record_and_keeps_the_backup(
    shimmed: Shimmed, restore: Restore
) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    (backup,) = (inst / 'backups').iterdir()
    done = install(shimmed, '--version', LATER, '--yes')
    assert done.returncode == 0, done.stderr[-2500:]
    state = _state(inst)
    assert not any(k in state for k in RECORD)
    assert state['health'] == 'ok'
    assert backup.is_dir()
    assert f'the upgrade from {RELEASE} is done' in done.stderr + done.stdout


def test_an_upgrade_that_goes_through_clears_its_record(shimmed: Shimmed, tmp_path: Path) -> None:
    shimmed.flag('postgres_container')
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2500:]
    assert not any(k in _state(shimmed.root / 'inst') for k in RECORD)


def test_a_normal_upgrade_from_a_healthy_install_still_takes_its_dump(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    shimmed.flag('postgres_container')
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    shimmed.log.write_text('')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2500:]
    assert len(_dumps(shimmed)) == 1
    assert 'resuming it' not in done.stderr + done.stdout


def test_a_failed_pre_upgrade_check_leaves_no_record(shimmed: Shimmed, tmp_path: Path) -> None:
    """A stop before the commit puts the files and state back from the backup: the install is as it was."""
    shimmed.flag('postgres_container')
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    shimmed.flag('backup_cli_fail')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode != 0
    assert not any(k in _state(shimmed.root / 'inst') for k in RECORD)


def test_a_missing_backup_refuses_and_names_the_way_out(shimmed: Shimmed, restore: Restore) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    (backup,) = (inst / 'backups').iterdir()
    shutil.rmtree(backup)
    before = (inst / '.install' / 'state.json').read_bytes()
    done = install(shimmed, '--version', LATER, '--yes')
    text = done.stderr + done.stdout
    assert done.returncode != 0
    assert (
        f'an earlier upgrade from {RELEASE} stopped before it finished, and the backup taken before it '
        f'({inst}/backups/{backup.name}) is missing or not whole'
    ) in text
    assert '--rollback' in text
    assert not _dumps(shimmed)
    assert installed_version(inst) == NEXT
    assert (inst / '.install' / 'state.json').read_bytes() == before


def test_a_backup_of_another_version_is_not_trusted(shimmed: Shimmed, restore: Restore) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    (backup,) = (inst / 'backups').iterdir()
    state = backup / '.install' / 'state.json'
    state.write_text(state.read_text().replace(f'"version": "{RELEASE}"', '"version": "v0.0.1"'))
    done = install(shimmed, '--version', LATER, '--yes')
    assert done.returncode != 0
    assert 'is missing or not whole' in done.stderr + done.stdout


def test_a_backup_without_its_env_is_not_trusted(shimmed: Shimmed, restore: Restore) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    (backup,) = (inst / 'backups').iterdir()
    (backup / '.env').unlink()
    done = install(shimmed, '--version', LATER, '--yes')
    assert done.returncode != 0
    assert 'is missing or not whole' in done.stderr + done.stdout


def test_a_record_cannot_point_outside_backups(shimmed: Shimmed, restore: Restore) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    state = inst / '.install' / 'state.json'
    text = state.read_text()
    (backup,) = (inst / 'backups').iterdir()
    state.write_text(text.replace(f'backups/{backup.name}', f'backups/../{inst.name}/.install/x'))
    done = install(shimmed, '--version', LATER, '--yes')
    assert done.returncode != 0
    assert 'is missing or not whole' in done.stderr + done.stdout


def test_rollback_after_an_interrupted_upgrade_restores_the_old_install_and_the_record_goes(
    shimmed: Shimmed, restore: Restore
) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    assert (inst / 'backups').is_dir()
    done = shimmed.run(
        ['--rollback', '--unattended', '--yes', '--dir', 'inst', '--project', PROJECT]
    )
    assert done.returncode == 0, done.stderr[-2500:]
    state = _state(inst)
    assert state['version'] == RELEASE
    assert not any(k in state for k in RECORD)


def test_start_after_a_no_start_upgrade_clears_the_record_once_the_api_is_ready(
    shimmed: Shimmed, restore: Restore
) -> None:
    """`--no-start` leaves the record (nothing was migrated or probed); the first `start` that passes the
    readiness wait is the health check that ends the upgrade, the rule of the installer's own run."""
    inst = restore('interrupted_upgrade', shimmed)
    assert all(k in _state(inst) for k in RECORD)
    (backup,) = (inst / 'backups').iterdir()
    shimmed.flag('allow_mutations')
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stdout + done.stderr
    assert not any(k in _state(inst) for k in RECORD)
    assert backup.is_dir()
    assert 'the upgrade is done' in done.stdout + done.stderr


def test_start_that_is_still_loading_keeps_the_upgrade_record(
    shimmed: Shimmed, restore: Restore
) -> None:
    inst = restore('interrupted_upgrade', shimmed)
    shimmed.flag('allow_mutations')
    shimmed.flag('api_not_ready')
    done = cli(shimmed, inst, 'start', OP_READY_TIMEOUT='1')
    assert done.returncode == 2, done.stdout + done.stderr
    assert all(k in _state(inst) for k in RECORD)
