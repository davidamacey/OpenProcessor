"""Data exist, but .env or a password that belongs to them is gone: every script that would make a new one stops.

A new password does not open the old database, and a new .env does not name the folder the data lie in, so the
library would start empty. The check (scripts/lib/lost_files.sh) runs before anything is written, never asks, and
names the file, where a copy may lie and the ways on.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import (
    PROJECT,
    RELEASE,
    REPO_ROOT,
    add_release,
    install,
    installed_version,
    reset_mutations,
    run_bash,
)
from test_cli_project import cli
from test_image_tag_mode import _local_images


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst
LIB = REPO_ROOT / 'scripts' / 'lib' / 'lost_files.sh'
CONSENT = 9
NEXT = 'v9.9.10'
ENV = '.env'
SUPER = 'secrets/postgres/super_password'
TOKEN = 'secrets/library/token_key'
BACKUP = 'secrets/backup/local/repository_password'
FILES = (ENV, SUPER, TOKEN, BACKUP)


def _data(shimmed: Shimmed, inst: Path) -> None:
    """A database volume and a backup repository, as an install that was used leaves them."""
    shimmed.flag('postgres_volume', PROJECT)
    repository = inst / 'library-backup' / 'repository'
    repository.mkdir(parents=True, exist_ok=True)
    (repository / 'config').write_text('locked')
    reset_mutations(shimmed)


def _contents(inst: Path) -> dict[str, bytes]:
    """Every file a person could lose: the settings, the secrets and the release files."""
    return {
        str(p.relative_to(inst)): p.read_bytes()
        for p in inst.rglob('*')
        if p.is_file() and '.install' not in p.parts
    }


@pytest.mark.parametrize('how', ['missing', 'empty'])
@pytest.mark.parametrize('lost', FILES)
def test_a_rerun_over_data_stops_at_a_lost_file_and_changes_nothing(
    shimmed: Shimmed, inst: Path, lost: str, how: str
) -> None:
    _data(shimmed, inst)
    (inst / lost).unlink()
    if how == 'empty':
        (inst / lost).touch()
    before = _contents(inst)
    done = install(shimmed)
    said = done.stdout + done.stderr
    assert done.returncode == CONSENT, said[-3000:]
    assert f'{inst / lost}: ' in said
    assert all(f'{inst / other}: ' not in said for other in FILES if other != lost)
    assert 'Nothing was changed' in said
    assert _contents(inst) == before
    assert shimmed.mutating_docker_calls() == []


def test_without_a_terminal_and_without_unattended_it_stops_and_waits_for_nobody(
    shimmed: Shimmed, inst: Path
) -> None:
    _data(shimmed, inst)
    shimmed.flag('allow_mutations')
    (inst / TOKEN).unlink()
    done = shimmed.run(
        ['--dir', 'inst', '--project', PROJECT, '--version', RELEASE, '--tiers', 'core'], timeout=60
    )
    assert done.returncode == CONSENT, done.stderr[-3000:]
    assert str(inst / TOKEN) in done.stdout + done.stderr
    assert not (inst / TOKEN).exists()


def test_a_dry_run_says_the_same(shimmed: Shimmed, inst: Path) -> None:
    _data(shimmed, inst)
    (inst / SUPER).unlink()
    done = install(shimmed, '--dry-run')
    assert done.returncode == CONSENT, done.stderr[-3000:]
    assert str(inst / SUPER) in done.stdout + done.stderr


def test_yes_is_not_the_answer(shimmed: Shimmed, inst: Path) -> None:
    _data(shimmed, inst)
    (inst / ENV).unlink()
    assert install(shimmed, '--yes').returncode == CONSENT
    assert not (inst / ENV).exists()


@pytest.mark.parametrize('lost', [ENV, TOKEN])
def test_the_named_option_goes_on_with_a_new_file_after_the_restore_point(
    shimmed: Shimmed, inst: Path, lost: str
) -> None:
    _data(shimmed, inst)
    (inst / lost).unlink()
    kept = {f: (inst / f).read_bytes() for f in FILES[1:] if f != lost}
    done = install(shimmed, '--accept-lost-files')
    assert done.returncode == 0, done.stderr[-3000:]
    assert (inst / lost).stat().st_size > 0
    assert {f: (inst / f).read_bytes() for f in kept} == kept
    assert (inst / 'library-backup' / 'repository' / 'config').read_text() == 'locked'
    assert any('scripts.backup.cli now' in ln for ln in shimmed.mutating_docker_calls())
    (saved,) = (inst / 'backups').iterdir()
    assert f'COMPOSE_PROJECT_NAME={PROJECT}' in (saved / ENV).read_text().splitlines()


def test_the_restore_point_of_an_image_tag_install_runs_in_its_own_images(
    shimmed: Shimmed, inst: Path
) -> None:
    _local_images(shimmed, 'opinst', 'localtest')
    first = install(shimmed, '--image-tag', 'localtest', OP_IMAGE_REPO='opinst')
    assert first.returncode == 0, first.stderr[-3000:]
    _data(shimmed, inst)
    (inst / ENV).unlink()
    done = install(
        shimmed, '--image-tag', 'localtest', '--accept-lost-files', OP_IMAGE_REPO='opinst'
    )
    assert done.returncode == 0, done.stderr[-3000:]
    newest = max((inst / 'backups').iterdir())
    assert 'OP_IMAGE_TAG=localtest' in (newest / ENV).read_text().splitlines()


BUCKET = ('--storage', 'bucket', '--storage-url', 's3://my-photos')
ENDPOINT = 'https://s3.example'


@pytest.mark.parametrize(
    ('made_with', 'named_again', 'url'),
    [
        (BUCKET, BUCKET, 's3://my-photos'),
        ((*BUCKET, '--storage-endpoint', ENDPOINT), BUCKET, 's3://my-photos'),
        (('--storage', 'local-s3'), (), 's3://openprocessor'),
    ],
)
def test_a_new_env_keeps_the_library_on_its_bucket(
    shimmed: Shimmed, made_with: tuple[str, ...], named_again: tuple[str, ...], url: str
) -> None:
    assert install(shimmed, *made_with).returncode == 0
    inst = shimmed.root / 'inst'
    _data(shimmed, inst)
    (inst / ENV).unlink()
    if named_again:
        unnamed = install(shimmed, '--accept-lost-files')
        assert (ENDPOINT in unnamed.stdout + unnamed.stderr) == (ENDPOINT in made_with)
        assert unnamed.returncode == CONSENT, unnamed.stderr[-3000:]
        assert 'name it again: --storage bucket' in unnamed.stdout + unnamed.stderr
        assert not (inst / ENV).exists()
        assert shimmed.mutating_docker_calls() == []
    done = install(shimmed, '--accept-lost-files', *named_again)
    assert done.returncode == 0, done.stderr[-3000:]
    assert f'OP_STORAGE_URL={url}' in (inst / ENV).read_text().splitlines()
    if ENDPOINT in made_with:
        managed = (inst / '.install' / 'managed.env').read_text().splitlines()
        assert f'OP_STORAGE_S3_ENDPOINT={ENDPOINT}' in managed


@pytest.mark.parametrize(
    ('choice', 'url'), [(BUCKET, 's3://my-photos'), (('--storage', 'local'), 'file:///data/store')]
)
def test_a_bucket_key_alone_asks_which_storage_it_was(
    shimmed: Shimmed, inst: Path, choice: tuple[str, ...], url: str
) -> None:
    """Settings written by hand leave only the key file, and so does a `storage move` that failed late."""
    _data(shimmed, inst)
    (inst / ENV).unlink()
    key = inst / 'secrets' / 'storage_s3' / 'access_key_id'
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text('id')
    unnamed = install(shimmed, '--accept-lost-files')
    assert unnamed.returncode == CONSENT, unnamed.stderr[-3000:]
    assert 'or --storage local' in unnamed.stdout + unnamed.stderr
    done = install(shimmed, '--accept-lost-files', *choice)
    assert done.returncode == 0, done.stderr[-3000:]
    assert f'OP_STORAGE_URL={url}' in (inst / ENV).read_text().splitlines()


def test_a_run_with_a_new_env_that_fails_late_is_resumed_by_a_plain_one(
    shimmed: Shimmed, inst: Path
) -> None:
    _data(shimmed, inst)
    (inst / ENV).unlink()
    shimmed.flag('up_fail')
    assert install(shimmed, '--accept-lost-files').returncode not in (0, CONSENT)
    (shimmed.state / 'up_fail').unlink()
    done = install(shimmed)
    assert done.returncode == 0, done.stderr[-3000:]


def test_the_option_does_not_lock_the_old_backup_copies_out(shimmed: Shimmed, inst: Path) -> None:
    """A new password does not open the repository; renaming its folder keeps the copies and begins new ones."""
    _data(shimmed, inst)
    (inst / BACKUP).unlink()
    done = install(shimmed, '--accept-lost-files')
    said = done.stdout + done.stderr
    assert done.returncode == CONSENT
    assert not (inst / BACKUP).exists()
    assert f'rename the folder {inst}/library-backup/repository' in said
    assert 'To go on with new files' not in said
    (inst / 'library-backup' / 'repository').rename(inst / 'library-backup' / 'repository.old')
    assert cli(shimmed, inst, 'backup', 'init').returncode == 0
    assert (inst / BACKUP).stat().st_size > 0


def test_an_upgrade_does_not_go_on_without_the_installed_versions_env(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    add_release(shimmed, tmp_path, NEXT)
    _data(shimmed, inst)
    (inst / ENV).unlink()
    done = install(shimmed, '--version', NEXT, '--yes', '--accept-lost-files')
    assert done.returncode == CONSENT, done.stderr[-3000:]
    assert 'an upgrade needs the .env of the installed version' in done.stdout + done.stderr
    assert not (inst / ENV).exists()
    assert installed_version(inst) == RELEASE


def test_the_variable_counts_only_for_the_project_it_names(shimmed: Shimmed, inst: Path) -> None:
    _data(shimmed, inst)
    (inst / TOKEN).unlink()
    assert install(shimmed, OP_ACCEPT_LOST_FILES='another').returncode == CONSENT
    done = install(shimmed, OP_ACCEPT_LOST_FILES=PROJECT)
    assert done.returncode == 0, done.stderr[-3000:]


def test_the_option_never_makes_a_new_password_for_an_old_database(
    shimmed: Shimmed, inst: Path
) -> None:
    _data(shimmed, inst)
    (inst / SUPER).unlink()
    done = install(shimmed, '--accept-lost-files')
    said = done.stdout + done.stderr
    assert done.returncode == CONSENT
    assert not (inst / SUPER).exists()
    assert '--dir and --project' in said
    assert 'To go on with new files' not in said


def test_the_newest_copy_of_the_settings_is_named(shimmed: Shimmed, inst: Path) -> None:
    _data(shimmed, inst)
    for stamp in ('20261101T000000Z', '20261201T000000Z'):
        (inst / 'backups' / stamp).mkdir(parents=True)
        shutil.copy2(inst / ENV, inst / 'backups' / stamp / ENV)
    (inst / ENV).unlink()
    done = install(shimmed)
    said = done.stdout + done.stderr
    assert str(inst / 'backups' / '20261201T000000Z' / ENV) in said
    assert '20261101T000000Z' not in said


def _data_folder(shimmed: Shimmed, tmp_path: Path) -> Path:
    """The data in a folder of their own; Docker still has the store volume that was made with it."""
    data = tmp_path / 'fast'
    (data / 'postgres' / '18').mkdir(parents=True)
    (data / 'store').mkdir()
    devices = shimmed.state / 'volume_device'
    devices.mkdir(exist_ok=True)
    (devices / f'{PROJECT}_openprocessor-store').write_text(f'{data}/store\n')
    reset_mutations(shimmed)
    return data


def test_a_lost_env_with_a_known_data_folder_names_it_and_never_starts_empty(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    data = _data_folder(shimmed, tmp_path)
    (inst / ENV).unlink()
    wrong = tmp_path / 'wrong'
    named_wrongly = install(shimmed, '--accept-lost-files', '--data-dir', str(wrong))
    assert named_wrongly.returncode == CONSENT
    assert f'{wrong} holds no database' in named_wrongly.stdout + named_wrongly.stderr
    for option in ([], ['--accept-lost-files']):
        done = install(shimmed, *option)
        assert done.returncode == CONSENT, option
        assert f'--accept-lost-files --data-dir {data}' in done.stdout + done.stderr
        assert not (inst / ENV).exists()
    done = install(shimmed, '--accept-lost-files', '--data-dir', str(data))
    assert done.returncode == 0, done.stderr[-3000:]
    assert f'OP_DATA_DIR={data}' in (inst / ENV).read_text().splitlines()
    dumps = [ln for ln in shimmed.mutating_docker_calls() if 'scripts.backup.cli now' in ln]
    assert dumps, 'the database in the named folder gets its restore point'
    assert all('docker-compose.data-dir.yml' in ln for ln in dumps)


def test_a_data_disk_that_is_not_connected_is_named(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    data = _data_folder(shimmed, tmp_path)
    data.rename(tmp_path / 'unplugged')
    (inst / ENV).unlink()
    for option in ([], ['--data-dir', str(data)]):
        done = install(shimmed, '--accept-lost-files', *option)
        said = done.stdout + done.stderr
        assert done.returncode == CONSENT, option
        assert f'The data were in {data}, where no database is now' in said
        assert '--accept-lost-files --data-dir' not in said
        assert 'An old library in the way' in said, 'the folder may have been deleted on purpose'
        assert not data.exists()


def test_an_empty_folder_named_beside_a_docker_database_is_not_accepted(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    _data(shimmed, inst)
    (inst / ENV).unlink()
    done = install(shimmed, '--accept-lost-files', '--data-dir', str(tmp_path / 'wrong'))
    assert done.returncode == CONSENT, done.stderr[-3000:]
    assert f'{tmp_path}/wrong holds no database' in done.stdout + done.stderr
    assert not (inst / ENV).exists()


def test_a_lost_env_with_no_data_in_sight_says_the_library_would_start_empty(
    shimmed: Shimmed, inst: Path
) -> None:
    reset_mutations(shimmed)
    (inst / ENV).unlink()
    done = install(shimmed)
    said = done.stdout + done.stderr
    assert done.returncode == CONSENT, said[-3000:]
    assert 'starts EMPTY' in said
    assert '--data-dir' in said
    assert install(shimmed, '--accept-lost-files').returncode == 0


def test_a_new_folder_over_an_old_database_stops_and_another_project_goes_on(
    shimmed: Shimmed,
) -> None:
    shimmed.flag('postgres_volume', PROJECT)
    done = install(shimmed)
    assert done.returncode == CONSENT, done.stderr[-3000:]
    assert not (shimmed.root / 'inst' / 'secrets').exists()
    assert not (shimmed.root / 'inst' / ENV).exists()
    said = done.stdout + done.stderr
    assert 'If OpenProcessor is installed in another folder, running or stopped' in said
    assert f'"An old library in the way" (project name: {PROJECT})' in said
    beside = install(shimmed, '--dir', 'beside', '--project', f'{PROJECT}-two')
    assert beside.returncode == 0, beside.stderr[-3000:]
    (shimmed.state / 'postgres_volume').unlink()
    removed = install(shimmed)
    assert removed.returncode == 0, removed.stderr[-3000:]


def test_no_message_prints_a_command_that_deletes(shimmed: Shimmed, inst: Path) -> None:
    """The data may belong to an install that is only stopped: `stop` leaves no container, only the volume."""
    _data(shimmed, inst)
    for lost in FILES:
        kept = (inst / lost).read_bytes()
        (inst / lost).unlink()
        done = install(shimmed)
        assert done.returncode == CONSENT, lost
        said = done.stdout + done.stderr
        assert not any(word in said for word in (' rm ', 'prune')), lost
        assert ('An old library in the way' in said) == (lost == SUPER)
        assert 'installed in another folder' not in said, 'this folder is the install'
        (inst / lost).write_bytes(kept)


def test_an_install_removed_with_its_database_and_passwords_can_be_made_again(
    shimmed: Shimmed, inst: Path
) -> None:
    """Uninstall keeps library-backup; `backup init` first would make a database without its password."""
    _data(shimmed, inst)
    (shimmed.state / 'postgres_volume').unlink()
    shutil.rmtree(inst / 'secrets')
    done = install(shimmed)
    said = done.stdout + done.stderr
    assert done.returncode == CONSENT
    assert f'rename the folder {inst}/library-backup/repository, then run this again' in said
    assert 'backup init' not in said
    (inst / 'library-backup' / 'repository').rename(inst / 'library-backup' / 'repository.old')
    early = cli(shimmed, inst, 'backup', 'init')
    assert early.returncode != 0
    assert 'run the installer' in early.stdout + early.stderr
    assert not (inst / SUPER).exists()
    done = install(shimmed)
    assert done.returncode == 0, done.stderr[-3000:]


def test_a_new_computer_with_old_backup_copies_installs_and_names_the_next_step(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    copies = tmp_path / 'disk'
    (copies / 'repository').mkdir(parents=True)
    (copies / 'repository' / 'config').write_text('locked')
    done = install(shimmed, '--backup-dir', str(copies))
    assert done.returncode == 0, done.stderr[-3000:]
    assert 'backup target password local --file' in done.stdout + done.stderr


@pytest.mark.parametrize('lost', [SUPER, TOKEN, BACKUP])
def test_start_and_backup_init_make_no_new_password_over_data(
    shimmed: Shimmed, inst: Path, lost: str
) -> None:
    _data(shimmed, inst)
    shimmed.flag('allow_mutations')
    (inst / lost).unlink()
    for command in (['start'], ['backup', 'init']):
        done = cli(shimmed, inst, *command)
        assert done.returncode != 0, command
        assert str(inst / lost) in done.stdout + done.stderr
        assert not (inst / lost).exists()
    assert shimmed.mutating_docker_calls() == []


def test_a_command_in_an_install_without_its_env_names_the_loss(
    shimmed: Shimmed, inst: Path
) -> None:
    (inst / ENV).unlink()
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 3
    assert 'the .env of this install is missing' in done.stdout + done.stderr


def _lib(root: Path, docker: str, *options: str) -> tuple[int, str]:
    done = run_bash(
        f'source "{REPO_ROOT}/scripts/lib/colors.sh"; source "{LIB}"; docker() {{ {docker}; }}; '
        f'lost_files_refuse "{root}" --project p {" ".join(options)}'
    )
    return done.returncode, done.stdout + done.stderr


def test_docker_is_asked_only_when_a_file_is_missing_and_its_silence_is_a_stop(
    tmp_path: Path,
) -> None:
    for name in FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text('x')
    assert _lib(tmp_path, 'echo asked') == (0, '')
    (tmp_path / TOKEN).unlink()
    rc, said = _lib(tmp_path, 'return 1')
    assert rc == 1
    assert 'Docker did not say' in said


def test_a_checkout_runs_without_env_until_docker_knows_a_data_folder(tmp_path: Path) -> None:
    """`make up` and a checkout's `start` need no .env; one that named the data folder is missed."""
    for name in FILES[1:]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text('x')
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'main.py').touch()
    assert _lib(tmp_path, 'return 1', '--env-optional') == (0, '')
    data = tmp_path / 'fast'
    (data / 'postgres' / '18').mkdir(parents=True)
    rc, said = _lib(tmp_path, f'echo {data}/store', '--env-optional')
    assert rc == 1
    assert f'write OP_DATA_DIR={data} into {tmp_path}/.env' in said


def test_a_checkouts_shared_secrets_folder_is_the_one_looked_at(tmp_path: Path) -> None:
    shared = tmp_path / 'main-secrets'
    for name in FILES[1:]:
        file = shared / name.removeprefix('secrets/')
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('x')
    root = tmp_path / 'tree'
    root.mkdir()
    (root / ENV).write_text('COMPOSE_PROJECT_NAME=p\n')
    assert _lib(root, 'echo p_openprocessor-pg')[0] == 1
    assert _lib(root, 'echo p_openprocessor-pg', '--secrets-dir', str(shared)) == (0, '')
    (root / ENV).write_text(f'OP_SECRETS_DIR={shared}\n')
    assert _lib(root, 'echo p_openprocessor-pg') == (0, '')


def test_a_lost_env_of_an_engine_without_a_database_is_no_loss_of_data(tmp_path: Path) -> None:
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'state.json').write_text(
        '{\n  "version": "v1",\n  "tiers": "engine segmenter",\n}\n'
    )
    assert _lib(tmp_path, 'true') == (0, '')


def test_every_script_checks_before_it_makes_a_file() -> None:
    """The order in each caller: the check, then the first line that makes .env or a password."""
    for path, check, first_write in (
        ('setup-openprocessor.sh', 'lost_files_refuse ', 'bdir="$(backup_install)"'),
        ('scripts/setup.sh', 'lost_files_refuse ', 'create_directories || exit 1'),
        ('Makefile', 'lost_files_refuse ', 'mkdir -p test_images data/source'),
        ('openprocessor', 'refuse_lost_files || exit 1', 'ensure_bind_mount_dirs "$PROJECT_DIR"'),
        (
            'scripts/lib/cli_core.sh',
            'refuse_lost_files || return 1',
            'ensure_bind_mount_dirs "$PROJECT_DIR" || return 1',
        ),
        (
            'scripts/lib/cli_backup.sh',
            'refuse_lost_files || return 1',
            'ensure_backup_secrets "$PROJECT_DIR"',
        ),
    ):
        text = (REPO_ROOT / path).read_text()
        assert text.index(check) < text.index(first_write), path
