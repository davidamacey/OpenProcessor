"""`--storage local|bucket|local-s3`: where the product keeps its own files is chosen once, at install.

Lane BK9 (chapter 6). The installer writes the one setting and the credential files (mode 600, never
in argv, never in .env); `local-s3` is a flag like `--with-monitoring`, not a tier; an installed
product's storage is never switched.
"""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import SCRIPT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

KEY_ID = 'AKIATESTKEYID0000001'
SECRET = 'testSecretKeyValueNeverPrinted0123456789'
SWITCH_REFUSAL = 'the storage of an installed product cannot be switched'


def _key_files(root: Path) -> tuple[Path, Path]:
    key_id, secret = root / 'key_id', root / 'secret_key'
    key_id.write_text(KEY_ID)
    secret.write_text(SECRET)
    key_id.chmod(0o600)
    secret.chmod(0o600)
    return key_id, secret


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _bucket_args(root: Path, *extra: str) -> list[str]:
    key_id, secret = _key_files(root)
    return [
        '--storage',
        'bucket',
        '--storage-url',
        's3://my-photos',
        '--storage-access-key-id-file',
        str(key_id),
        '--storage-secret-key-file',
        str(secret),
        *extra,
    ]


# --- the choice, on a dry run -----------------------------------------------------


def test_default_is_local_folders(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    env = env_file(shimmed)
    assert env['OP_STORAGE_URL'] == 'file:///data/store'
    assert 's3local' not in env['COMPOSE_PROFILES'].split(',')
    for name in ('access_key_id', 'secret_access_key'):
        path = shimmed.root / 'inst' / 'secrets' / 'storage_s3' / name
        assert path.read_text() == ''
        assert _mode(path) == 0o600


@pytest.mark.parametrize(
    ('args', 'lines'),
    [
        (['--storage', 'local'], ['DRY: set OP_STORAGE_URL=file:///data/store']),
        (
            ['--storage', 'local-s3'],
            [
                'DRY: set OP_STORAGE_URL=s3://openprocessor',
                'DRY: set OP_STORAGE_S3_ENDPOINT=http://s3-local:9000',
                'DRY: set OP_STORAGE_S3_ALLOW_HTTP=true',
                'DRY: make random keys in secrets/storage_s3_local and secrets/storage_s3',
            ],
        ),
    ],
)
def test_dry_run_prints_the_choice(shimmed: Shimmed, args: list[str], lines: list[str]) -> None:
    result = dry(shimmed, *args)
    assert result.returncode == 0, result.stderr
    for line in lines:
        assert line in result.stdout


def test_dry_run_of_a_bucket_prints_no_secret_and_writes_nothing(shimmed: Shimmed) -> None:
    shimmed.wrap_argv_loggers(['cat', 'install', 'chmod', 'mkdir'])
    result = dry(shimmed, *_bucket_args(shimmed.root))
    assert result.returncode == 0, result.stderr
    for line in (
        'DRY: set OP_STORAGE_URL=s3://my-photos',
        'DRY: set OP_STORAGE_S3_ENDPOINT=',
        'DRY: set OP_STORAGE_S3_ALLOW_HTTP=false',
        'DRY: write secrets/storage_s3/access_key_id and secret_access_key (mode 600)',
    ):
        assert line in result.stdout
    for leaked in (KEY_ID, SECRET):
        assert leaked not in result.stdout + result.stderr + shimmed.log.read_text()
    assert not (shimmed.root / 'inst').exists()


# --- refusals ---------------------------------------------------------------------


def test_one_key_file_only_is_refused(shimmed: Shimmed) -> None:
    key_id, _ = _key_files(shimmed.root)
    result = dry(
        shimmed,
        '--storage',
        'bucket',
        '--storage-url',
        's3://my-photos',
        '--storage-access-key-id-file',
        str(key_id),
    )
    assert result.returncode == 2
    assert 'both --storage-access-key-id-file and --storage-secret-key-file, or neither' in (
        result.stderr
    )


def test_an_empty_key_file_is_refused(shimmed: Shimmed) -> None:
    key_id, secret = _key_files(shimmed.root)
    secret.write_text('')
    result = dry(
        shimmed,
        '--storage',
        'bucket',
        '--storage-url',
        's3://my-photos',
        '--storage-access-key-id-file',
        str(key_id),
        '--storage-secret-key-file',
        str(secret),
    )
    assert result.returncode == 2
    assert 'is empty' in result.stderr


def test_a_bucket_needs_its_url(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--storage', 'bucket')
    assert result.returncode == 2
    assert '--storage-url s3://<bucket>' in result.stderr


def test_bucket_options_without_a_bucket_are_refused(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--storage-url', 's3://my-photos')
    assert result.returncode == 2
    assert 'only with --storage bucket' in result.stderr


def test_an_http_endpoint_needs_consent(shimmed: Shimmed) -> None:
    args = [*_bucket_args(shimmed.root), '--storage-endpoint', 'http://minio.lan:9000']
    refused = configure(shimmed, *args)
    assert refused.returncode != 0
    assert 'OP_ALLOW_HTTP_STORAGE=1' in refused.stderr
    assert not (shimmed.root / 'inst' / '.env').exists() or (
        'OP_STORAGE_S3_ENDPOINT' not in env_file(shimmed)
    )
    accepted = configure(shimmed, *args, OP_ALLOW_HTTP_STORAGE='1')
    assert accepted.returncode == 0, accepted.stderr
    env = env_file(shimmed)
    assert env['OP_STORAGE_S3_ENDPOINT'] == 'http://minio.lan:9000'
    assert env['OP_STORAGE_S3_ALLOW_HTTP'] == 'true'


@pytest.mark.parametrize('switch', [['--storage', 'local-s3'], ['--storage', 'local']])
def test_switching_an_installed_product_is_refused(shimmed: Shimmed, switch: list[str]) -> None:
    assert configure(shimmed, *_bucket_args(shimmed.root)).returncode == 0
    before = (shimmed.root / 'inst' / '.env').read_text()
    result = configure(shimmed, *switch)
    assert result.returncode == 2
    assert SWITCH_REFUSAL in result.stderr
    assert (shimmed.root / 'inst' / '.env').read_text() == before


def test_a_local_install_is_pointed_at_the_move_command_not_switched(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    before = (shimmed.root / 'inst' / '.env').read_text()
    result = configure(shimmed, *_bucket_args(shimmed.root))
    assert result.returncode == 2
    assert SWITCH_REFUSAL in result.stderr
    assert './openprocessor storage move --to s3://<bucket>' in result.stderr
    assert (shimmed.root / 'inst' / '.env').read_text() == before


def test_the_installer_agrees_with_an_install_that_a_move_switched(shimmed: Shimmed) -> None:
    """`storage move` writes the same .env lines the installer does, so a later upgrade keeps the bucket."""
    assert configure(shimmed).returncode == 0
    env = shimmed.root / 'inst' / '.env'
    with env.open('a') as fh:
        fh.write(
            'OP_STORAGE_URL=s3://my-photos\nOP_STORAGE_S3_ENDPOINT=\nOP_STORAGE_S3_ALLOW_HTTP=false\n'
        )
    again = configure(shimmed)
    assert again.returncode == 0, again.stderr
    assert 'storage: bucket (kept)' in again.stdout + again.stderr
    assert env_file(shimmed)['OP_STORAGE_URL'] == 's3://my-photos'


def test_a_rerun_without_the_option_keeps_the_choice(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3').returncode == 0
    assert configure(shimmed).returncode == 0
    env = env_file(shimmed)
    assert env['OP_STORAGE_URL'] == 's3://openprocessor'
    assert 's3local' in env['COMPOSE_PROFILES'].split(',')


# --- what a real install writes -----------------------------------------------------


def test_bucket_keys_are_copied_at_mode_600_and_stay_out_of_env(shimmed: Shimmed) -> None:
    result = configure(shimmed, *_bucket_args(shimmed.root))
    assert result.returncode == 0, result.stderr
    secrets = shimmed.root / 'inst' / 'secrets' / 'storage_s3'
    assert (secrets / 'access_key_id').read_text() == KEY_ID
    assert (secrets / 'secret_access_key').read_text() == SECRET
    assert _mode(secrets / 'access_key_id') == _mode(secrets / 'secret_access_key') == 0o600
    assert _mode(secrets) == 0o700
    assert SECRET not in (shimmed.root / 'inst' / '.env').read_text()
    assert SECRET not in result.stdout + result.stderr
    env = env_file(shimmed)
    assert env['OP_STORAGE_URL'] == 's3://my-photos'
    assert env['OP_STORAGE_S3_ALLOW_HTTP'] == 'false'
    assert 's3local' not in env['COMPOSE_PROFILES'].split(',')


def test_bucket_without_key_files_leaves_them_empty_for_an_instance_role(
    shimmed: Shimmed,
) -> None:
    result = configure(shimmed, '--storage', 'bucket', '--storage-url', 's3://my-photos')
    assert result.returncode == 0, result.stderr
    path = shimmed.root / 'inst' / 'secrets' / 'storage_s3' / 'access_key_id'
    assert path.read_text() == ''


def test_local_s3_adds_the_profile_and_makes_private_keys(shimmed: Shimmed) -> None:
    result = configure(shimmed, '--storage', 'local-s3')
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert 's3local' in env['COMPOSE_PROFILES'].split(',')
    assert env['OP_STORAGE_URL'] == 's3://openprocessor'
    assert env['OP_STORAGE_S3_ENDPOINT'] == 'http://s3-local:9000'
    assert env['OP_STORAGE_S3_ALLOW_HTTP'] == 'true'
    assert 'OP_STORAGE_SCRATCH_ROOT' not in env
    secrets = shimmed.root / 'inst' / 'secrets'
    values = []
    for rel in (
        'storage_s3_local/root_user',
        'storage_s3_local/root_password',
        'storage_s3/access_key_id',
        'storage_s3/secret_access_key',
    ):
        text = (secrets / rel).read_text()
        assert text.isalnum(), rel
        assert _mode(secrets / rel) == 0o600, rel
        values.append(text)
        assert text not in (shimmed.root / 'inst' / '.env').read_text()
        assert text not in result.stdout + result.stderr
    assert len(set(values)) == 4
    assert _mode(secrets / 'storage_s3_local') == _mode(secrets / 'storage_s3') == 0o700
    assert configure(shimmed, '--storage', 'local-s3').returncode == 0
    assert (secrets / 'storage_s3' / 'secret_access_key').read_text() == values[3], (
        'a re-run rotated a key'
    )


def test_local_s3_is_not_a_tier(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3').returncode == 0
    env = env_file(shimmed)
    assert 's3local' in env['COMPOSE_PROFILES'].split(',')
    assert 's3local' not in env['OP_TIERS'].split(',')
    bad = dry(shimmed, tiers='s3local')
    assert bad.returncode != 0
    text = SCRIPT.read_text()
    tier_list = next(ln for ln in text.splitlines() if ln.lstrip().startswith('TIER_LIST='))
    assert 's3local' not in tier_list


# --- ports -------------------------------------------------------------------------


def test_the_local_s3_port_is_planned_only_with_the_flag(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3').returncode == 0
    assert env_file(shimmed)['S3_LOCAL_PORT'] == '4614'


def test_no_s3_port_without_the_flag(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local').returncode == 0
    assert 'S3_LOCAL_PORT' not in env_file(shimmed)
    assert 'S3_LOCAL_PORT 4614 s3local' in SCRIPT.read_text()


# --- config show -------------------------------------------------------------------


def _install(shimmed: Shimmed, *extra: str) -> Path:
    result = configure(shimmed, *extra)
    assert result.returncode == 0, result.stderr
    (shimmed.state / 'allow_mutations').unlink()
    return (shimmed.root / 'inst').resolve()


@pytest.mark.parametrize(
    ('storage_args', 'line'),
    [
        ([], 'storage: local folders'),
        (['--storage', 'local-s3'], 'storage: local S3 server (profile s3local)'),
        (
            [
                '--storage',
                'bucket',
                '--storage-url',
                's3://my-photos',
                '--storage-endpoint',
                'https://s3.example.org',
            ],
            'storage: bucket my-photos at https://s3.example.org',
        ),
    ],
)
def test_config_show_prints_the_storage_line(
    shimmed: Shimmed, storage_args: list[str], line: str
) -> None:
    inst = _install(shimmed, *storage_args)
    result = cli(shimmed, inst, 'config', 'show')
    assert result.returncode == 0, result.stderr
    assert [ln for ln in result.stdout.splitlines() if ln.startswith('storage:')] == [line]


def test_config_show_prints_no_storage_key(shimmed: Shimmed) -> None:
    inst = _install(shimmed, *_bucket_args(shimmed.root))
    result = cli(shimmed, inst, 'config', 'show')
    assert KEY_ID not in result.stdout
    assert SECRET not in result.stdout
