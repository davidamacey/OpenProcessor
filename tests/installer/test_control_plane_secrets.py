"""The control-plane secrets (Postgres, Valkey, Flower) are created once, mode 600, never in argv.

Spike S0 rule: files are owned by the installing user at mode 600 inside 700 directories. Postgres
reads its superuser password as root (it keeps DAC_OVERRIDE); Valkey copies its conf to a tmpfs;
the application image runs as uid 1000, like the existing secrets/vlm files.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tomllib
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT

from src.services.accounts.service_keys import SERVICE_KEY_SCOPES


if TYPE_CHECKING:
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib' / 'secrets_control_plane.sh'
ID_SHIM = REPO_ROOT / 'tests' / 'installer' / 'shims' / 'id'
FILES = (
    'postgres/super_password',
    'postgres/owner_password',
    'postgres/app_password',
    'postgres/vector_password',
    'valkey/password',
    'valkey/valkey.conf',
    'flower/auth',
    'library/token_key',
    'engine/clients/openprocessor',
)
SERVICE_KEY_NAMES = tuple(sorted(SERVICE_KEY_SCOPES))
WRAPPED = ('od', 'tr', 'head', 'base64', 'cat', 'mkdir', 'chmod', 'install', 'printf', 'tee', 'mv')


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _shims(tmp_path: Path, ids: tuple[int, int] | None = None) -> tuple[Path, Path]:
    """Wrappers that log every argv, so a test can prove a secret never reached one.

    The installing user is uid 1000 whoever runs the tests (a CI runner is uid 1001); `ids` makes the
    `id` double answer another (uid, gid), so a test can assert on values no real user has."""
    bin_dir, log = tmp_path / 'shim-bin', tmp_path / 'argv.log'
    bin_dir.mkdir(exist_ok=True)
    for name in WRAPPED:
        real = next(
            (p for p in (f'/usr/bin/{name}', f'/bin/{name}') if os.access(p, os.X_OK)), None
        )
        if real is None:
            continue
        shim = bin_dir / name
        shim.write_text(f'#!/bin/bash\nprintf "%s\\n" "{name} $*" >> "{log}"\nexec {real} "$@"\n')
        shim.chmod(0o755)
    shutil.copy2(ID_SHIM, bin_dir / 'id')
    if ids is not None:
        uid, gid = ids
        (bin_dir / 'id').write_text(
            f'#!/bin/bash\ncase "$*" in -u) echo {uid} ;; -g) echo {gid} ;; *) exec /usr/bin/id "$@" ;; esac\n'
        )
    return bin_dir, log


def _run(
    root: Path,
    tmp_path: Path,
    call: str = 'ensure_control_plane_secrets',
    ids: tuple[int, int] | None = None,
) -> tuple[subprocess.CompletedProcess, Path]:
    bin_dir, log = _shims(tmp_path, ids)
    done = subprocess.run(
        ['bash', '-c', f'source "{LIB}"; {call} "{root}"'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': str(tmp_path)},
    )
    return done, log


def _values(root: Path) -> dict[str, str]:
    return {f: (root / 'secrets' / f).read_text() for f in FILES}


def test_fresh_install_creates_every_file_at_600_in_700_directories(tmp_path: Path) -> None:
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    for rel in FILES:
        path = tmp_path / 'secrets' / rel
        assert path.is_file(), rel
        assert _mode(path) == 0o600, rel
        assert path.stat().st_size > 8, rel
    for d in (
        'secrets',
        'secrets/postgres',
        'secrets/valkey',
        'secrets/flower',
        'secrets/library',
        'secrets/engine',
        'secrets/engine/clients',
    ):
        assert _mode(tmp_path / d) == 0o700, d


def test_the_three_postgres_passwords_differ_and_the_valkey_conf_matches_its_password(
    tmp_path: Path,
) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    vals = _values(tmp_path)
    pgs = {vals[f'postgres/{n}_password'] for n in ('super', 'owner', 'app')}
    assert len(pgs) == 3
    assert vals['valkey/valkey.conf'] == f'requirepass {vals["valkey/password"]}\n'
    assert vals['flower/auth'].count(':') == 1


def test_the_calendar_token_key_is_one_fernet_key_and_a_rerun_keeps_it(tmp_path: Path) -> None:
    from cryptography.fernet import Fernet

    assert _run(tmp_path, tmp_path)[0].returncode == 0
    key_file = tmp_path / 'secrets' / 'library' / 'token_key'
    first = key_file.read_text()
    assert first.count('\n') == 1
    Fernet(first.strip().encode())  # raises ValueError unless 32 url-safe base64 bytes
    (tmp_path / 'secrets' / 'library' / 'google_oauth_client.json').write_text('{}')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert key_file.read_text() == first
    assert (tmp_path / 'secrets' / 'library' / 'google_oauth_client.json').read_text() == '{}'


def test_a_rerun_keeps_every_value(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    before = _values(tmp_path)
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert _values(tmp_path) == before


def test_upgrade_of_an_install_with_only_the_old_secrets_creates_the_new_ones(
    tmp_path: Path,
) -> None:
    (tmp_path / 'secrets' / 'vlm').mkdir(parents=True)
    (tmp_path / 'secrets' / 'vlm' / 'env').write_text('keep-me')
    (tmp_path / 'secrets').chmod(0o755)  # an older install may have left it open
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'secrets' / 'vlm' / 'env_endpoint').read_text() == 'keep-me'
    assert _mode(tmp_path / 'secrets') == 0o700
    for rel in FILES:
        assert _mode(tmp_path / 'secrets' / rel) == 0o600, rel


def test_repair_recreates_only_the_deleted_file(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    before = _values(tmp_path)
    (tmp_path / 'secrets' / 'postgres' / 'app_password').unlink()
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    after = _values(tmp_path)
    assert after['postgres/app_password']
    assert after['postgres/app_password'] != before['postgres/app_password']
    assert {k: v for k, v in after.items() if k != 'postgres/app_password'} == {
        k: v for k, v in before.items() if k != 'postgres/app_password'
    }


def test_an_empty_file_is_regenerated_not_kept(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    (tmp_path / 'secrets' / 'valkey' / 'password').write_text('')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    vals = _values(tmp_path)
    assert vals['valkey/password']
    assert vals['valkey/valkey.conf'] == f'requirepass {vals["valkey/password"]}\n'


def test_no_value_appears_in_argv_or_in_the_output(tmp_path: Path) -> None:
    done, log = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    argv_log = log.read_text()
    assert argv_log, 'the shims saw nothing; the test would prove nothing'
    for rel, value in _values(tmp_path).items():
        for token in value.replace(':', '\n').replace(' ', '\n').split():
            if len(token) >= 16:
                assert token not in argv_log, rel
                assert token not in done.stdout + done.stderr, rel


STORAGE_FILES = (
    'storage_s3/access_key_id',
    'storage_s3/secret_access_key',
    'storage_s3_local/root_user',
    'storage_s3_local/root_password',
)


def test_the_bucket_credential_files_are_made_empty_at_600_in_700_directories(
    tmp_path: Path,
) -> None:
    """Empty means "use the instance role's chain" (BK1), so no random value is written."""
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    for rel in STORAGE_FILES:
        path = tmp_path / 'secrets' / rel
        assert path.is_file(), rel
        assert path.stat().st_size == 0, rel
        assert _mode(path) == 0o600, rel
    for d in ('secrets/storage_s3', 'secrets/storage_s3_local'):
        assert _mode(tmp_path / d) == 0o700, d


def test_existing_bucket_credentials_are_kept_whether_empty_or_not(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    secrets = tmp_path / 'secrets'
    (secrets / 'storage_s3' / 'access_key_id').write_text('AKIAEXAMPLE')
    assert _run(tmp_path, tmp_path, 'ensure_storage_secret_files')[0].returncode == 0
    assert (secrets / 'storage_s3' / 'access_key_id').read_text() == 'AKIAEXAMPLE'
    assert (secrets / 'storage_s3' / 'secret_access_key').read_text() == ''
    assert _mode(secrets / 'storage_s3' / 'access_key_id') == 0o600


@pytest.mark.parametrize('call', ['ensure_storage_secret_files', 'ensure_control_plane_secrets'])
def test_a_directory_at_a_bucket_credential_path_is_refused(tmp_path: Path, call: str) -> None:
    stray = tmp_path / 'secrets' / 'storage_s3' / 'secret_access_key'
    stray.mkdir(parents=True)
    done, _ = _run(tmp_path, tmp_path, call)
    assert done.returncode != 0
    assert 'is a directory' in done.stderr
    assert str(stray) in done.stderr


def test_both_file_helpers_refuse_a_directory_and_the_random_one_keeps_its_behaviour(
    tmp_path: Path,
) -> None:
    stray = tmp_path / 'stray'
    stray.mkdir()
    for helper in ('_cp_ensure_file', '_cp_ensure_empty_file'):
        done = subprocess.run(
            ['bash', '-c', f'source "{LIB}"; {helper} "{stray}"'],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert done.returncode != 0, helper
        assert 'is a directory' in done.stderr, helper
    random_file = tmp_path / 'random'
    subprocess.run(
        ['bash', '-c', f'source "{LIB}"; _cp_ensure_file "{random_file}" pre-'],
        check=True,
        timeout=30,
    )
    assert random_file.read_text().startswith('pre-')
    assert len(random_file.read_text()) > 20


def test_the_cropwright_secret_helper_still_loads_beside_it() -> None:
    done = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'source "{REPO_ROOT}/scripts/lib/cropwright_access.sh"; source "{LIB}"; '
                'declare -F ensure_control_plane_secrets >/dev/null'
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    'key',
    ['OP_DB_APP_PASSWORD_FILE', 'OP_DB_OWNER_PASSWORD_FILE', 'OP_DB_SUPER_PASSWORD_FILE'],
)
def test_config_show_redacts_the_password_file_settings(tmp_path: Path, key: str) -> None:
    (tmp_path / '.env').write_text(f'{key}=/run/secrets/op_pg/x\nAPI_PORT=4603\n')
    done = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'PROJECT_DIR="{tmp_path}"; source "{REPO_ROOT}/scripts/lib/colors.sh"; '
                f'source "{REPO_ROOT}/scripts/lib/cli_core.sh"; cmd_config show'
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert f'{key}=***' in done.stdout
    assert 'API_PORT=4603' in done.stdout


def test_the_installing_users_ids_are_recorded_in_managed_env_and_a_value_in_env_is_kept(
    tmp_path: Path,
) -> None:
    (tmp_path / '.env').write_text('API_PORT=4603\nOP_UID=5151\n')
    assert _run(tmp_path, tmp_path, ids=(4242, 4343))[0].returncode == 0
    text = (tmp_path / '.env').read_text()
    assert text == 'API_PORT=4603\nOP_UID=5151\n', 'a value already there is never overwritten'
    managed = (tmp_path / '.install' / 'managed.env').read_text()
    assert 'OP_UID' not in managed, 'a person-set id is not copied over'
    assert 'OP_GID=4343\n' in managed, 'the id the installer sees is recorded'


def test_both_ids_of_the_installing_user_are_recorded_when_the_env_has_neither(
    tmp_path: Path,
) -> None:
    (tmp_path / '.env').write_text('API_PORT=4603\n')
    assert _run(tmp_path, tmp_path, ids=(4242, 4343))[0].returncode == 0
    assert (tmp_path / '.env').read_text() == 'API_PORT=4603\n'
    managed = (tmp_path / '.install' / 'managed.env').read_text()
    assert 'OP_UID=4242\n' in managed
    assert 'OP_GID=4343\n' in managed


def test_no_env_file_is_created_just_for_the_ids(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert not (tmp_path / '.env').exists()


def test_a_root_owned_secrets_directory_left_by_0_6_0_is_handed_back_through_the_image(
    tmp_path: Path,
) -> None:
    """0.6.0 bind-mounts ./secrets/vlm without creating it, so Docker made ./secrets root-owned;
    the upgrade must not die on mkdir. An unwritable directory stands in for the root-owned one."""
    secrets = tmp_path / 'secrets'
    secrets.mkdir()
    secrets.chmod(0o555)
    bin_dir, log = _shims(tmp_path)
    docker = bin_dir / 'docker'
    # the stand-in for `docker run ... chown`: makes the directory writable like the real chown
    docker.write_text(
        f'#!/bin/bash\nprintf "docker %s\\n" "$*" >> "{log}"\nchmod 700 "{secrets}"\n'
    )
    docker.chmod(0o755)
    done = subprocess.run(
        ['bash', '-c', f'source "{LIB}"; ensure_control_plane_secrets "{tmp_path}" img:tag'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': str(tmp_path)},
    )
    assert done.returncode == 0, done.stderr
    calls = [line for line in log.read_text().splitlines() if line.startswith('docker ')]
    assert len(calls) == 1
    assert 'img:tag' in calls[0]
    assert '--user 0' in calls[0]
    assert 'chown' in calls[0]
    assert (secrets / 'postgres' / 'super_password').is_file()


def test_a_writable_secrets_directory_never_starts_a_container(tmp_path: Path) -> None:
    bin_dir, log = _shims(tmp_path)
    docker = bin_dir / 'docker'
    docker.write_text(f'#!/bin/bash\nprintf "docker %s\\n" "$*" >> "{log}"\n')
    docker.chmod(0o755)
    done = subprocess.run(
        ['bash', '-c', f'source "{LIB}"; ensure_control_plane_secrets "{tmp_path}" img:tag'],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': str(tmp_path)},
    )
    assert done.returncode == 0, done.stderr
    assert 'docker ' not in log.read_text()


def test_a_fresh_install_prints_nothing_on_stderr(tmp_path: Path) -> None:
    """The conf is read to see whether it is stale; its absence on a first run is not an error."""
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stderr == ''


def test_an_installing_user_other_than_uid_1000_is_told_so(tmp_path: Path) -> None:
    """The application image runs as uid 1000: any other installing user gets the note, once."""
    done, _ = _run(tmp_path, tmp_path, ids=(1001, 1001))
    assert done.returncode == 0, done.stderr
    assert done.stderr.splitlines() == [
        'note: the application image runs as uid 1000; secrets owned by uid 1001 need a matching host user'
    ]


def test_a_directory_at_a_secret_file_path_is_refused_not_replaced(tmp_path: Path) -> None:
    # Docker creates a root-owned directory at a missing bind-mount path; a file must never be
    # silently skipped because the path is "non-empty".
    stray = tmp_path / 'secrets' / 'valkey' / 'password'
    stray.mkdir(parents=True)
    (stray / 'keep').write_text('x')
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode != 0
    assert 'is a directory' in done.stderr
    assert str(stray) in done.stderr
    assert (stray / 'keep').exists()


def test_each_service_has_an_empty_key_file_before_compose_starts(tmp_path: Path) -> None:
    """Docker makes a root-owned directory at a missing bind-mount file; the keys themselves are made by
    ``./openprocessor user service-keys`` (the database is needed), so the files start empty."""
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    assert _mode(tmp_path / 'secrets' / 'service_keys') == 0o700
    for name in SERVICE_KEY_NAMES:
        path = tmp_path / 'secrets' / 'service_keys' / name
        assert path.is_file(), name
        assert _mode(path) == 0o600, name
        assert path.stat().st_size == 0, name
    assert sorted(p.name for p in (tmp_path / 'secrets' / 'service_keys').iterdir()) == list(
        SERVICE_KEY_NAMES
    )


def test_a_rerun_keeps_a_service_key_that_was_written(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    key = tmp_path / 'secrets' / 'service_keys' / SERVICE_KEY_NAMES[0]
    key.write_text('op_abcdefgh_' + '0' * 64 + '\n')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert key.read_text().startswith('op_abcdefgh_')


def test_grafana_gets_a_random_password_it_can_read_as_its_own_user(tmp_path: Path) -> None:
    """Grafana runs as uid 472, not the installing user: the folder is 755 and the file 644 (secrets/ stays 700)."""
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    path = tmp_path / 'secrets' / 'grafana' / 'admin_password'
    assert len(path.read_text()) >= 24
    assert path.read_text() != 'admin'
    assert (_mode(path.parent), _mode(path)) == (0o755, 0o644)
    assert _mode(tmp_path / 'secrets') == 0o700
    first = path.read_text()
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert path.read_text() == first


def test_a_grafana_password_the_upgrade_moved_at_600_is_made_readable_and_kept(
    tmp_path: Path,
) -> None:
    folder = tmp_path / 'secrets' / 'grafana'
    folder.mkdir(parents=True, mode=0o700)
    (folder / 'admin_password').write_text('chosen-by-the-owner')
    (folder / 'admin_password').chmod(0o600)
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert (folder / 'admin_password').read_text() == 'chosen-by-the-owner'
    assert (_mode(folder), _mode(folder / 'admin_password')) == (0o755, 0o644)


def test_the_huggingface_token_file_starts_empty_at_600_and_a_token_in_it_is_kept(
    tmp_path: Path,
) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    token = tmp_path / 'secrets' / 'huggingface' / 'token'
    assert token.stat().st_size == 0
    assert (_mode(token), _mode(token.parent)) == (0o600, 0o700)
    token.write_text('hf_testvalue')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert token.read_text() == 'hf_testvalue'


def test_a_0_7_0_vlm_key_file_becomes_the_builtin_endpoints_key_once(tmp_path: Path) -> None:
    vlm = tmp_path / 'secrets' / 'vlm'
    vlm.mkdir(parents=True, mode=0o700)
    (vlm / 'env').write_text('key-from-0-7-0')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert (vlm / 'env_endpoint').read_text() == 'key-from-0-7-0'
    assert _mode(vlm / 'env_endpoint') == 0o600
    # moved, not copied: secret:env is valid on any endpoint, so a second copy would let a clone send the key elsewhere
    assert not (vlm / 'env').exists()
    (vlm / 'env_endpoint').write_text('changed')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert (vlm / 'env_endpoint').read_text() == 'changed'


def test_no_builtin_key_file_is_made_when_there_was_no_key(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert not (tmp_path / 'secrets' / 'vlm' / 'env_endpoint').exists()


ENGINE_SECRET = 'engine/clients/openprocessor'
ENGINE_CLIENTS = 'engine/clients.toml'
ENGINE_FILES = (ENGINE_SECRET, ENGINE_CLIENTS)


def _engine_bytes(secrets: Path) -> dict[str, bytes]:
    return {rel: (secrets / rel).read_bytes() for rel in ENGINE_FILES}


def test_the_engine_gets_a_clients_file_that_names_the_product_as_operator(
    tmp_path: Path,
) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    secrets = tmp_path / 'secrets'
    assert [_mode(secrets / rel) for rel in ENGINE_FILES] == [0o600, 0o600]
    secret = (secrets / ENGINE_SECRET).read_text()
    assert len(secret) == 48
    int(secret, 16)
    assert tomllib.loads((secrets / ENGINE_CLIENTS).read_text()) == {
        'client': [
            {
                'name': 'openprocessor',
                'secret_file': '/run/secrets/op_engine/clients/openprocessor',
                'max_class': 'live',
                'max_in_flight': 512,
                'mounts': ['landing', 'source', 'projects'],
                'operator': True,
            }
        ]
    }


def test_a_second_run_rewrites_neither_engine_file(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    first = _engine_bytes(tmp_path / 'secrets')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert _engine_bytes(tmp_path / 'secrets') == first


def test_a_clients_file_a_person_changed_is_kept(tmp_path: Path) -> None:
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    clients = tmp_path / 'secrets' / ENGINE_CLIENTS
    clients.write_text('# edited by hand\n')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert clients.read_text() == '# edited by hand\n'


def test_a_secrets_folder_of_0_7_0_gets_both_engine_files(tmp_path: Path) -> None:
    for rel in ('postgres/app_password', 'valkey/password', 'service_keys/vlm-worker'):
        path = tmp_path / 'secrets' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('kept-from-before')
    assert _run(tmp_path, tmp_path)[0].returncode == 0
    assert all((tmp_path / 'secrets' / rel).stat().st_size > 0 for rel in ENGINE_FILES)
    assert (tmp_path / 'secrets' / 'postgres' / 'app_password').read_text() == 'kept-from-before'


@pytest.mark.parametrize('rel', ENGINE_FILES)
def test_an_empty_folder_at_an_engine_file_path_is_replaced(tmp_path: Path, rel: str) -> None:
    stray = tmp_path / 'secrets' / rel
    stray.mkdir(parents=True)
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode == 0, done.stderr
    assert stray.is_file()
    assert stray.stat().st_size > 0


@pytest.mark.parametrize('rel', ENGINE_FILES)
def test_a_folder_with_content_at_an_engine_file_path_is_refused_and_named(
    tmp_path: Path, rel: str
) -> None:
    stray = tmp_path / 'secrets' / rel
    stray.mkdir(parents=True)
    (stray / 'keep').write_text('x')
    done, _ = _run(tmp_path, tmp_path)
    assert done.returncode != 0
    assert str(stray) in done.stderr
    assert (stray / 'keep').read_text() == 'x'


def test_the_second_argument_names_the_secrets_folder_and_the_shell_variable_does_not(
    tmp_path: Path,
) -> None:
    root, shared, other = tmp_path / 'root', tmp_path / 'shared', tmp_path / 'other'
    root.mkdir()
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path), 'OP_SECRETS_DIR': str(other)}
    for call in (f'"{root}" "{shared}"', f'"{root}"'):
        subprocess.run(
            ['bash', '-c', f'source "{LIB}"; ensure_engine_client_files {call}'],
            check=True,
            timeout=30,
            env=env,
        )
    assert (shared / ENGINE_SECRET).is_file()
    assert (root / 'secrets' / ENGINE_SECRET).is_file()
    assert not other.exists()


def test_make_passes_the_secrets_folder_of_the_shell(tmp_path: Path) -> None:
    """A worktree stack mounts the main checkout's secrets, so `make up` makes the engine files there."""
    done = subprocess.run(
        ['make', '--no-print-directory', '-n', 'ensure-host-bind-mount-dirs'],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path)},
    )
    assert 'ensure_engine_client_files . "$OP_SECRETS_DIR"' in done.stdout
