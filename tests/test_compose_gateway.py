"""Gateway mode (OP_GATEWAY_SUBPATHS) in docker-compose.yml.

Rendered with ``docker compose config`` so the real interpolation is exercised,
and the wrapper script each UI service starts through is extracted from the
rendered config and RUN (``sh -c <script> gateway-wrap <tag> <command...>`` with
``env`` or ``echo`` as the command), so what it exports, appends and refuses is
tested, not its text.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
UI_SERVICES = ('grafana', 'prometheus', 'curation-mlflow')
TAGS = {
    'grafana': 'grafana',
    'prometheus': 'prometheus',
    'curation-mlflow': 'mlflow',
}

pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')


def _services(tmp_path: Path, env: dict[str, str]) -> dict[str, dict]:
    env_file = tmp_path / 'env'
    env_file.write_text(''.join(f'{k}={v}\n' for k, v in env.items()))
    out = subprocess.run(
        [
            'docker',
            'compose',
            '--env-file',
            str(env_file),
            '-f',
            str(REPO_ROOT / 'docker-compose.yml'),
            '--profile',
            'monitoring',
            '--profile',
            'training',
            '--profile',
            'cropwright',
            'config',
            '--format',
            'json',
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(tmp_path)},
    ).stdout
    return json.loads(out)['services']


def _wrap(
    services: dict[str, dict], name: str, command: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run service ``name``'s wrapper with ``command`` standing in for the real process."""
    entrypoint = services[name]['entrypoint']
    assert entrypoint[:2] == ['/bin/sh', '-c'], entrypoint
    script, tag = entrypoint[2].replace('$$', '$'), entrypoint[4]  # config re-escapes $
    assert tag == TAGS[name]
    container_env = {k: v for k, v in services[name]['environment'].items() if k.startswith('OP_')}
    # The service's own real entrypoint args (entrypoint[5:]) are replaced by `command`.
    return subprocess.run(
        ['/bin/sh', '-c', script, 'gateway-wrap', tag, *command],
        check=False,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin', **container_env, **env},
    )


def _password_file(tmp_path: Path, text: str) -> str:
    """A file standing in for secrets/grafana/admin_password; its path is ``GF_SECURITY_ADMIN_PASSWORD__FILE``."""
    path = tmp_path / 'admin_password'
    path.write_text(text, encoding='utf-8')
    return str(path)


def test_gateway_switch_defaults_off_everywhere(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    for name in (*UI_SERVICES, 'cropwright', 'api-py'):
        assert services[name]['environment']['OP_GATEWAY_SUBPATHS'] == 'false', name


def test_gateway_switch_reaches_the_python_api_the_gateway_and_each_ui(tmp_path: Path) -> None:
    services = _services(tmp_path, {'OP_GATEWAY_SUBPATHS': 'true'})
    for name in (*UI_SERVICES, 'cropwright', 'api-py'):
        assert services[name]['environment']['OP_GATEWAY_SUBPATHS'] == 'true', name


def test_ui_ports_stay_on_loopback_in_gateway_mode(tmp_path: Path) -> None:
    services = _services(
        tmp_path, {'OP_GATEWAY_SUBPATHS': 'true', 'OP_CROPWRIGHT_BIND_ADDRESS': '0.0.0.0'}
    )
    for name in UI_SERVICES:
        assert {p['host_ip'] for p in services[name]['ports']} == {'127.0.0.1'}, name
    assert {p['host_ip'] for p in services['cropwright']['ports']} == {'0.0.0.0'}


def test_every_ui_starts_through_the_wrapper_with_its_real_entrypoint(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    real = {
        'grafana': ['/run.sh'],
        'prometheus': ['/bin/prometheus'],
        'curation-mlflow': [],
    }
    for name, tail in real.items():
        assert services[name]['entrypoint'][5:] == tail, name
    assert services['curation-mlflow']['command'][:2] == ['mlflow', 'server']


@pytest.mark.parametrize('off', ['', 'false', 'FALSE', '0', 'no', 'off'])
def test_off_is_a_plain_exec_with_no_added_flags(tmp_path: Path, off: str) -> None:
    services = _services(tmp_path, {})
    for name in UI_SERVICES:
        r = _wrap(services, name, ['echo', 'ARGS'], {'OP_GATEWAY_SUBPATHS': off})
        assert (r.returncode, r.stdout.strip()) == (0, 'ARGS'), (name, r.stderr)


@pytest.mark.parametrize('on', ['true', 'TRUE', '1', 'yes', 'on'])
def test_on_adds_each_uis_sub_path_settings(tmp_path: Path, on: str) -> None:
    services = _services(tmp_path, {})
    gw = {'OP_GATEWAY_SUBPATHS': on, 'OP_UI_PUBLISH_ADDRESS': '127.0.0.1'}

    prom = _wrap(services, 'prometheus', ['echo', 'ARGS'], gw)
    assert (
        prom.stdout.strip()
        == 'ARGS --web.external-url=/prometheus/ --web.route-prefix=/prometheus/'
    )

    # MLflow stays rooted (--static-prefix would also prefix /health and /api,
    # breaking the in-network MLFLOW_TRACKING_URI); the gateway strips /mlflow.
    mlflow = _wrap(services, 'curation-mlflow', ['echo', 'ARGS'], gw)
    assert (mlflow.returncode, mlflow.stdout.strip()) == (0, 'ARGS')

    pw = _password_file(tmp_path, 'not-admin\n')
    graf = _wrap(services, 'grafana', ['env'], {**gw, 'GF_SECURITY_ADMIN_PASSWORD__FILE': pw})
    assert graf.returncode == 0, graf.stderr
    assert 'GF_SERVER_SERVE_FROM_SUB_PATH=true' in graf.stdout.splitlines()
    assert 'GF_SERVER_ROOT_URL=%(protocol)s://%(domain)s/grafana/' in graf.stdout.splitlines()


def test_off_does_not_export_the_sub_path_settings(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    graf = _wrap(services, 'grafana', ['env'], {'OP_GATEWAY_SUBPATHS': 'false'})
    assert 'GF_SERVER_SERVE_FROM_SUB_PATH' not in graf.stdout


@pytest.mark.parametrize('password', ['', 'admin', 'admin\n', '\n'])
def test_grafana_refuses_the_default_or_empty_password_file_in_gateway_mode(
    tmp_path: Path, password: str
) -> None:
    services = _services(tmp_path, {})
    env = {
        'OP_GATEWAY_SUBPATHS': 'true',
        'OP_UI_PUBLISH_ADDRESS': '127.0.0.1',
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, password),
    }
    r = _wrap(services, 'grafana', ['echo', 'STARTED'], env)
    assert r.returncode != 0
    assert 'STARTED' not in r.stdout
    assert 'secrets/grafana/admin_password' in r.stderr


def test_grafana_refuses_when_there_is_no_password_file_in_gateway_mode(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    env = {
        'OP_GATEWAY_SUBPATHS': 'true',
        'OP_UI_PUBLISH_ADDRESS': '127.0.0.1',
        'GF_SECURITY_ADMIN_PASSWORD__FILE': str(tmp_path / 'absent'),
    }
    r = _wrap(services, 'grafana', ['echo', 'STARTED'], env)
    assert r.returncode != 0
    assert 'STARTED' not in r.stdout


def _fake_grafana(tmp_path: Path, exit_code: int = 0) -> tuple[str, Path]:
    """A ``grafana`` on PATH that records its arguments and stdin, never the real CLI."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'grafana-calls'
    tool = bin_dir / 'grafana'
    tool.write_text(
        f'#!/bin/sh\nprintf \'%s\\n\' "$*" >> {log}\nread -r line\nprintf \'stdin=%s\\n\' "$line" >> {log}\nexit {exit_code}\n'
    )
    tool.chmod(0o755)
    return f'{bin_dir}:/usr/bin:/bin', log


def _volume(tmp_path: Path, *, with_database: bool) -> str:
    data = tmp_path / 'grafana_data'
    data.mkdir()
    if with_database:
        (data / 'grafana.db').write_bytes(b'')
    return str(data)


def test_an_existing_volume_takes_the_password_from_the_file_before_grafana_starts(
    tmp_path: Path,
) -> None:
    """Grafana sets the admin password only when it creates its database, so an upgraded volume
    still holding admin/admin would pass the gateway check behind a random file Grafana ignores:
    the wrapper sets the file's password with Grafana's documented reset, the value on stdin."""
    services = _services(tmp_path, {})
    path, log = _fake_grafana(tmp_path)
    env = {
        'PATH': path,
        'OP_GATEWAY_SUBPATHS': 'true',
        'OP_UI_PUBLISH_ADDRESS': '127.0.0.1',
        'GF_PATHS_DATA': _volume(tmp_path, with_database=True),
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'a-random-value-1'),
    }
    r = _wrap(services, 'grafana', ['echo', 'STARTED'], env)
    assert (r.returncode, r.stdout.strip()) == (0, 'STARTED'), r.stderr
    calls = log.read_text().splitlines()
    assert 'cli' in calls[0]
    assert 'admin reset-admin-password --password-from-stdin' in calls[0]
    assert 'a-random-value-1' not in calls[0]
    assert calls[1] == 'stdin=a-random-value-1'


def test_a_reset_that_fails_stops_grafana_from_starting(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    path, _log = _fake_grafana(tmp_path, exit_code=1)
    env = {
        'PATH': path,
        'OP_GATEWAY_SUBPATHS': 'true',
        'OP_UI_PUBLISH_ADDRESS': '127.0.0.1',
        'GF_PATHS_DATA': _volume(tmp_path, with_database=True),
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'a-random-value-1'),
    }
    r = _wrap(services, 'grafana', ['echo', 'STARTED'], env)
    assert r.returncode != 0
    assert 'STARTED' not in r.stdout
    assert 'secrets/grafana/admin_password' in r.stderr


def test_a_new_volume_is_left_to_grafana_and_the_file_alone(tmp_path: Path) -> None:
    """No database yet: Grafana's first start reads the file, and the CLI would create an empty database."""
    services = _services(tmp_path, {})
    path, log = _fake_grafana(tmp_path)
    env = {
        'PATH': path,
        'OP_GATEWAY_SUBPATHS': 'false',
        'GF_PATHS_DATA': _volume(tmp_path, with_database=False),
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'a-random-value-1'),
    }
    assert _wrap(services, 'grafana', ['echo', 'STARTED'], env).stdout.strip() == 'STARTED'
    assert not log.exists()


def test_the_default_password_in_the_file_still_refuses_after_the_reset(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    path, _log = _fake_grafana(tmp_path)
    env = {
        'PATH': path,
        'OP_GATEWAY_SUBPATHS': 'true',
        'OP_UI_PUBLISH_ADDRESS': '127.0.0.1',
        'GF_PATHS_DATA': _volume(tmp_path, with_database=True),
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'admin'),
    }
    r = _wrap(services, 'grafana', ['echo', 'STARTED'], env)
    assert r.returncode != 0
    assert 'STARTED' not in r.stdout


def test_grafana_default_password_is_still_allowed_without_the_gateway(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    env = {
        'OP_GATEWAY_SUBPATHS': 'false',
        'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'admin'),
    }
    assert _wrap(services, 'grafana', ['echo', 'STARTED'], env).stdout.strip() == 'STARTED'


@pytest.mark.parametrize('address', ['0.0.0.0', '192.168.1.5', '10.1.2.3', ''])
def test_every_ui_refuses_to_start_published_beyond_loopback_in_gateway_mode(
    tmp_path: Path, address: str
) -> None:
    services = _services(tmp_path, {})
    for name in UI_SERVICES:
        env = {
            'OP_GATEWAY_SUBPATHS': 'true',
            'OP_UI_PUBLISH_ADDRESS': address,
            'GF_SECURITY_ADMIN_PASSWORD__FILE': _password_file(tmp_path, 'not-admin'),
        }
        r = _wrap(services, name, ['echo', 'STARTED'], env)
        assert r.returncode != 0, name
        assert 'STARTED' not in r.stdout, name
        assert 'OP_UI_BIND_ADDRESS' in r.stderr, name


def test_the_wrapper_receives_the_publish_address_from_the_bind_variables(tmp_path: Path) -> None:
    for env, expected in (
        ({}, '127.0.0.1'),
        ({'OP_BIND_ADDRESS': '10.1.2.3'}, '10.1.2.3'),
        ({'OP_BIND_ADDRESS': '10.1.2.3', 'OP_UI_BIND_ADDRESS': '127.0.0.1'}, '127.0.0.1'),
    ):
        services = _services(tmp_path, env)
        for name in UI_SERVICES:
            assert services[name]['environment']['OP_UI_PUBLISH_ADDRESS'] == expected, name


def test_an_unparseable_switch_is_refused(tmp_path: Path) -> None:
    services = _services(tmp_path, {})
    r = _wrap(services, 'prometheus', ['echo', 'STARTED'], {'OP_GATEWAY_SUBPATHS': 'maybe'})
    assert r.returncode != 0
    assert 'STARTED' not in r.stdout
