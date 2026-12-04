"""`./openprocessor network status|lan|local` and the installer's `--lan`: who can open the web app.

The command moves only OP_CROPWRIGHT_BIND_ADDRESS and OP_PUBLIC_URL (the address the API accepts a sign-in
from); the backend ports stay on OP_BIND_ADDRESS, loopback by default. Every run uses the shimmed docker, curl
and ip: no daemon, no network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, env_file
from installer_harness import PROJECT, RELEASE
from test_cli_project import cli
from test_tty_prompts import run_with_tty

from src.config.accounts import AccountSettings
from src.core.csrf import request_allowed


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LAN_ADDRESS = '192.0.2.20'
NOT_LAN = ('172.17.0.1', '172.18.0.1', '192.168.122.1', '172.19.0.1')


def _install(shimmed: Shimmed, *flags: str) -> Path:
    result = configure(shimmed, *flags, tiers='cropwright')
    assert result.returncode == 0, result.stderr
    (shimmed.state / 'allow_mutations').unlink()
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)
    shimmed.log.write_text('')
    return (shimmed.root / 'inst').resolve()


@pytest.fixture
def lan_inst(shimmed: Shimmed) -> Path:
    return _install(shimmed)


@pytest.fixture
def local_inst(shimmed: Shimmed) -> Path:
    return _install(shimmed, '--local-only')


def _env(inst: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (inst / '.env').read_text().splitlines():
        if '=' in line and not line.startswith('#'):
            key, value = line.split('=', 1)
            out[key] = value
    return out


def _set_env(inst: Path, **values: str) -> None:
    lines = [
        ln for ln in (inst / '.env').read_text().splitlines() if ln.split('=', 1)[0] not in values
    ]
    lines += [f'{key}={value}' for key, value in values.items() if value]
    (inst / '.env').write_text('\n'.join(lines) + '\n')


def _network(shimmed: Shimmed, inst: Path, *args: str):
    shimmed.flag('allow_mutations')
    return cli(shimmed, inst, 'network', *args, OP_HEALTH_TIMEOUT='1')


def _port(inst: Path) -> str:
    return _env(inst)['OP_CROPWRIGHT_PORT']


# --- status ------------------------------------------------------------------------


def test_status_of_a_lan_install_lists_each_lan_url(shimmed: Shimmed, lan_inst: Path) -> None:
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert done.returncode == 0, done.stderr
    assert f'http://{LAN_ADDRESS}:{_port(lan_inst)}' in done.stdout
    assert 'local network' in done.stdout
    for hidden in NOT_LAN:
        assert hidden not in done.stdout


def test_status_says_the_backend_stays_on_loopback_and_the_api_is_behind_the_sign_in(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert 'OP_BIND_ADDRESS=127.0.0.1' in done.stdout
    assert 'only through the web app' in done.stdout
    assert 'Triton, the database and the other services are not published' in done.stdout


def test_status_of_a_local_install_names_no_lan_url(shimmed: Shimmed, local_inst: Path) -> None:
    done = cli(shimmed, local_inst, 'network', 'status')
    assert done.returncode == 0, done.stderr
    assert 'this computer only' in done.stdout
    assert LAN_ADDRESS not in done.stdout
    assert 'network lan' in done.stdout


def test_status_prints_the_sign_in_address(shimmed: Shimmed, lan_inst: Path) -> None:
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert f'OP_PUBLIC_URL): http://{LAN_ADDRESS}:{_port(lan_inst)}' in done.stdout
    assert 'refuses a sign-in' not in done.stdout + done.stderr


def test_status_warns_when_the_web_app_is_on_the_lan_but_the_sign_in_address_is_loopback(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    _set_env(lan_inst, OP_PUBLIC_URL=f'http://localhost:{_port(lan_inst)}')
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert done.returncode == 0, done.stderr
    assert 'the API refuses a sign-in from another computer' in done.stdout + done.stderr


# --- lan / local -------------------------------------------------------------------


def test_lan_writes_the_key_and_force_recreates_only_the_web_app_and_api(
    shimmed: Shimmed, local_inst: Path
) -> None:
    before = _env(local_inst)
    assert before['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    done = _network(shimmed, local_inst, 'lan')
    assert done.returncode == 0, done.stderr
    after = _env(local_inst)
    assert after['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln]
    assert len(ups) == 1, ups
    assert ups[0].rstrip().endswith('up -d --no-deps --force-recreate cropwright api api-py'), ups[
        0
    ]
    assert after['OP_PUBLIC_URL'] == f'http://{LAN_ADDRESS}:{_port(local_inst)}'
    assert f'http://{LAN_ADDRESS}:{_port(local_inst)}' in done.stdout


def test_lan_checks_the_web_app_with_the_installers_health_checks(
    shimmed: Shimmed, local_inst: Path
) -> None:
    done = _network(shimmed, local_inst, 'lan')
    assert done.returncode == 0, done.stderr
    curls = shimmed.log_lines('curl')
    port = _port(local_inst)
    for path in ('/nginx-health', '/curation/auth/status'):
        assert any(f':{port}{path}' in ln for ln in curls), curls


def test_lan_never_touches_the_backend_bind_address(shimmed: Shimmed, local_inst: Path) -> None:
    before = _env(local_inst)['OP_BIND_ADDRESS']
    for args in (['lan'], ['lan', '--address', LAN_ADDRESS], ['local'], ['lan']):
        assert _network(shimmed, local_inst, *args).returncode == 0
        assert _env(local_inst)['OP_BIND_ADDRESS'] == before == '127.0.0.1'


def test_lan_address_publishes_on_that_one_address(shimmed: Shimmed, local_inst: Path) -> None:
    done = _network(shimmed, local_inst, 'lan', '--address', LAN_ADDRESS)
    assert done.returncode == 0, done.stderr
    assert _env(local_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == LAN_ADDRESS
    assert _env(local_inst)['OP_PUBLIC_URL'] == f'http://{LAN_ADDRESS}:{_port(local_inst)}'


@pytest.mark.parametrize(
    'address', ['nope', '300.1.1.1', '127.0.0.1', '0.0.0.0', '172.17.0.1', '192.0.2.250']
)
def test_lan_address_must_be_a_lan_address_of_this_computer(
    shimmed: Shimmed, local_inst: Path, address: str
) -> None:
    done = _network(shimmed, local_inst, 'lan', '--address', address)
    assert done.returncode == 2, done.stderr
    assert _env(local_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    assert [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln] == []


def test_lan_url_names_the_address_people_use(shimmed: Shimmed, local_inst: Path) -> None:
    url = 'http://photos.home.lan:5185'
    done = _network(shimmed, local_inst, 'lan', '--url', url)
    assert done.returncode == 0, done.stderr
    assert _env(local_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    assert _env(local_inst)['OP_PUBLIC_URL'] == url


@pytest.mark.parametrize('url', ['photos', 'ftp://photos.lan', 'http://photos.lan/path', 'http://'])
def test_lan_url_must_be_an_origin(shimmed: Shimmed, local_inst: Path, url: str) -> None:
    done = _network(shimmed, local_inst, 'lan', '--url', url)
    assert done.returncode == 2, done.stderr
    assert _env(local_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'


def test_lan_keeps_an_address_the_person_set(shimmed: Shimmed, local_inst: Path) -> None:
    _set_env(local_inst, OP_PUBLIC_URL='https://photos.example.test')
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    assert _env(local_inst)['OP_PUBLIC_URL'] == 'https://photos.example.test'
    assert _network(shimmed, local_inst, 'local').returncode == 0
    assert _env(local_inst)['OP_PUBLIC_URL'] == 'https://photos.example.test'


def test_local_puts_the_key_and_the_sign_in_address_back_to_loopback(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    assert _env(lan_inst)['OP_PUBLIC_URL'].startswith(f'http://{LAN_ADDRESS}:')
    done = _network(shimmed, lan_inst, 'local')
    assert done.returncode == 0, done.stderr
    after = _env(lan_inst)
    assert after['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    assert after['OP_PUBLIC_URL'] == f'http://localhost:{_port(lan_inst)}'
    assert after['OP_BIND_ADDRESS'] == '127.0.0.1'
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln]
    assert ups[-1].rstrip().endswith('up -d --no-deps --force-recreate cropwright api api-py')


def test_a_failed_health_check_fails_the_command(shimmed: Shimmed, local_inst: Path) -> None:
    shimmed.flag('health_down')
    done = _network(shimmed, local_inst, 'lan')
    assert done.returncode == 1
    assert 'cropwright' in done.stdout + done.stderr


def test_the_command_refuses_an_install_without_the_web_app(shimmed: Shimmed) -> None:
    result = configure(shimmed, tiers='core')
    assert result.returncode == 0, result.stderr
    inst = (shimmed.root / 'inst').resolve()
    done = _network(shimmed, inst, 'lan')
    assert done.returncode == 1
    assert 'cropwright tier' in done.stdout + done.stderr
    assert (
        'OP_CROPWRIGHT_BIND_ADDRESS' not in _env(inst)
        or _env(inst)['OP_CROPWRIGHT_BIND_ADDRESS'] != '0.0.0.0'
    )


@pytest.mark.parametrize(
    'args',
    [[], ['wipe'], ['lan', '--bogus'], ['lan', '--address'], ['local', 'now'], ['status', 'x']],
)
def test_unknown_usage_exits_2_and_runs_nothing(
    shimmed: Shimmed, local_inst: Path, args: list[str]
) -> None:
    done = _network(shimmed, local_inst, *args)
    assert done.returncode == 2
    assert 'usage: openprocessor network' in done.stdout + done.stderr
    assert shimmed.mutating_docker_calls() == []


# --- the sign-in origin check ------------------------------------------------------


def _signin_allowed(inst: Path, monkeypatch: pytest.MonkeyPatch, origin: str) -> bool:
    for key in ('OP_PUBLIC_URL', 'OP_LOOPBACK_PORTS', 'OP_EXTRA_ORIGINS'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('OP_BIND_ADDRESS', '127.0.0.1')
    public = _env(inst).get('OP_PUBLIC_URL', '')
    if public:
        monkeypatch.setenv('OP_PUBLIC_URL', public)
    allowed = AccountSettings.from_env().allowed_origins()
    return request_allowed(
        'POST', {'origin': origin}, allowed, has_cookie=False, public_auth_post=True
    )


def test_a_lan_browser_can_sign_in_once_the_address_is_written(
    shimmed: Shimmed, local_inst: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = f'http://{LAN_ADDRESS}:{_port(local_inst)}'
    assert _signin_allowed(local_inst, monkeypatch, origin) is False
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    assert _signin_allowed(local_inst, monkeypatch, origin) is True
    assert _signin_allowed(local_inst, monkeypatch, 'http://192.0.2.99:5184') is False
    assert _network(shimmed, local_inst, 'local').returncode == 0
    assert _signin_allowed(local_inst, monkeypatch, origin) is False


def test_the_default_lan_install_writes_the_sign_in_address(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    assert _env(lan_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    assert _env(lan_inst)['OP_PUBLIC_URL'] == f'http://{LAN_ADDRESS}:{_port(lan_inst)}'


def test_a_local_only_install_writes_no_sign_in_address(shimmed: Shimmed, local_inst: Path) -> None:
    assert not _env(local_inst).get('OP_PUBLIC_URL')


def test_answering_yes_to_lan_access_asks_for_the_address(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    args = ['--no-start', '--dir', 'inst', '--project', PROJECT, '--version', RELEASE]
    rc, tty_out, err = run_with_tty(
        shimmed, [*args, '--tiers', 'cropwright'], ['', '192.0.2.77'], b']: '
    )
    assert b'Address other computers will use to open it [192.0.2.20]' in tty_out
    assert rc == 0, err[-2000:]
    env = _env((shimmed.root / 'inst').resolve())
    assert env['OP_PUBLIC_URL'] == f'http://192.0.2.77:{env["OP_CROPWRIGHT_PORT"]}'


# --- the installer's --lan and --local-only ----------------------------------------


def test_lan_flag_switches_a_local_only_install_to_the_lan(shimmed: Shimmed) -> None:
    configure(shimmed, '--local-only', tiers='cropwright')
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    again = configure(shimmed, '--lan', tiers='cropwright')
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    assert env_file(shimmed)['OP_BIND_ADDRESS'] == '127.0.0.1'
    assert env_file(shimmed)['OP_PUBLIC_URL'].startswith(f'http://{LAN_ADDRESS}:')


def test_local_only_flag_switches_a_lan_install_back(shimmed: Shimmed) -> None:
    configure(shimmed, tiers='cropwright')
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    again = configure(shimmed, '--local-only', tiers='cropwright')
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    assert env_file(shimmed)['OP_PUBLIC_URL'].startswith('http://localhost:')


def test_a_plain_rerun_keeps_a_local_only_install_local(shimmed: Shimmed) -> None:
    configure(shimmed, '--local-only', tiers='cropwright')
    again = configure(shimmed, tiers='cropwright')
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'


def test_lan_and_local_only_together_are_a_usage_error(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    done = shimmed.run(
        [
            *('--unattended', '--no-start', '--dir', 'inst', '--project', PROJECT),
            *('--version', RELEASE, '--tiers', 'cropwright', '--lan', '--local-only'),
        ]
    )
    assert done.returncode == 2
    assert '--lan' in done.stderr
