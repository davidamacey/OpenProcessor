"""`./openprocessor network status|lan|local` and the installer's `--lan`: who can open the web app.

The command moves only OP_CROPWRIGHT_BIND_ADDRESS and OP_PUBLIC_URL (the address the API accepts a sign-in
from); the backend ports stay on OP_BIND_ADDRESS, loopback by default. Every run uses the shimmed docker, curl
and ip: no daemon, no network.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, env_file
from installer_harness import PROJECT, RELEASE, REPO_ROOT
from test_cli_project import cli
from test_setup_access import spki_pin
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


def _tls(inst: Path, name: str) -> Path:
    return inst / 'secrets' / 'tls' / name


def _port(inst: Path) -> str:
    return _env(inst)['OP_CROPWRIGHT_PORT']


# --- status ------------------------------------------------------------------------


def test_status_of_a_lan_install_lists_each_lan_url(shimmed: Shimmed, lan_inst: Path) -> None:
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert done.returncode == 0, done.stderr
    assert f'https://{LAN_ADDRESS}:{_port(lan_inst)}' in done.stdout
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
    assert f'OP_PUBLIC_URL): https://{LAN_ADDRESS}:{_port(lan_inst)}' in done.stdout
    assert 'refuses a sign-in' not in done.stdout + done.stderr


def test_status_warns_when_the_web_app_is_on_the_lan_but_the_sign_in_address_is_loopback(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    _set_env(lan_inst, OP_PUBLIC_URL=f'https://localhost:{_port(lan_inst)}')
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
    assert (
        ups[0]
        .rstrip()
        .endswith('up -d --no-deps --force-recreate cropwright phone-upload api api-py')
    ), ups[0]
    assert after['OP_PUBLIC_URL'] == f'https://{LAN_ADDRESS}:{_port(local_inst)}'
    assert f'https://{LAN_ADDRESS}:{_port(local_inst)}' in done.stdout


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
    assert _env(local_inst)['OP_PUBLIC_URL'] == f'https://{LAN_ADDRESS}:{_port(local_inst)}'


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
    url = 'https://photos.home.lan:5185'
    done = _network(shimmed, local_inst, 'lan', '--url', url)
    assert done.returncode == 0, done.stderr
    assert _env(local_inst)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    assert _env(local_inst)['OP_PUBLIC_URL'] == url


@pytest.mark.parametrize(
    'url', ['photos', 'ftp://photos.lan', 'https://photos.lan/path', 'https://']
)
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
    assert _env(lan_inst)['OP_PUBLIC_URL'].startswith(f'https://{LAN_ADDRESS}:')
    done = _network(shimmed, lan_inst, 'local')
    assert done.returncode == 0, done.stderr
    after = _env(lan_inst)
    assert after['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    assert after['OP_PUBLIC_URL'] == f'http://localhost:{_port(lan_inst)}'
    assert not _tls(lan_inst, 'fullchain.pem').exists()
    assert (lan_inst / 'secrets' / 'tls-ca' / 'ca.pem').is_file()
    assert after['OP_BIND_ADDRESS'] == '127.0.0.1'
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln]
    assert (
        ups[-1]
        .rstrip()
        .endswith('up -d --no-deps --force-recreate cropwright phone-upload api api-py')
    )


def test_lan_publishes_the_public_authority_for_the_phones_and_local_takes_it_back(
    shimmed: Shimmed, local_inst: Path
) -> None:
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    assert _env(local_inst)['OP_TLS_LOCAL_CA'] == 'true'
    assert _env(local_inst)['OP_TLS_PIN_SHA256'] == spki_pin(_tls(local_inst, 'fullchain.pem'))
    served = _tls(local_inst, 'ca.pem')
    assert served.read_bytes() == (local_inst / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes()
    assert not _tls(local_inst, 'ca.key').exists()
    assert _network(shimmed, local_inst, 'local').returncode == 0
    assert _env(local_inst)['OP_TLS_LOCAL_CA'] == 'false'
    assert _env(local_inst).get('OP_TLS_PIN_SHA256', '') == ''
    assert not served.exists()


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
    origin = f'https://{LAN_ADDRESS}:{_port(local_inst)}'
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
    assert _env(lan_inst)['OP_PUBLIC_URL'] == f'https://{LAN_ADDRESS}:{_port(lan_inst)}'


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
    assert env['OP_PUBLIC_URL'] == f'https://192.0.2.77:{env["OP_CROPWRIGHT_PORT"]}'


# --- the installer's --lan and --local-only ----------------------------------------


def test_lan_flag_switches_a_local_only_install_to_the_lan(shimmed: Shimmed) -> None:
    configure(shimmed, '--local-only', tiers='cropwright')
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '127.0.0.1'
    again = configure(shimmed, '--lan', tiers='cropwright')
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_CROPWRIGHT_BIND_ADDRESS'] == '0.0.0.0'
    assert env_file(shimmed)['OP_BIND_ADDRESS'] == '127.0.0.1'
    assert env_file(shimmed)['OP_PUBLIC_URL'].startswith(f'https://{LAN_ADDRESS}:')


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


# --- the certificate -----------------------------------------------------------------


def _openssl(*args: str) -> str:
    return subprocess.run(  # openssl from PATH on the test host
        ['openssl', *args], capture_output=True, text=True, check=True, timeout=30
    ).stdout


def _sans(inst: Path) -> set[str]:
    out = _openssl(
        'x509', '-noout', '-ext', 'subjectAltName', '-in', str(_tls(inst, 'fullchain.pem'))
    )
    return {entry.strip() for entry in out.splitlines()[1].split(',')}


def test_a_lan_install_gets_a_certificate_for_the_lan_address_signed_by_a_local_ca(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    sans = _sans(lan_inst)
    assert f'IP Address:{LAN_ADDRESS}' in sans
    assert {'DNS:localhost', 'IP Address:127.0.0.1'} <= sans
    for hidden in NOT_LAN:
        assert f'IP Address:{hidden}' not in sans
    ca = lan_inst / 'secrets' / 'tls-ca'
    subprocess.run(  # openssl from PATH on the test host
        ['openssl', 'verify', '-CAfile', str(ca / 'ca.pem'), str(_tls(lan_inst, 'fullchain.pem'))],
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert (ca / 'ca.key').stat().st_mode & 0o777 == 0o600
    assert not (lan_inst / 'secrets' / 'tls' / 'ca.key').exists()
    assert _env(lan_inst)['OP_TLS_HSTS'] == 'false'


def test_the_edge_has_one_certificate_so_a_browser_that_sends_no_server_name_gets_it() -> None:
    conf = (REPO_ROOT / 'frontend' / 'nginx-tls.conf').read_text()
    directives = [
        ln.split()[0] for ln in conf.splitlines() if ln.strip() and not ln.startswith('#')
    ]
    assert directives.count('ssl_certificate') == 1
    assert 'ssl_reject_handshake' not in conf
    assert 'server_name' not in conf
    assert 'error_page 497 =301 https://$http_host$request_uri;' in conf


def test_lan_checks_the_web_app_over_https(shimmed: Shimmed, local_inst: Path) -> None:
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    port = _port(local_inst)
    curls = shimmed.log_lines('curl')
    assert any('-fsSk' in ln and f'https://127.0.0.1:{port}/nginx-health' in ln for ln in curls), (
        curls
    )
    assert not any(f'http://127.0.0.1:{port}' in ln for ln in curls), curls


def test_lan_on_a_local_only_install_makes_the_certificate_and_local_removes_it(
    shimmed: Shimmed, local_inst: Path
) -> None:
    assert not _tls(local_inst, 'fullchain.pem').exists()
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    assert _tls(local_inst, 'fullchain.pem').is_file()
    assert _tls(local_inst, 'privkey.pem').is_file()
    authority = (local_inst / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes()
    assert _network(shimmed, local_inst, 'local').returncode == 0
    assert not _tls(local_inst, 'fullchain.pem').exists()
    assert not _tls(local_inst, 'privkey.pem').exists()
    assert _network(shimmed, local_inst, 'lan').returncode == 0
    assert (local_inst / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes() == authority


def test_a_new_lan_address_gets_the_certificate_made_again_by_the_same_authority(
    shimmed: Shimmed, lan_inst: Path
) -> None:
    authority = (lan_inst / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes()
    shimmed.flag('ip_addrs', f'eth0 {LAN_ADDRESS}/24\neth1 192.0.2.30/24\ndocker0 172.17.0.1/16\n')
    assert _network(shimmed, lan_inst, 'lan').returncode == 0
    assert {f'IP Address:{LAN_ADDRESS}', 'IP Address:192.0.2.30'} <= _sans(lan_inst)
    assert (lan_inst / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes() == authority


def _own_certificate(folder: Path, name: str = 'photos.lan') -> tuple[Path, Path]:
    cert, key = folder / 'own-cert.pem', folder / 'own-key.pem'
    subprocess.run(  # openssl from PATH on the test host
        [
            *(
                'openssl',
                'req',
                '-x509',
                '-newkey',
                'ec',
                '-pkeyopt',
                'ec_paramgen_curve:prime256v1',
            ),
            *(
                '-nodes',
                '-days',
                '30',
                '-subj',
                f'/CN={name}',
                '-keyout',
                str(key),
                '-out',
                str(cert),
            ),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return cert, key


def test_your_own_certificate_is_used_and_turns_hsts_on(
    shimmed: Shimmed, local_inst: Path, tmp_path: Path
) -> None:
    cert, key = _own_certificate(tmp_path)
    done = _network(shimmed, local_inst, 'lan', '--tls-cert', str(cert), '--tls-key', str(key))
    assert done.returncode == 0, done.stdout + done.stderr
    assert _tls(local_inst, 'fullchain.pem').read_bytes() == cert.read_bytes()
    assert _tls(local_inst, 'privkey.pem').read_bytes() == key.read_bytes()
    assert not (local_inst / '.install' / 'self_signed_tls').exists()
    assert _env(local_inst)['OP_TLS_HSTS'] == 'true'
    assert _network(shimmed, local_inst, 'local').returncode == 0
    assert _tls(local_inst, 'fullchain.pem').read_bytes() == cert.read_bytes()


def test_a_certificate_and_a_key_that_do_not_belong_together_are_refused(
    shimmed: Shimmed, local_inst: Path, tmp_path: Path
) -> None:
    cert, _ = _own_certificate(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    _, wrong_key = _own_certificate(other)
    done = _network(
        shimmed, local_inst, 'lan', '--tls-cert', str(cert), '--tls-key', str(wrong_key)
    )
    assert done.returncode == 1
    assert 'not a certificate and its own key' in done.stdout + done.stderr
    assert not _tls(local_inst, 'fullchain.pem').exists()
    assert [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln] == []


def test_the_installer_takes_your_own_certificate(shimmed: Shimmed, tmp_path: Path) -> None:
    cert, key = _own_certificate(tmp_path)
    done = configure(shimmed, '--tls-cert', str(cert), '--tls-key', str(key), tiers='cropwright')
    assert done.returncode == 0, done.stderr
    inst = (shimmed.root / 'inst').resolve()
    assert _tls(inst, 'fullchain.pem').read_bytes() == cert.read_bytes()
    assert env_file(shimmed)['OP_TLS_HSTS'] == 'true'
    assert env_file(shimmed)['OP_PUBLIC_URL'].startswith(f'https://{LAN_ADDRESS}:')


def test_status_names_the_authority_to_trust(shimmed: Shimmed, lan_inst: Path) -> None:
    done = cli(shimmed, lan_inst, 'network', 'status')
    assert f'{lan_inst}/secrets/tls-ca/ca.pem' in done.stdout
