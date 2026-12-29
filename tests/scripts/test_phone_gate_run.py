"""``phone_gate.py run`` with a fake ``docker``, ``ssh`` and build host: the server stops and starts once for each
``GATE`` pair, and the server, the install's addresses, the forwards and the account are put back however the run
ends. Nothing here reaches a machine or a container."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.dev import _phone_gate_install, _phone_gate_run


REPO = Path(__file__).resolve().parents[2]
PASSWORD = 'not-a-real-password-7731'
# `phone_gate run`, with the build host a script of the test and the probe over the forwards left out (no server).
DRIVER = """
import sys
from scripts.dev import _phone_gate_run, phone_gate
_phone_gate_run.MAC_BUILD = sys.argv[1]
_phone_gate_run.check_served_addresses = lambda account, upload_url: None
sys.exit(phone_gate.main(sys.argv[2:]))
"""
DOCKER = """#!/usr/bin/env bash
words=()
while (($#)); do
    case $1 in
        -p | --env-file | --project-directory) shift 2 ;;
        -f) [[ $2 != *phone-gate.json ]] || { override=$(cat "$2"); }; shift 2 ;;
        compose) shift ;;
        *) words+=("$1"); shift ;;
    esac
done
printf '%s\\t%s\\t%s\\n' "${words[*]}" "${OP_SECRETS_DIR-unset}" "${override-}" >> "$FAKE_LOG/docker"
[[ ${words[0]} != port ]] || echo 0.0.0.0:5817
[[ ${words[0]} != "${FAIL_DOCKER-}" ]] || exit 1
"""
SSH = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_LOG/ssh"
exit "${FAKE_SSH_EXIT:-0}"
"""


@dataclass
class Stage:
    root: Path
    env: dict[str, str]

    def mac(self, body: str) -> Path:
        script = self.root / 'mac_build.sh'
        script.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" > "$FAKE_LOG/mac"\n{body}\n')
        script.chmod(0o755)
        return script

    def command(self, mac: Path, platform: str = 'ios') -> list[str]:
        paths = {
            'install': self.root / 'install',
            'seed': self.root / 'seed',
            'account': self.root / 'account',
            'old': self.root / 'old',
            'results': self.root / 'results',
        }
        words = [sys.executable, '-c', DRIVER, str(mac), 'run', '--platform', platform]
        words += ['--project', 'op-test', '--host', 'mac']
        for name, path in paths.items():
            words += [f'--{name}', str(path)]
        return words

    def run(self, mac: Path, platform: str = 'ios') -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(mac, platform),
            cwd=REPO,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def docker(self) -> list[list[str]]:
        """(the compose words, the caller's OP_SECRETS_DIR, the override file) of every call."""
        return [line.split('\t') for line in (self.root / 'docker').read_text().splitlines()]

    def calls(self, verb: str) -> list[str]:
        return [row[0] for row in self.docker() if row[0].split()[0] == verb]


@pytest.fixture
def stage(tmp_path: Path) -> Stage:
    (tmp_path / 'bin').mkdir()
    for name, text in (('docker', DOCKER), ('ssh', SSH)):
        (tmp_path / 'bin' / name).write_text(text)
        (tmp_path / 'bin' / name).chmod(0o755)
    install = tmp_path / 'install'
    (install / 'deploy' / 'compose').mkdir(parents=True)
    (install / 'docker-compose.yml').write_text('services: {}\n')
    (install / 'deploy' / 'compose' / 'docker-compose.home.yml').write_text('services: {}\n')
    (install / '.env').write_text('OP_LAYOUT=home\n')
    (tmp_path / 'account').mkdir()
    account = {'base_url': 'https://localhost:5284', 'email': 'o@round.example', 'ca': 'ca.pem'}
    (tmp_path / 'account' / 'account.json').write_text(
        json.dumps({**account, 'password': PASSWORD})
    )
    for name in ('seed', 'old', 'results'):
        (tmp_path / name).mkdir()
    env = {
        **os.environ,
        'PATH': f'{tmp_path / "bin"}:{os.environ["PATH"]}',
        'FAKE_LOG': str(tmp_path),
        # what a round exports for its own stacks: the install must not get it
        'OP_SECRETS_DIR': '/nowhere/secrets',
    }
    return Stage(tmp_path, env)


LINES = """echo "== run: phone/ios/scripts/gate_e2e.sh (timeout 1s)"
echo "GATE server down"
echo "GATE server up"
echo "ok    step (1 s)"
echo "GATE server down"
echo "GATE server up"
echo "== results to $RANDOM"
echo "GATE server down"
echo "GATE server up"
"""


def assert_put_back(stage: Stage) -> None:
    ups = [row for row in stage.docker() if row[0].startswith('up ')]
    assert len(ups) == 2
    assert 'OP_PUBLIC_URL' in ups[0][2]
    assert ups[1][2] == ''
    assert all(row[0].endswith(' api') for row in ups)
    assert len(stage.calls('stop')) == len(stage.calls('start'))
    assert not (stage.root / 'account').exists()
    assert ' -O exit mac' in (stage.root / 'ssh').read_text()


def test_each_gate_pair_stops_and_starts_the_server_once(stage: Stage) -> None:
    done = stage.run(stage.mac(LINES))
    assert done.returncode == 0, done.stderr
    # two pairs while the gate runs; the pair of the printed summary is not obeyed
    assert stage.calls('stop') == ['stop --timeout 10 api phone-upload'] * 2
    assert stage.calls('start') == ['start api phone-upload'] * 2
    order = [row[0].split()[0] for row in stage.docker()]
    assert order == ['port', 'up', 'stop', 'start', 'stop', 'start', 'up']
    assert_put_back(stage)
    assert PASSWORD not in done.stdout + done.stderr
    assert 'GATE server down' in done.stdout


def test_the_install_is_given_the_forwarded_addresses_with_its_own_settings(stage: Stage) -> None:
    done = stage.run(stage.mac('true'))
    assert done.returncode == 0, done.stderr
    [first, *_] = [row for row in stage.docker() if row[0].startswith('up ')]
    assert json.loads(first[2]) == {
        'services': {
            'api': {
                'environment': {
                    'OP_PUBLIC_URL': 'https://localhost:5284',
                    'OP_PHONE_UPLOAD_PUBLIC_URL': 'https://localhost:5817',
                }
            }
        }
    }
    assert {row[1] for row in stage.docker()} == {'unset'}
    forwards = (stage.root / 'ssh').read_text().splitlines()[0]
    assert '-R localhost:5284:127.0.0.1:5284 -R localhost:5817:127.0.0.1:5817 mac' in forwards
    assert 'ExitOnForwardFailure=yes' in forwards


@pytest.mark.parametrize('platform', ['ios', 'android'])
def test_the_build_host_gets_paths_and_never_the_password(stage: Stage, platform: str) -> None:
    done = stage.run(stage.mac('true'), platform)
    assert done.returncode == 0, done.stderr
    words = (stage.root / 'mac').read_text().split()
    assert PASSWORD not in ' '.join(words)
    assert f'phone/{platform}/scripts/gate_e2e.sh' in words
    for name in ('account', 'seed', 'old'):
        assert f'{name}={stage.root / name}' in words
    reverses = [words[i + 1] for i, word in enumerate(words) if word == '--reverse']
    assert reverses == ([] if platform == 'ios' else ['5284', '5817'])


def test_a_gate_that_dies_with_the_server_down_gets_it_back(stage: Stage) -> None:
    done = stage.run(stage.mac('echo "== run: x"; echo "GATE server down"; exit 7'))
    assert done.returncode == 7, done.stderr
    assert len(stage.calls('stop')) == 1
    assert stage.calls('start') == ['start api phone-upload']
    assert_put_back(stage)


def test_an_interrupted_run_puts_everything_back_and_ends_the_build_host_run(stage: Stage) -> None:
    mac = stage.mac(
        'echo "== run: x"; echo "GATE server down"; echo "$$" > "$FAKE_LOG/pid"; sleep 60'
    )
    child = subprocess.Popen(
        stage.command(mac),
        cwd=REPO,
        env=stage.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert child.stdout is not None
    for line in child.stdout:
        if line.startswith('phone gate: server stopped'):
            break
    child.send_signal(signal.SIGTERM)
    child.communicate(timeout=90)
    assert child.returncode == 128 + signal.SIGTERM
    assert stage.calls('start') == ['start api phone-upload']
    assert_put_back(stage)
    # no wait on the way out: the step that interrupts has a minute before it kills
    assert '--wait' not in [row[0] for row in stage.docker() if row[0].startswith('up ')][-1]
    with pytest.raises(ProcessLookupError):
        os.killpg(int((stage.root / 'pid').read_text()), 0)


def test_forwards_that_fail_end_the_run_before_the_build_host(stage: Stage) -> None:
    stage.env['FAKE_SSH_EXIT'] = '255'
    done = stage.run(stage.mac('true'))
    assert done.returncode == 3, done.stdout
    assert 'ssh forwards to mac failed' in done.stderr
    assert not (stage.root / 'mac').exists()
    assert [row[0].split()[0] for row in stage.docker()] == ['port', 'up', 'up']
    assert not (stage.root / 'account').exists()


def test_a_server_that_cannot_be_stopped_ends_the_run(stage: Stage) -> None:
    stage.env['FAIL_DOCKER'] = 'stop'
    done = stage.run(stage.mac('echo "== run: x"; echo "GATE server down"; sleep 60'))
    assert done.returncode == 3, done.stdout
    assert_put_back(stage)


class Answers:
    """A server that gives a phone the addresses it was told to."""

    base = 'https://localhost:5284'

    def __init__(self, server_url: str, upload_url: str) -> None:
        self.answers = {'server_url': server_url, 'upload_base_url': upload_url}

    def make_library(self, slug: str, name: str) -> None:
        pass

    @staticmethod
    def library(slug: str) -> str:
        return f'/curation/projects/{slug}/library'

    def call(self, method: str, path: str) -> dict[str, str]:
        return self.answers


@pytest.mark.parametrize(
    ('server_url', 'upload_url'),
    [
        ('https://photos.example.org', 'https://localhost:5817/phone/v1/uploads/'),
        ('https://localhost:5284', 'https://photos.example.org/phone/v1/uploads/'),
    ],
)
def test_an_install_that_gives_another_address_is_refused(
    monkeypatch: pytest.MonkeyPatch, server_url: str, upload_url: str
) -> None:
    monkeypatch.setattr(
        _phone_gate_install, '_gate_server', lambda account: Answers(server_url, upload_url)
    )
    with pytest.raises(_phone_gate_install.GateError, match='gives a phone'):
        _phone_gate_install.check_served_addresses(Path('a'), 'https://localhost:5817')
    monkeypatch.setattr(
        _phone_gate_install,
        '_gate_server',
        lambda account: Answers(Answers.base, 'https://localhost:5817/phone/v1/uploads/'),
    )
    _phone_gate_install.check_served_addresses(Path('a'), 'https://localhost:5817')


def test_the_gates_server_class_is_the_one_that_is_loaded(tmp_path: Path) -> None:
    """The probe reuses ``phone/e2e/server.py``: it loads by path and reads the account file."""
    with pytest.raises(FileNotFoundError):
        _phone_gate_install._gate_server(tmp_path / 'account.json')
    assert _phone_gate_run.MAC_BUILD == 'scripts/dev/mac_build.sh'
    assert (REPO / _phone_gate_run.MAC_BUILD).is_file()


def test_the_ssh_control_socket_stays_short_under_a_rounds_tmpdir(stage: Stage) -> None:
    """A round gives each tier a TMPDIR deep under its own folder; a Unix socket path holds 107 bytes and ssh adds
    17 of its own to the one it is given (unix(7), ssh_config(5) ControlPath)."""
    deep = stage.root / ('r' * 90) / 'tmp' / 'android-gate'
    deep.mkdir(parents=True)
    stage.env['TMPDIR'] = str(deep)
    done = stage.run(stage.mac('true'))
    assert done.returncode == 0, done.stderr
    words = (stage.root / 'ssh').read_text().split()
    socket = words[words.index('-S') + 1]
    assert len(socket) + 17 <= 107, socket
