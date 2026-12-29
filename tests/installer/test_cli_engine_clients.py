"""`./openprocessor engine-clients`: who may call the frame engine, and the engine's signed port.

Every run uses the shimmed docker, ip and ss: no daemon, no network. The shim runs the scripts the command sends into
the engine's container on this host, against a fake `/proc` and a fake `op-frame-engine` that answers a signed call
as the engine's door does. `docker compose config`, which reads files only, is the real one.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import stat
import subprocess
import tomllib
from typing import TYPE_CHECKING, Any

import pytest
from _setup_dry_run_helpers import configure, env_file
from installer_harness import PROJECT, REPO_ROOT, reset_mutations, run_bash
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed
    from installer_snapshots import Restore

LIB = REPO_ROOT / 'scripts' / 'lib' / 'cli_engine_clients.sh'
CLIENTS_RS = REPO_ROOT / 'engine' / 'crates' / 'op_vision_server' / 'src' / 'clients.rs'
LIMITS_RS = REPO_ROOT / 'engine' / 'crates' / 'op_vision_proto' / 'src' / 'limits.rs'
PLAN = REPO_ROOT / 'docs' / 'design' / 'v080_rust' / '38_shared_service_in_080_cards.md'
MOUNTED = '/run/secrets/op_engine'
FIELDS = {'name', 'secret_file', 'max_class', 'max_in_flight', 'mounts', 'operator'}
LAN = '10.0.0.5'
PUBLIC = '203.0.113.9'

# Answers `op-frame-engine health` as an engine with a door does (engine/crates/frame_engine/src/health.rs): it signs
# in as the client of the clients file it is given, and the engine compares the secret with its own table. A file
# that cannot be used makes it ask only whether the process lives.
FAKE_ENGINE = """#!/usr/bin/python3 -I
import os, sys, tomllib
from pathlib import Path

state = Path(os.environ['SHIM_STATE'])
engine = Path((state / 'engine_dir').read_text())
door = (state / 'engine_door').read_text() if (state / 'engine_door').exists() else 'enforcing'
assert sys.argv[1:] == ['health', '--timeout-seconds', '5'], sys.argv
if door == 'down':
    sys.exit('ERROR no engine on port 8001: refused')
if door == 'open':
    sys.exit(0)

def host(path):
    return Path(path.replace('/run/secrets/op_engine', str(engine), 1))

def secret(path):
    file = host(path)
    assert not file.stat().st_mode & 0o006
    text = file.read_text().strip()
    assert len(text) >= 32 and text.isprintable()
    return text

try:
    path = Path(os.environ['OP_FRAME_ENGINE_CLIENTS_FILE'])
    assert not path.stat().st_mode & 0o006
    (own,) = tomllib.loads(path.read_text())['client']
    assert set(own) == {'name', 'secret_file', 'max_class', 'max_in_flight', 'mounts', 'operator'}
    sent = secret(own['secret_file'])
except Exception as exc:
    print(f'ERROR the health check cannot sign in, so it asks only for life: {exc!r}')
    sys.exit(0)

held = state / 'engine_table'
table = tomllib.loads((held if held.exists() else engine / 'clients.toml').read_text())['client']
known = {c['name']: secret(c['secret_file']) for c in table}
if known.get(own['name']) != sent:
    print("ERROR ModelReady: code: 'The request does not have valid authentication credentials'")
    sys.exit(1)
if door == 'not_ready':
    print('ERROR the engine on port 8001 is not ready')
    sys.exit(1)
"""


class Install:
    def __init__(self, shimmed: Shimmed, inst: Path) -> None:
        self.shimmed = shimmed
        self.inst = inst
        self.engine = inst / 'secrets' / 'engine'
        self.table = self.engine / 'clients.toml'
        reset_mutations(shimmed)
        shimmed.flag('allow_mutations')
        shimmed.flag('engine_dir', str(self.engine))
        fake = shimmed.state / 'engine_bin' / 'op-frame-engine'
        fake.parent.mkdir(exist_ok=True)
        fake.write_text(FAKE_ENGINE)
        fake.chmod(0o755)
        self.running('frame-engine')
        self.engine_catches_sighup(True)

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return cli(self.shimmed, self.inst, 'engine-clients', *args, **env)

    def ok(self, *args: str, **env: str) -> str:
        done = self.run(*args, **env)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout + done.stderr

    def refused(self, *args: str, **env: str) -> str:
        done = self.run(*args, **env)
        said = done.stdout + done.stderr
        assert done.returncode != 0, said
        # refused by the command itself, not because the CLI does not know it
        assert '[ERROR]' in said, said
        assert 'Unknown command' not in said, said
        return said

    def running(self, *services: str) -> None:
        self.shimmed.flag('running_services', ''.join(f'{s}\n' for s in services))

    def engine_catches_sighup(self, catches: bool) -> None:
        """The container's /proc: the init, the serving engine as its child, and a health command beside it."""
        rows = [
            ('1', 'docker-init', '0', '0000000000000001'),
            ('7', 'op-frame-engine', '1', '0000000180004003' if catches else '0000000180004002'),
            ('31', 'op-frame-engine', '0', '0000000180004002' if catches else '0000000180004003'),
        ]
        for pid, name, parent, caught in rows:
            folder = self.shimmed.state / 'proc' / pid
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'status').write_text(
                f'Name:\t{name}\nState:\tS (sleeping)\nPid:\t{pid}\nPPid:\t{parent}\nSigCgt:\t{caught}\n'
            )

    def client(self, name: str) -> dict[str, Any]:
        (found,) = [c for c in self.clients() if c['name'] == name]
        return found

    def clients(self) -> list[dict[str, Any]]:
        return tomllib.loads(self.table.read_text())['client']

    def names(self) -> list[str]:
        return [c['name'] for c in self.clients()]

    def secret_files(self) -> list[str]:
        return sorted(p.name for p in (self.engine / 'clients').iterdir())

    def secret(self, name: str) -> str:
        return (self.engine / 'clients' / name).read_text()

    def calls(self, word: str) -> list[str]:
        return [ln for ln in self.shimmed.mutating_docker_calls() if f' {word} ' in f'{ln} ']

    def signals(self) -> list[str]:
        return [ln for ln in self.calls('kill') if ln.endswith('kill -s SIGHUP frame-engine')]

    def watch_signal(self, *files: Path) -> None:
        self.shimmed.flag('snapshot_at_signal', ''.join(f'{f}\n' for f in files))

    def at_signal(self, name: str) -> str:
        return (self.shimmed.state / 'at_signal' / name).read_text()

    def env(self) -> dict[str, str]:
        return env_file(self.shimmed)

    def set_env(self, **values: str) -> None:
        env = self.inst / '.env'
        kept = [ln for ln in env.read_text().splitlines() if ln.split('=', 1)[0] not in values]
        env.write_text('\n'.join([*kept, *(f'{k}={v}' for k, v in values.items())]) + '\n')


def assert_engine_would_start(at: Install) -> None:
    """The rules of the engine's table parser, over the files as they are."""
    document = tomllib.loads(at.table.read_text())
    assert set(document) == {'client'}
    clients = document['client']
    assert 1 <= len(clients) <= 16
    secrets = []
    for client in clients:
        assert set(client) == FIELDS
        assert re.fullmatch(r'[a-z0-9-]{1,64}', client['name'])
        assert client['max_class'] in ('live', 'interactive', 'bulk', 'backfill')
        assert client['max_in_flight'] > 0
        assert client['secret_file'].startswith(f'{MOUNTED}/')
        file = at.engine / client['secret_file'].removeprefix(f'{MOUNTED}/')
        assert not file.stat().st_mode & 0o006
        secrets.append(file.read_text().strip())
        assert len(secrets[-1]) >= 32
    assert not at.table.stat().st_mode & 0o006
    assert len(set(secrets)) == len(secrets)
    assert len({c['name'] for c in clients}) == len(clients)


@pytest.fixture
def product(shimmed: Shimmed, restore: Restore) -> Install:
    return Install(shimmed, restore('installed', shimmed).resolve())


@pytest.fixture
def alone(shimmed: Shimmed) -> Install:
    done = configure(shimmed, tiers='engine')
    assert done.returncode == 0, done.stdout + done.stderr
    return Install(shimmed, (shimmed.root / 'inst').resolve())


@pytest.fixture(params=['product', 'alone'])
def either(request: pytest.FixtureRequest) -> Install:
    return request.getfixturevalue(request.param)


def _compose_config(inst: Path, *extra: str) -> str:
    """The real `docker compose config` of the install, with the file list its CLI uses."""
    listed = run_bash(
        f'source "{inst}/scripts/lib/compose_files.sh" && compose_file_args "{inst}" '
        '&& printf "%s\\n" "${COMPOSE_FILE_ARGS[@]}"'
    )
    assert listed.returncode == 0, listed.stderr
    env_files = [p for p in (inst / '.install' / 'managed.env', inst / '.env') if p.is_file()]
    return subprocess.run(
        [
            'docker',
            'compose',
            '-p',
            PROJECT,
            *[arg for path in env_files for arg in ('--env-file', str(path))],
            '--project-directory',
            str(inst),
            *listed.stdout.split(),
            'config',
            *extra,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'},
    ).stdout


def _callers(inst: Path) -> set[str]:
    resolved = json.loads(_compose_config(inst, '--format', 'json'))
    return {
        name
        for name, service in resolved['services'].items()
        for volume in service.get('volumes', [])
        if str(volume.get('source', '')).endswith('/engine/clients/openprocessor')
    }


# --- add ---------------------------------------------------------------------------


def test_add_writes_the_client_its_secret_and_tells_the_engine(either: Install) -> None:
    either.watch_signal(either.table, either.engine / 'clients' / 'scans')
    out = either.ok('add', 'scans', '--mount', 'source/scans', '--mount', 'landing')
    secret = either.secret('scans')
    assert either.client('scans') == {
        'name': 'scans',
        'secret_file': f'{MOUNTED}/clients/scans',
        'max_class': 'bulk',
        'max_in_flight': 16,
        'mounts': ['source/scans', 'landing'],
        'operator': False,
    }
    assert either.client('openprocessor')['operator'] is True
    assert_engine_would_start(either)
    # the signal came after both files were in place
    assert len(either.signals()) == 1
    assert 'name = "scans"' in either.at_signal('clients.toml')
    assert either.at_signal('scans') == secret
    for said in (
        f'{PROJECT}_engine_net',
        'openprocessor-engine:8001',
        'not published',
        'op-client: scans',
        'op-queue-class: bulk',
        f'source: {either.engine}/clients/scans',
        'target: /run/secrets/op_engine_client_secret',
    ):
        assert said in out, said


def test_no_output_and_no_command_line_holds_a_secret(either: Install) -> None:
    said = either.ok('add', 'scans')
    values = [either.secret('scans'), either.secret('openprocessor')]
    said += either.ok('list') + either.ok('check', 'scans') + either.ok('rotate', 'scans')
    values.append(either.secret('scans'))
    said += either.ok('check', 'scans') + either.ok('publish') + either.ok('remove', 'scans')
    said += either.shimmed.log.read_text()
    for value in values:
        assert value not in said
    assert re.fullmatch(r'[0-9a-f]{48}', values[0])


@pytest.mark.parametrize(
    ('args', 'calls'),
    [
        ((), 16),
        (('--class', 'bulk'), 16),
        (('--class', 'backfill'), 16),
        (('--class', 'interactive'), 4),
        (('--class', 'live'), 4),
        (('--class', 'interactive', '--in-flight', '9'), 9),
    ],
)
def test_add_defaults_by_class(product: Install, args: tuple[str, ...], calls: int) -> None:
    product.ok('add', 'scans', *args)
    assert product.client('scans')['max_in_flight'] == calls
    assert product.client('scans')['max_class'] == (args[1] if args else 'bulk')


def test_add_refuses_a_name_that_is_taken(product: Install) -> None:
    product.ok('add', 'scans')
    before = (product.table.read_text(), product.secret('scans'))
    assert 'already a client' in product.refused('add', 'scans')
    assert 'already a client' in product.refused('add', 'openprocessor')
    assert (product.table.read_text(), product.secret('scans')) == before


@pytest.mark.parametrize(
    'args',
    [
        ('a/b',),
        ('../a',),
        ('A',),
        ('a b',),
        ('',),
        ('x' * 65,),
        ('--class', 'bulk'),
        ('scans', '--class', 'urgent'),
        ('scans', '--class'),
        ('scans', '--in-flight', '0'),
        ('scans', '--in-flight', 'many'),
        ('scans', '--mount', '/source'),
        ('scans', '--mount', 'source/../x'),
        ('scans', '--mount', 'source//x'),
        ('scans', '--mount', 'source/'),
        ('scans', '--mount', './source'),
        ('scans', '--mount', 'a"b'),
        ('scans', '--mount', 'x' * 129),
        ('scans', '--operator', 'true'),
    ],
)
def test_add_refuses_what_the_engine_would_and_writes_nothing(
    product: Install, args: tuple[str, ...]
) -> None:
    before = product.table.read_text()
    product.refused('add', *args)
    assert product.table.read_text() == before
    assert product.secret_files() == ['openprocessor']
    assert product.signals() == []


def test_add_stops_at_the_most_clients_the_engine_takes(product: Install) -> None:
    entry = (
        '\n[[client]]\nname = "c{n}"\nsecret_file = "' + MOUNTED + '/clients/c{n}"\n'
        'max_class = "bulk"\nmax_in_flight = 1\nmounts = []\noperator = false\n'
    )
    product.table.write_text(
        product.table.read_text() + ''.join(entry.format(n=n) for n in range(15))
    )
    before = product.table.read_text()
    assert 'at most 16' in product.refused('add', 'one-more')
    assert product.table.read_text() == before


def test_a_rewritten_file_keeps_its_group_read_and_is_never_open_to_all(product: Install) -> None:
    secret = product.engine / 'clients' / 'openprocessor'
    secret.chmod(0o640)
    product.table.chmod(0o644)
    product.ok('add', 'scans')
    assert stat.S_IMODE(product.table.stat().st_mode) == 0o640
    assert stat.S_IMODE((product.engine / 'clients' / 'scans').stat().st_mode) == 0o640
    product.ok('rotate', 'scans')
    assert stat.S_IMODE((product.engine / 'clients' / 'scans').stat().st_mode) == 0o640
    assert sorted(p.name for p in product.engine.iterdir()) == ['clients', 'clients.toml']


# --- one change at a time ----------------------------------------------------------


def _start(at: Install, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [str(at.inst / 'openprocessor'), 'engine-clients', *args],
        cwd=str(at.shimmed.root),
        env=at.shimmed.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def test_two_adds_at_the_same_time_both_stay(product: Install) -> None:
    slow = product.shimmed.bin / 'mv'
    slow.write_text('#!/bin/bash\nsleep 1\nexec /usr/bin/mv "$@"\n')
    slow.chmod(0o755)
    runs = [_start(product, 'add', name) for name in ('scans', 'clips')]
    for proc in runs:
        out, _ = proc.communicate(timeout=60)
        assert proc.returncode == 0, out
    assert sorted(product.names()) == ['clips', 'openprocessor', 'scans']
    assert_engine_would_start(product)


@pytest.mark.parametrize(
    'args', [('add', 'scans'), ('rotate', 'openprocessor'), ('publish',)], ids=lambda a: a[0]
)
def test_a_change_waits_for_the_one_that_runs(product: Install, args: tuple[str, ...]) -> None:
    (product.shimmed.state / 'config.yaml').write_text('services: {}\n')
    before = (product.table.read_text(), product.secret('openprocessor'), product.env())
    held = os.open(product.engine, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        proc = _start(product, *args)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=4)
        assert (product.table.read_text(), product.secret('openprocessor'), product.env()) == before
    finally:
        os.close(held)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, out


# --- rotate and remove -------------------------------------------------------------


def test_rotate_writes_a_new_secret_and_then_tells_the_engine(either: Install) -> None:
    either.ok('add', 'scans')
    before, table = either.secret('scans'), either.table.read_text()
    either.watch_signal(either.engine / 'clients' / 'scans')
    either.ok('rotate', 'scans')
    after = either.secret('scans')
    assert after != before
    assert either.at_signal('scans') == after
    assert either.table.read_text() == table
    assert len(either.signals()) == 2
    assert either.calls('up') == []
    assert_engine_would_start(either)


def test_rotating_the_products_secret_recreates_the_engine_and_its_callers(
    product: Install,
) -> None:
    (product.shimmed.state / 'config.yaml').write_text(_compose_config(product.inst))
    callers = _callers(product.inst)
    assert {'api-py', 'jobs-worker', 'library-worker'} <= callers
    stopped = 'library-render'
    product.running('frame-engine', 'postgres', *(callers - {stopped}))
    before = product.secret('openprocessor')
    product.ok('rotate', 'openprocessor')
    assert product.secret('openprocessor') != before
    assert product.signals() == []
    (up,) = product.calls('up')
    recreated = up.split(' up -d --no-deps --force-recreate ')[1].split()
    assert sorted(recreated) == sorted({'frame-engine', *callers} - {stopped})
    assert 'postgres' not in recreated


def test_rotating_the_products_secret_on_the_engine_alone_only_signals(alone: Install) -> None:
    (alone.shimmed.state / 'config.yaml').write_text(_compose_config(alone.inst))
    before = alone.secret('openprocessor')
    alone.ok('rotate', 'openprocessor')
    assert alone.secret('openprocessor') != before
    assert len(alone.signals()) == 1
    assert alone.calls('up') == []


def test_remove_takes_the_table_and_the_secret_and_leaves_the_rest(either: Install) -> None:
    either.ok('add', 'scans')
    either.ok('add', 'clips')
    text = either.table.read_text().replace(
        '[[client]]\nname = "clips"', '# the clip app\n[[client]]\nname = "clips"'
    )
    either.table.write_text(text)
    either.watch_signal(either.table)
    either.ok('remove', 'scans')
    assert either.names() == ['openprocessor', 'clips']
    assert '# the clip app\n[[client]]\nname = "clips"' in either.table.read_text()
    assert either.secret_files() == ['clips', 'openprocessor']
    assert 'name = "scans"' not in either.at_signal('clients.toml')
    assert_engine_would_start(either)
    either.ok('remove', 'clips')
    assert either.names() == ['openprocessor']
    assert_engine_would_start(either)


def test_the_products_own_client_cannot_be_removed(either: Install) -> None:
    before = (either.table.read_text(), either.secret('openprocessor'))
    assert 'rotate' in either.refused('remove', 'openprocessor')
    assert (either.table.read_text(), either.secret('openprocessor')) == before


def test_an_unknown_client_is_named(product: Install) -> None:
    for command in ('rotate', 'remove', 'check'):
        assert "no client 'ghost'" in product.refused(command, 'ghost')


def test_a_file_written_by_hand_is_read(product: Install) -> None:
    (product.engine / 'clients' / 'scans').write_text('s' * 40)
    (product.engine / 'clients' / 'scans').chmod(0o600)
    product.table.write_text(
        product.table.read_text()
        + "\n[[ client ]]  # by hand\nsecret_file='"
        + MOUNTED
        + "/clients/scans'\n  name = 'scans' # the scanner\nmax_class = \"bulk\"\n"
        'max_in_flight=2\nmounts = [\n  "source/a",  # one\n  "source/b",\n]\noperator = false\n'
    )
    row = next(ln for ln in product.ok('list').splitlines() if ln.startswith('scans'))
    assert row.split() == ['scans', 'bulk', '2', 'false', 'present', 'source/a,source/b']
    product.ok('remove', 'scans')
    assert product.names() == ['openprocessor']
    assert not (product.engine / 'clients' / 'scans').exists()
    assert_engine_would_start(product)


@pytest.mark.parametrize(
    'added', ['extra = 1\n', '[limits]\nx = 1\n', 'client = []\n', 'note = """\n[[client]]\n"""\n']
)
def test_a_file_this_cannot_rewrite_is_left_alone(product: Install, added: str) -> None:
    product.table.write_text(added + product.table.read_text())
    before = product.table.read_text()
    for args in (('add', 'scans'), ('rotate', 'openprocessor'), ('remove', 'scans'), ('list',)):
        assert 'by hand' in product.refused(*args)
    assert product.table.read_text() == before
    assert product.signals() == []


def test_a_secret_file_outside_the_mounted_folder_is_not_touched(product: Install) -> None:
    product.ok('add', 'scans')
    outside = product.inst / 'secrets' / 'other'
    outside.write_text('o' * 40)
    for path in (f'{MOUNTED}/../other', str(outside)):
        product.table.write_text(
            re.sub(r'secret_file = "[^"]*(clients/scans|other)"', f'secret_file = "{path}"',
                   product.table.read_text())
        )  # fmt: skip
        assert 'by hand' in product.refused('rotate', 'scans')
        assert outside.read_text() == 'o' * 40


# --- telling the engine ------------------------------------------------------------


def test_a_stopped_engine_is_not_signalled(product: Install) -> None:
    product.running('api-py')
    assert 'not running' in product.ok('add', 'scans')
    assert product.signals() == []
    assert product.calls('exec') == []


def test_an_engine_that_does_not_catch_sighup_is_not_signalled(product: Install) -> None:
    product.engine_catches_sighup(False)
    out = product.refused('add', 'scans')
    assert 'not applied' in out
    assert 'restart frame-engine' in out
    assert product.signals() == []
    assert 'scans' in product.names()


def test_a_restarting_engine_reads_at_its_next_start_and_is_published_anew(
    product: Install,
) -> None:
    product.running('api-py')
    product.shimmed.flag('restarting_services', 'frame-engine\n')
    assert 'when it starts' in product.ok('add', 'scans')
    assert product.signals() == []
    # a port that stops the engine from starting must be closable: the engine is made again
    product.ok('publish')
    product.ok('unpublish')
    assert len(product.calls('up')) == 2


def test_rotate_keeps_the_owner_and_mode_the_clients_own_file_has(product: Install) -> None:
    product.ok('add', 'scans')
    (product.engine / 'clients' / 'scans').chmod(0o640)
    product.ok('rotate', 'scans')
    assert stat.S_IMODE((product.engine / 'clients' / 'scans').stat().st_mode) == 0o640
    assert stat.S_IMODE((product.engine / 'clients' / 'openprocessor').stat().st_mode) == 0o600


# --- check -------------------------------------------------------------------------


def test_check_signs_in_as_the_client_and_sees_a_wrong_secret_refused(either: Install) -> None:
    either.ok('add', 'scans', '--class', 'backfill')
    out = either.ok('check', 'scans')
    assert "accepts 'scans'" in out
    assert 'refuses a wrong one' in out
    assert len(either.calls('exec')) == 3  # add's look at the signal handler, then two calls


def test_check_counts_an_accepted_call_of_an_engine_that_is_still_loading(product: Install) -> None:
    product.shimmed.flag('engine_door', 'not_ready')
    assert "accepts 'openprocessor'" in product.ok('check', 'openprocessor')


@pytest.mark.parametrize(
    ('door', 'said'),
    [('open', 'nothing was proven'), ('down', 'could not be asked')],
)
def test_check_prints_no_success_it_has_not_seen(product: Install, door: str, said: str) -> None:
    product.ok('add', 'scans')
    product.shimmed.flag('engine_door', door)
    out = product.refused('check', 'scans')
    assert said in out
    assert 'accepts' not in out


def test_check_says_when_the_engine_still_holds_the_old_clients(product: Install) -> None:
    product.shimmed.flag('engine_table', product.table.read_text())
    product.ok('add', 'scans')
    out = product.refused('check', 'scans')
    assert "refused 'scans'" in out
    assert 'accepts' not in out


def test_check_does_not_take_an_unusable_secret_for_a_sign_in(product: Install) -> None:
    product.ok('add', 'scans')
    (product.engine / 'clients' / 'scans').write_text('short')
    out = product.refused('check', 'scans')
    assert 'not checked' in out
    assert 'accepts' not in out


def test_check_needs_a_secret_the_engine_would_read_and_a_running_engine(product: Install) -> None:
    product.ok('add', 'scans')
    file = product.engine / 'clients' / 'scans'
    file.chmod(0o604)
    assert 'open to every user' in product.refused('check', 'scans')
    file.unlink()
    assert 'rotate scans' in product.refused('check', 'scans')
    product.running()
    assert 'not running' in product.refused('check', 'openprocessor')


# --- publish and unpublish ---------------------------------------------------------


def _overlay_in(up: str) -> bool:
    return 'docker-compose.engine-published.yml' in up


def test_publish_opens_the_port_on_loopback_and_recreates_the_engine(either: Install) -> None:
    out = either.ok('publish')
    values = either.env()
    assert (values['OP_ENGINE_BIND_ADDRESS'], values['OP_ENGINE_PORT']) == ('127.0.0.1', '4620')
    assert 'recreating the engine' in out
    (up,) = either.calls('up')
    assert _overlay_in(up)
    assert re.search(
        r'up -d --no-deps --force-recreate --wait --wait-timeout \d+ frame-engine$', up
    )
    engine = json.loads(_compose_config(either.inst, '--format', 'json'))['services'][
        'frame-engine'
    ]
    assert [
        (p['host_ip'], p['published'], p['target']) for p in engine['ports'] if p['target'] == 8003
    ] == [('127.0.0.1', '4620', 8003)]
    assert '127.0.0.1:4620' in either.ok('add', 'scans')
    assert '127.0.0.1:4620' in either.ok('list')


def test_unpublish_removes_both_settings_and_recreates_the_engine(either: Install) -> None:
    either.ok('publish')
    managed = either.inst / '.install' / 'managed.env'
    managed.write_text(managed.read_text() + 'OP_ENGINE_PORT=4620\n')
    out = either.ok('unpublish')
    assert not {'OP_ENGINE_BIND_ADDRESS', 'OP_ENGINE_PORT'} & set(either.env())
    assert 'recreating the engine' in out
    ups = either.calls('up')
    assert len(ups) == 2
    assert not _overlay_in(ups[1])
    assert 'was not published' in either.ok('unpublish')
    assert len(either.calls('up')) == 2


def test_a_stopped_engine_is_not_started_by_publish(product: Install) -> None:
    product.running()
    assert 'applies when it starts' in product.ok('publish')
    assert product.env()['OP_ENGINE_BIND_ADDRESS'] == '127.0.0.1'
    assert product.calls('up') == []


def test_publish_moves_past_a_taken_port_as_the_installer_does(product: Install) -> None:
    product.shimmed.containers([('other', '/elsewhere', 'other-x', '0.0.0.0:4620->80/tcp', 'x')])
    product.shimmed.flag('ports_in_use', '4621\n')
    product.ok('publish')
    assert product.env()['OP_ENGINE_PORT'] == '4622'


def test_publish_keeps_the_port_the_install_has(product: Install) -> None:
    product.set_env(OP_ENGINE_PORT='4777')
    product.ok('publish')
    assert product.env()['OP_ENGINE_PORT'] == '4777'


def test_publish_on_a_lan_address_needs_tls(either: Install) -> None:
    either.shimmed.flag('ip_addrs', f'eth0 {LAN}/24\n')
    assert 'needs TLS' in either.refused('publish', '--address', LAN)
    assert 'OP_ENGINE_BIND_ADDRESS' not in either.env()
    assert either.calls('up') == []
    for name in ('fullchain.pem', 'privkey.pem'):
        (either.inst / 'secrets' / 'tls' / name).write_text('pem')
    either.ok('publish', '--address', LAN)
    assert either.env()['OP_ENGINE_BIND_ADDRESS'] == LAN
    assert f'{LAN}:4620 (TLS' in either.ok('add', 'scans')


@pytest.mark.parametrize(
    'address', [PUBLIC, '0.0.0.0', '172.17.0.1', '10.9.9.9', '127.0.0.999', 'x']
)
def test_publish_refuses_an_address_that_is_public_or_not_of_this_computer(
    product: Install, address: str
) -> None:
    product.shimmed.flag('ip_addrs', f'eth0 {LAN}/24\neth1 {PUBLIC}/24\ndocker0 172.17.0.1/16\n')
    for name in ('fullchain.pem', 'privkey.pem'):
        (product.inst / 'secrets' / 'tls' / name).write_text('pem')
    out = product.refused('publish', '--address', address)
    assert ('public address' in out) == (address == PUBLIC)
    assert 'OP_ENGINE_BIND_ADDRESS' not in product.env()
    assert product.calls('up') == []


def test_a_setting_in_the_shell_is_refused(product: Install) -> None:
    assert 'unset' in product.refused('publish', OP_ENGINE_BIND_ADDRESS=PUBLIC)
    assert 'unset' in product.refused('unpublish', OP_ENGINE_PORT='80')
    assert product.calls('up') == []


# --- the engine alone, help, and the rules it shares -------------------------------


def test_help_and_the_release_name_the_command(product: Install) -> None:
    helped = cli(product.shimmed, product.inst, 'help').stdout
    for word in ('add NAME', 'rotate NAME', 'check NAME', 'publish [--address IPV4]', 'unpublish'):
        assert word in helped
    manifest = (REPO_ROOT / 'release-manifest.txt').read_text().splitlines()
    assert 'scripts/lib/cli_engine_clients.sh' in manifest
    assert 'usage:' in product.refused()
    assert 'usage:' in product.refused('list', 'extra')


def _parser_rules() -> dict[str, Any]:
    """The limits of the engine's table parser. Its Rust source is the authority; a tree without the crate holds
    the plan it is built from, which states the name rule and the most clients."""
    if not CLIENTS_RS.is_file():
        plan = PLAN.read_text()
        length = re.search(r'# a-z 0-9 -, at most (\d+)\n', plan)
        most = re.search(r'more than (\d+) clients', plan)
        assert length, 'the plan no longer states the name rule'
        assert most, 'the plan no longer states the most clients'
        return {'length': int(length[1]), 'clients': int(most[1]), 'alphabet': 'a-z0-9-'}
    source = CLIENTS_RS.read_text()

    def constant(name: str, text: str = source) -> int:
        found = re.search(rf'const {name}: usize = (\d+);', text)
        assert found, name
        return int(found[1])

    body = re.search(r'fn is_client_name\(.*?\n}\n', source, re.DOTALL)
    assert body
    predicates = set(re.findall(r"is_ascii_\w+\(\)|b == b'.'", body[0]))
    assert predicates == {'is_ascii_lowercase()', 'is_ascii_digit()', "b == b'-'"}
    return {
        'length': constant('MAX_CLIENT_NAME_BYTES'),
        'clients': constant('MAX_CLIENTS'),
        'alphabet': 'a-z0-9-',
        'mounts': constant('MAX_MOUNTS'),
        'mount_bytes': constant('MAX_NAME_BYTES', LIMITS_RS.read_text()),
    }


def _library(script: str, *args: str) -> str:
    done = run_bash(
        f'set -- {shlex.join(args)}; SCRIPT_DIR="{REPO_ROOT}/scripts"; source "{LIB}"; {script}'
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_name_rule_and_the_limits_are_the_engines() -> None:
    rules = _parser_rules()
    length = rules['length']
    names = [chr(c) for c in range(33, 127)] + [f'a{chr(c)}b' for c in range(32, 127)]
    names += ['', 'x' * length, 'x' * (length + 1), 'é', 'a-', '-a', 'scan-app-2']
    wanted = re.compile(rf'[{rules["alphabet"]}]{{1,{length}}}')
    said = _library('for n in "$@"; do _ec_valid_name "$n" && echo 1 || echo 0; done', *names)
    for name, accepted in zip(names, said.split(), strict=True):
        # the shell is stricter in one way: a leading '-' is a mistyped option
        assert (accepted == '1') == bool(wanted.fullmatch(name) and name[0] != '-'), name
    limits = _library('echo "$_EC_MAX_CLIENTS $_EC_MAX_MOUNTS $_EC_MAX_MOUNT_BYTES"').split()
    assert int(limits[0]) == rules['clients']
    if 'mounts' in rules:
        assert [int(v) for v in limits[1:]] == [rules['mounts'], rules['mount_bytes']]


def test_the_private_ranges_are_the_installers() -> None:
    setup = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    functions = []
    for name in ('is_ipv4', 'url_host', 'is_private_url'):
        found = re.search(rf'^    {name}\(\) \{{\n.*?^    }}\n', setup, re.MULTILINE | re.DOTALL)
        assert found, name
        functions.append(found[0])
    addresses = [
        f'{a}.{b}.0.1'
        for a in (9, 10, 11, 100, 127, 128, 169, 172, 192, 193, 203)
        for b in (0, 15, 16, 31, 32, 167, 168, 169, 254)
    ]
    mine = _library(
        'for a in "$@"; do _ec_private_address "$a" && echo 1 || echo 0; done', *addresses
    )
    theirs = run_bash(
        f'set -- {shlex.join(addresses)}\n'
        + ''.join(functions)
        + 'for a in "$@"; do is_private_url "http://$a" && echo 1 || echo 0; done'
    )
    assert theirs.returncode == 0, theirs.stderr
    assert mine.split() == theirs.stdout.split()
    assert {'0', '1'} == set(mine.split())
