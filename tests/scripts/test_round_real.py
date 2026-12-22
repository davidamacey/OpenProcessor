"""The test round script run for real, with stubs on PATH: a failing step, a killed one, an interrupt, the preflight.

`scripts/test/round.sh` runs real commands; here `docker`, `cargo`, `trivy`, `ss`, `taskset` and the project's Python are
stubs that record what they were called with, so a round of one small tier runs in seconds and touches no stack, no card and
no checkout. `timeout`, `jq`, `rg`, `git` and the verdict (`scripts/dev/gate_verdict.py`) are the real ones.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
# a round of one tier plans three times and asks tiers.py and jq a few hundred questions: slow on a loaded host
pytestmark = pytest.mark.timeout(900)

FAKE_DOCKER = """#!/bin/bash
echo "docker $*" >> "$FAKE_LOG"
case "$1 $2" in
    "compose version") echo "Docker Compose version v5.0.0" ;;
    "ps --format")
        if [[ $3 == *Ports* ]]; then echo "${FAKE_DOCKER_PS:-}"; else echo "${FAKE_PROJECTS:-}"; fi
        ;;
esac
exit 0
"""
FAKE_SS = """#!/bin/bash
port=${*: -1}
port=${port##*:}
for busy in ${FAKE_BUSY_PORTS:-}; do
    [[ $busy == "$port" ]] && echo "LISTEN 0 4096 127.0.0.1:$port 0.0.0.0:* users:((\\"stranger\\",pid=1,fd=3))"
done
exit 0
"""
FAKE_TASKSET = '#!/bin/bash\nshift 2\nexec "$@"\n'
FAKE_NOOP = '#!/bin/bash\necho "$(basename "$0") $*" >> "$FAKE_LOG"\nexit 0\n'
# The real nvidia-smi of this driver: `-i` does not go with `-L` (exit 2), the query form answers with the index.
FAKE_NVIDIA_SMI = r"""#!/bin/bash
echo "nvidia-smi $*" >> "$FAKE_LOG"
if [[ " $* " == *" -L "* && " $* " == *" -i "* ]]; then
    echo "Option -i is not valid for this command" >&2
    exit 2
fi
if [[ " $* " == *"--query-gpu=index"* ]]; then
    [[ $1 == -i ]] && echo "$2"
    exit 0
fi
exit 0
"""
FAKE_PY = r"""#!__PYTHON__
import os, sys, time
from pathlib import Path

args = sys.argv[1:]
log = os.environ['FAKE_LOG']
Path(log).open('a').write('py ' + ' '.join(args) + '\n')
mode = os.environ.get('FAKE_MODE', 'ok')
real = '__PYTHON__'
if args and args[0].endswith('round_owner_key.py'):
    out = Path(args[args.index('--out-dir') + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'owner.key').write_text('op_abcdefgh_' + 'k' * 24 + '\n')
    sys.exit(0)
if args and args[0].endswith('.py'):
    os.execv(real, [real, *args])
if args[:1] == ['-c']:
    print('-f')
    print('docker/test/compose.yml')
    sys.exit(0)
if args[:2] == ['-m', 'pytest']:
    if '--collect-only' in args:
        print('tests/test_x.py::test_a')
        sys.exit(0)
    junit = next(a.split('=', 1)[1] for a in args if a.startswith('--junitxml='))
    if mode == 'sleep':
        Path(os.environ['FAKE_STARTED']).write_text(str(os.getpid()))
        time.sleep(300)
    if mode == 'nojunit':
        sys.exit(1)
    body = '<failure message="boom">boom</failure>' if mode == 'fail' else ''
    Path(junit).write_text(
        '<testsuites><testsuite name="s"><testcase classname="tests.test_x" name="test_a">'
        + body
        + '</testcase></testsuite></testsuites>'
    )
    sys.exit(1 if mode in ('fail', 'rc1') else 0)
sys.exit(0)
"""


def make_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class Round:
    """One sandbox checkout, the stubs and one `--out` folder."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / 'repo'
        self.out = tmp / 'out'
        self.out.mkdir()
        self.log = tmp / 'calls.log'
        self.log.write_text('')
        self.bin = tmp / 'bin'
        self.bin.mkdir()
        self.inputs = tmp / 'inputs.env'
        self.inputs.write_text('OP_SOMETHING=1\n')
        self.started = tmp / 'started'
        self._checkout()
        self._stubs()
        (self.out / '.built').mkdir()
        (self.out / '.built' / 'images').write_text('')

    def _checkout(self) -> None:
        shutil.copytree(
            REPO / 'scripts' / 'test',
            self.root / 'scripts' / 'test',
            ignore=shutil.ignore_patterns('__pycache__', 'test_inputs.env'),
        )
        (self.root / 'scripts' / 'lib').mkdir()
        shutil.copy(REPO / 'scripts' / 'lib' / 'image_keys.sh', self.root / 'scripts' / 'lib')
        (self.root / 'scripts' / 'dev').mkdir()
        for name in ('gate_verdict.py', 'gate_skips.py', 'gate_skips.txt', 'gate_collect_ids.sh'):
            shutil.copy(REPO / 'scripts' / 'dev' / name, self.root / 'scripts' / 'dev' / name)
        shutil.copytree(REPO / 'scripts' / 'release', self.root / 'scripts' / 'release')
        (self.root / 'VERSION').write_text('9.9.9\n')
        shutil.copy(REPO / 'pyproject.toml', self.root / 'pyproject.toml')
        (self.root / '.gitignore').write_text('__pycache__/\n')
        (self.root / 'secrets').mkdir()
        (self.root / 'scripts' / 'native_parity').mkdir()
        (self.root / 'scripts' / 'native_parity' / 'run_real.py').write_text('')
        (self.root / 'scripts' / 'validation').mkdir()
        (self.root / 'scripts' / 'validation' / 'ch2_gate.sh').write_text('')
        (self.root / 'data' / 'samples' / 'coco_va').mkdir(parents=True)
        git = ['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t']
        subprocess.run([*git[:3], 'init', '-q', str(self.root)], check=True)
        subprocess.run([*git, 'add', '-A'], check=True)
        subprocess.run(
            [*git, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'sandbox'], check=True
        )

    def _stubs(self) -> None:
        make_executable(self.bin / 'docker', FAKE_DOCKER)
        make_executable(self.bin / 'ss', FAKE_SS)
        make_executable(self.bin / 'taskset', FAKE_TASKSET)
        for name in ('trivy', 'cargo'):
            make_executable(self.bin / name, FAKE_NOOP)
        make_executable(self.bin / 'nvidia-smi', FAKE_NVIDIA_SMI)
        make_executable(self.bin / 'fakepy', FAKE_PY.replace('__PYTHON__', sys.executable))

    def env(self, **extra: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(('OP_', 'ROUND_', 'FAKE_'))}
        env.update(
            PATH=f'{self.bin}:{os.environ["PATH"]}',
            ROUND_PY=str(self.bin / 'fakepy'),
            ROUND_CARGO_ROOT=str(self.root.parent / 'cargo'),
            ROUND_MIN_FREE_GB='0',
            ROUND_MIN_FREE_ROOT_GB='0',
            FAKE_LOG=str(self.log),
            FAKE_STARTED=str(self.started),
        )
        env.update(extra)
        return env

    def command(self, *args: str, inputs: bool = True) -> list[str]:
        base = ['bash', str(self.root / 'scripts' / 'test' / 'round.sh'), '--out', str(self.out)]
        if inputs:
            base += ['--inputs', str(self.inputs)]
        return [*base, *args]

    def run(self, *args: str, timeout: int = 180, **extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(*args),
            env=self.env(**extra),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )

    def calls(self) -> str:
        return self.log.read_text()


@pytest.fixture
def rnd(tmp_path: Path) -> Round:
    return Round(tmp_path)


def status_codes(out: Path) -> dict[str, str]:
    rows = [line.split('\t') for line in (out / 'status.tsv').read_text().splitlines()]
    return {r[0]: r[1] for r in rows}


# -- a real round of one tier ----------------------------------------------------------------------------------


def test_a_round_of_one_green_tier_passes(rnd: Round) -> None:
    done = rnd.run('--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert status_codes(rnd.out)['py-image'] == '0'
    assert 'PASS' in (rnd.out / 'verdict.txt').read_text()


def test_a_failing_step_makes_the_round_red(rnd: Round) -> None:
    done = rnd.run('--only', 'py-image', FAKE_MODE='fail')
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'FAILED tests.test_x::test_a' in (rnd.out / 'verdict.txt').read_text()


def test_a_runner_that_exits_non_zero_over_a_green_report_is_red(rnd: Round) -> None:
    """A pytest internal error after the report is written, a teardown error: the exit code disagrees with the report."""
    done = rnd.run('--only', 'py-image', FAKE_MODE='rc1')
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'exited 1 but its report shows no failure' in (rnd.out / 'verdict.txt').read_text()


def test_a_tier_killed_before_it_writes_its_report_does_not_pass_on_the_old_one(rnd: Round) -> None:
    """A re-run into the same --out: the earlier green JUnit and ids must not survive a run that wrote none."""
    first = rnd.run('--only', 'py-image')
    assert first.returncode == 0, first.stdout + first.stderr
    assert (rnd.out / 'py-image.xml').is_file()
    second = rnd.run('--only', 'py-image', FAKE_MODE='nojunit')
    assert second.returncode != 0, second.stdout + second.stderr
    assert not (rnd.out / 'py-image.xml').exists()
    assert 'NOT RUN' in (rnd.out / 'verdict.txt').read_text()


def test_a_tier_that_cannot_start_leaves_no_old_report_either(rnd: Round) -> None:
    assert rnd.run('--only', 'py-image').returncode == 0
    (rnd.out / '.built' / 'images').unlink()
    done = rnd.run('--only', 'py-image')
    assert done.returncode == 4, done.stdout + done.stderr
    assert not (rnd.out / 'py-image.xml').exists()
    assert not (rnd.out / 'ids_py-image.txt').exists()


def test_every_step_the_round_ran_is_in_the_tier_log_with_its_exit_code(rnd: Round) -> None:
    rnd.run('--only', 'py-image')
    log = (rnd.out / 'py-image.log').read_text()
    assert '== collect-ids rc=0' in log
    assert '== pytest rc=0' in log
    assert log.rstrip().endswith('rc=0')


# -- the exit trap ------------------------------------------------------------------------------------------------


def test_an_interrupt_stops_the_step_and_takes_the_stack_down(rnd: Round) -> None:
    proc = subprocess.Popen(
        rnd.command('--only', 'py-live'),
        env=rnd.env(FAKE_MODE='sleep'),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        while not rnd.started.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, 'the test step never started'
            time.sleep(0.5)
        step_pid = int(rnd.started.read_text())
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143
    calls = rnd.calls()
    assert 'docker compose -p op-r3-live' in calls
    assert 'down -v --remove-orphans' in calls
    with pytest.raises(ProcessLookupError):
        os.kill(step_pid, 0)
    assert not list((rnd.out / '.down').glob('*.sh')), 'a recipe that ran is dropped'


# a step whose own child is slow to stop: it ignores the signal and finishes later, as an installer's compose call can
SLOW_TO_STOP = r"""
eval "$(declare -f track_cpu_a | sed '1s/^track_cpu_a /_real_cpu_a /')"
track_cpu_a() {
    if [[ $DRY == 1 ]]; then
        _real_cpu_a
        return 0
    fi
    CUR_TIER=node-cpu-a
    register_down op-r3-slow "echo teardown >> $FAKE_NODE_LOG"
    stepn slow 600 bash -c "(trap '' TERM; echo started >> $FAKE_NODE_LOG; sleep 6; echo stopped >> $FAKE_NODE_LOG) & wait"
}
"""


def test_an_interrupt_waits_for_the_step_processes_before_it_takes_anything_down(
    rnd: Round,
) -> None:
    log = fake_nodes(rnd, extra=SLOW_TO_STOP)
    proc = subprocess.Popen(
        rnd.command('--only', 'py-offline'),
        env=rnd.env(FAKE_NODE_LOG=str(log)),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 100
        while not (log.is_file() and 'started' in log.read_text()):
            assert proc.poll() is None
            assert time.monotonic() < deadline, 'the slow step never started'
            time.sleep(0.2)
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=100)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143
    assert log.read_text().split() == ['started', 'stopped', 'teardown']


def test_a_resumed_round_leaves_a_process_that_took_an_old_step_pid_alone(rnd: Round) -> None:
    """A round killed hard leaves its pid files behind; a later process may hold the same number."""
    stranger = subprocess.Popen(['sleep', '120'])
    try:
        (rnd.out / '.pids').mkdir()
        (rnd.out / '.pids' / '12345').write_text(f'{stranger.pid}\n')
        done = rnd.run('--only', 'py-image')
        assert done.returncode == 0, done.stdout + done.stderr
        assert stranger.poll() is None, 'the round stopped a process that is not its own'
    finally:
        stranger.kill()
        stranger.wait()


def test_a_step_is_stopped_only_when_its_pid_still_has_its_start_time(tmp_path: Path) -> None:
    script = r"""
ROOT=$PWD
source scripts/test/lib/round_core.sh
mkdir -p "$OUT/.pids"
setsid sleep 60 &
mine=$!
sleep 60 &
other=$!
sleep 60 &
old=$!
sleep 0.5
printf '%s %s\n' "$mine" "$(start_of "$mine")" > "$OUT/.pids/1"
printf '%s 1\n' "$other" > "$OUT/.pids/2"
printf '%s\n' "$old" > "$OUT/.pids/3"
kill_tracks
kill -0 "$mine" 2> /dev/null && echo mine-alive
kill -0 "$other" 2> /dev/null && echo other-alive
kill -0 "$old" 2> /dev/null && echo old-alive
kill "$mine" "$other" "$old" 2> /dev/null
true
"""
    done = subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, 'OUT': str(tmp_path)},
        cwd=REPO,
    )
    assert done.stdout.split() == ['other-alive', 'old-alive'], done.stderr


def test_the_owner_key_of_a_stack_is_made_before_its_tiers_and_kept_private(rnd: Round) -> None:
    rnd.run('--only', 'py-live', FAKE_MODE='fail')
    key = rnd.out / 'keys' / 'op-r3-live' / 'owner.key'
    assert key.is_file()
    assert 'round_owner_key.py' in rnd.calls()
    assert (rnd.out / 'keys').stat().st_mode & 0o077 == 0
    assert 'op_abcdefgh_' not in (rnd.out / 'py-live.log').read_text()


# -- the preflight ---------------------------------------------------------------------------------------------------


def test_the_preflight_alone_passes_on_a_good_setup(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'preflight: ok' in done.stdout


VETH_RULE = 'scripts/test/host/99-openprocessor-veth-no-ipv6.rules'


def test_the_preflight_refuses_a_browser_tier_without_the_veth_rule(
    rnd: Round, tmp_path: Path
) -> None:
    rules = tmp_path / 'rules.d'
    rules.mkdir()
    done = rnd.run('--preflight', '--only', 'fe-live', ROUND_UDEV_RULES_DIR=str(rules))
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'udev rule' in done.stderr
    assert 'sudo install -m 0644 ' + VETH_RULE in done.stderr


def test_the_preflight_refuses_a_veth_rule_that_differs_from_the_repo_file(
    rnd: Round, tmp_path: Path
) -> None:
    rules = tmp_path / 'rules.d'
    rules.mkdir()
    (rules / Path(VETH_RULE).name).write_text('# stale\n')
    done = rnd.run('--preflight', '--only', 'fe-passkeys', ROUND_UDEV_RULES_DIR=str(rules))
    assert done.returncode == 3
    assert 'udev rule' in done.stderr


def test_the_preflight_accepts_a_browser_tier_with_the_veth_rule_installed(
    rnd: Round, tmp_path: Path
) -> None:
    rules = tmp_path / 'rules.d'
    rules.mkdir()
    shutil.copy(REPO / VETH_RULE, rules)
    done = rnd.run('--preflight', '--only', 'fe-live', ROUND_UDEV_RULES_DIR=str(rules))
    assert 'udev rule' not in done.stderr, done.stderr


def test_the_preflight_does_not_ask_for_the_veth_rule_without_a_browser_tier(
    rnd: Round, tmp_path: Path
) -> None:
    rules = tmp_path / 'rules.d'
    rules.mkdir()
    done = rnd.run('--preflight', '--only', 'py-image', ROUND_UDEV_RULES_DIR=str(rules))
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_preflight_names_a_missing_inputs_file(rnd: Round) -> None:
    rnd.inputs.unlink()
    done = rnd.run('--preflight', '--only', 'py-image')
    assert done.returncode == 3
    assert 'inputs file' in done.stderr


def test_the_preflight_refuses_an_owner_key_in_the_inputs(rnd: Round) -> None:
    rnd.inputs.write_text('OP_API_KEY=whatever\n')
    done = rnd.run('--preflight', '--only', 'py-image')
    assert done.returncode == 3
    assert 'OP_API_KEY' in done.stderr
    assert 'whatever' not in done.stderr


def test_db_scale_needs_no_input_the_round_starts_its_own_database(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'db-scale')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'OP_R3_SCALE_DATABASE_URL' not in done.stderr
    assert 'SCALE_PG_PORT=14790' in (rnd.out / '.bases').read_text()


def test_the_database_port_of_db_scale_is_chosen_among_free_ones_and_kept(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'db-scale', FAKE_BUSY_PORTS='14790 14791')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'SCALE_PG_PORT=14792' in (rnd.out / '.bases').read_text()


def test_the_preflight_fails_when_no_database_port_is_free(rnd: Round) -> None:
    busy = ' '.join(str(p) for p in range(14790, 14800))
    done = rnd.run('--preflight', '--only', 'db-scale', FAKE_BUSY_PORTS=busy)
    assert done.returncode == 3
    assert 'db-scale' in done.stderr


def test_a_database_port_chosen_beside_the_install_blocks_keeps_both(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'db-scale,acceptance')
    assert done.returncode == 0, done.stdout + done.stderr
    bases = (rnd.out / '.bases').read_text()
    assert 'INST_BASE=4700' in bases
    assert 'SCALE_PG_PORT=14790' in bases


def test_the_preflight_stops_on_a_scale_database_the_round_did_not_start(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'db-scale', FAKE_PROJECTS='op-r3-scale')
    assert done.returncode == 3
    assert 'op-r3-scale' in done.stderr


def test_the_preflight_finds_a_card_with_the_query_form(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'native-parity-real')
    assert 'GPU 0 is not there' not in done.stderr, done.stderr


def test_a_gpu_need_is_met_by_a_card_the_query_form_finds(rnd: Round) -> None:
    (rnd.out / '.built' / 'archive-gpu').write_text('')
    done = rnd.run('--only', 'native-parity-real')
    assert done.returncode != 3, done.stdout + done.stderr


def test_the_gpu_need_of_a_device_tier_is_the_device_card(rnd: Round) -> None:
    """Card 0 holds other work on the host: neither the preflight nor the tier may ask for it."""
    only_card_2 = '#!/bin/bash\n[[ $1 == -i && $2 == 2 ]] && echo 2 && exit 0\n[[ $1 == -i ]] && exit 6\nexit 0\n'
    make_executable(rnd.bin / 'nvidia-smi', only_card_2)
    (rnd.out / '.built' / 'archive-gpu').write_text('')
    done = rnd.run('--only', 'native-parity-real', OP_ROUND_DEVICE_CARD='2')
    assert done.returncode != 3, done.stdout + done.stderr
    assert 'run_real.py --gpu 2 ' in (rnd.out / 'native-parity-real.log').read_text().replace(
        '\\', ''
    )
    assert 'NOT RUN' not in (rnd.out / 'native-parity-real.log').read_text(), (
        done.stdout + done.stderr
    )


def test_the_preflight_checks_each_part_of_a_colon_list_and_skips_expansions(
    rnd: Round, tmp_path: Path
) -> None:
    record = tmp_path / 'record.json'
    record.write_text('{}')
    rnd.inputs.write_text(
        f'OP_TEST_ICC_CORPUS={tmp_path}:{record}\n'
        f'LD_LIBRARY_PATH={tmp_path}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n'
    )
    done = rnd.run('--preflight', '--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_preflight_names_the_missing_part_of_a_colon_list(rnd: Round, tmp_path: Path) -> None:
    rnd.inputs.write_text(f'OP_TEST_ICC_CORPUS={tmp_path}:{tmp_path}/gone.json\n')
    done = rnd.run('--preflight', '--only', 'py-image')
    assert done.returncode == 3
    assert f'{tmp_path}/gone.json, which does not exist' in done.stderr


def test_the_preflight_wants_the_disk_free(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'py-image', ROUND_MIN_FREE_GB='99999999')
    assert done.returncode == 3
    assert 'GB free' in done.stderr


def test_the_preflight_names_who_holds_a_port_of_a_stack(rnd: Round) -> None:
    done = rnd.run(
        '--preflight',
        '--only',
        'py-live',
        FAKE_BUSY_PORTS='14761',
        FAKE_DOCKER_PS='op-r1-cmp 127.0.0.1:14761->8000/tcp',
    )
    assert done.returncode == 3
    assert 'port 14761' in done.stderr
    assert 'op-r1-cmp' in done.stderr


def test_the_install_blocks_are_chosen_among_free_ones_and_kept(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'acceptance', FAKE_BUSY_PORTS='4703 4913')
    assert done.returncode == 0, done.stdout + done.stderr
    bases = (rnd.out / '.bases').read_text()
    assert 'INST_BASE=5100' in bases, 'a block with a busy port is skipped, whole'
    assert 'V070_BASE=5300' in bases


def test_the_preflight_stops_on_a_container_of_a_project_the_round_did_not_start(
    rnd: Round,
) -> None:
    done = rnd.run('--preflight', '--only', 'py-image', FAKE_PROJECTS='op-r3-inst')
    assert done.returncode == 3
    assert 'op-r3-inst' in done.stderr


def test_a_real_round_stops_at_the_preflight_before_any_step(rnd: Round) -> None:
    rnd.inputs.unlink()
    done = rnd.run('--only', 'py-image')
    assert done.returncode == 3
    assert not (rnd.out / 'py-image.log').exists()


# -- the scheduler with fake nodes of known lengths (plan 32 section 5.4 item 1) ---------------------------------------

# Appended to the sandbox's last-sourced library: every node of the selection does nothing but record its start and end.
FAKE_NODES = r"""
fake_node() {
    CUR_TIER="node-$1"
    printf '%s start %s\n' "$1" "$EPOCHREALTIME" >> "$FAKE_NODE_LOG"
    stepn sleep 600 sleep "$2"
    printf '%s end %s\n' "$1" "$EPOCHREALTIME" >> "$FAKE_NODE_LOG"
}
# fake FUNCTION NODE SECONDS: the plan (dry) keeps the real function, a real run sleeps
fake() {
    eval "$(declare -f "$1" | sed "1s/^$1 /_real_$1 /")"
    eval "$1() { if [[ \$DRY == 1 ]]; then _real_$1; else fake_node $2 $3; fi; }"
}
preflight() { echo 'preflight: ok'; }
"""


def fake_nodes(rnd: Round, *fakes: str, extra: str = '') -> Path:
    """Replace node functions of the sandbox (`fake fn node seconds` lines) and commit; returns the nodes' log."""
    lib = rnd.root / 'scripts' / 'test' / 'lib' / 'round_preflight.sh'
    lib.write_text(lib.read_text() + FAKE_NODES + ''.join(f'fake {f}\n' for f in fakes) + extra)
    git = ['git', '-C', str(rnd.root), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run([*git, '-c', 'commit.gpgsign=false', 'commit', '-qam', 'fakes'], check=True)
    (rnd.out / '.built' / 'images').unlink()
    return rnd.root.parent / 'nodes.log'


def node_times(log: Path) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    for line in log.read_text().splitlines():
        node, event, at = line.split()
        found.setdefault(node, {})[event] = float(at)
    return found


NODE_FAKES = (
    'build_images images 3',
    'build_test_images test-images 1',
    'build_engines_1 engines-1 1',
    'build_archive_cpu archive-cpu 1',
    'build_archive_native_bin archive-native-bin 2',
    'track_cpu_a cpu-a 1',
    'track_cpu_c cpu-c 2',
    'track_cpu_d cpu-d 1',
    'track_stack_gpu stack-gpu 1',
    'track_stack_live stack-live 1',
)
NODE_TIERS = 'py-offline,rust-host,py-native,fe-unit,py-gpu,py-live'


def test_each_node_starts_when_its_waits_have_ended_and_no_later_phase_holds_it(rnd: Round) -> None:
    log = fake_nodes(rnd, *NODE_FAKES)
    done = rnd.run('--only', NODE_TIERS, FAKE_NODE_LOG=str(rnd.root.parent / 'nodes.log'))
    assert log.is_file(), done.stdout + done.stderr
    times = node_times(log)
    waits = {
        'images': [],
        'test-images': ['images'],
        'engines-1': ['images'],
        'archive-cpu': [],
        'archive-native-bin': [],
        'cpu-a': [],
        'cpu-c': ['archive-cpu', 'archive-native-bin'],
        'cpu-d': [],
        'stack-gpu': ['images', 'test-images', 'engines-1', 'archive-cpu', 'cpu-a'],
        'stack-live': ['images', 'test-images', 'archive-cpu', 'cpu-c', 'cpu-d'],
    }
    assert sorted(times) == sorted(waits), done.stdout + done.stderr
    for node, needed in waits.items():
        for other in needed:
            assert times[node]['start'] >= times[other]['end'], (node, other)
    # no barrier: a CPU track and an archive run while the images are still building
    assert times['cpu-a']['start'] < times['images']['end']
    assert times['archive-cpu']['start'] < times['images']['end']


def test_the_output_of_a_finished_round_closes_with_it(rnd: Round) -> None:
    """The load sampler sleeps between samples; its sleep must not hold the pipe of whoever reads the round."""
    proc = subprocess.Popen(
        rnd.command('--only', 'py-image'),
        env=rnd.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.wait(timeout=110) == 0
        assert (rnd.out / 'load.tsv').is_file(), 'the sampler ran'
        proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()


# what round_build.sh declares once the scan is an item of its own, with a scan that finds something
FAILING_SCAN = r"""BUILD_ITEMS=(images scan test-images)
needed_items() { printf '%s\n' "${BUILD_ITEMS[@]}"; }
scan_reopen() { echo "reopen $EPOCHREALTIME" >> "$FAKE_NODE_LOG.scan"; }
build_scan() {
    sleep 2
    rm -f "$OUT/.built/images"
    TIER_RC=1
}
"""


def test_nothing_that_runs_the_images_starts_beside_a_scan_that_fails(rnd: Round) -> None:
    log = fake_nodes(
        rnd, 'build_images images 0', 'build_test_images test-images 0', extra=FAILING_SCAN
    )
    done = rnd.run('--only', 'py-live,fe-unit', FAKE_NODE_LOG=str(log))
    codes = status_codes(rnd.out)
    assert codes['py-live'] == '4', done.stdout + done.stderr
    assert 'the node scan failed' in (rnd.out / 'py-live.log').read_text()
    assert codes['stack-live-up'] == '4'
    assert 'docker compose -p op-r3-live up' not in rnd.calls()
    assert 'fe-unit' in codes, 'a node that does not run the images still runs'
    assert Path(f'{log}.scan').read_text().startswith('reopen '), 'R1 opens a finished scan again'
    assert done.returncode != 0


def test_a_later_phase_knows_that_an_earlier_one_did_not_build_what_it_needs(rnd: Round) -> None:
    """`--phase 2` on an --out whose scan failed: the node table alone has no record of that run."""
    log = fake_nodes(rnd, extra=FAILING_SCAN)
    (rnd.out / '.built' / 'images').write_text('')
    (rnd.out / '.built' / 'test-images').write_text('')
    done = rnd.run('--only', 'py-live', '--phase', '2', FAKE_NODE_LOG=str(log))
    assert status_codes(rnd.out)['py-live'] == '4', done.stdout + done.stderr
    assert 'scan is not built' in (rnd.out / 'py-live.log').read_text()
    assert 'docker compose -p op-r3-live up' not in rnd.calls()


# the live track of the GPU stack leaves its stack up: the recipe that takes it down stays
STACK_STAYS_UP = r"""
BUILD_ITEMS=(images test-images engines-1 archive-cpu)
needed_items() { printf '%s\n' "${BUILD_ITEMS[@]}"; }
for fn in track_stack_gpu track_bundle build_images build_test_images build_engines_1 build_archive_cpu; do
    eval "$(declare -f "$fn" | sed "1s/^$fn /_real_$fn /")"
done
build_images() { if [[ $DRY == 1 ]]; then _real_build_images; fi; }
build_test_images() { if [[ $DRY == 1 ]]; then _real_build_test_images; fi; }
build_engines_1() { if [[ $DRY == 1 ]]; then _real_build_engines_1; fi; }
build_archive_cpu() { if [[ $DRY == 1 ]]; then _real_build_archive_cpu; fi; }
track_bundle() { if [[ $DRY == 1 ]]; then _real_track_bundle; fi; }
track_stack_gpu() { if [[ $DRY == 1 ]]; then _real_track_stack_gpu; else register_down op-r3-gpu false; fi; }
"""


def test_a_card_is_not_handed_on_while_the_stack_on_it_could_not_be_taken_down(rnd: Round) -> None:
    log = fake_nodes(rnd, extra=STACK_STAYS_UP)
    done = rnd.run('--only', 'py-gpu,acceptance-small', FAKE_NODE_LOG=str(log))
    codes = status_codes(rnd.out)
    assert codes['installs-small-up'] == '4', 'no install on the card the stack still holds'
    assert codes['acceptance-small'] == '4', done.stdout + done.stderr
    assert 'op-r3-gpu' in (rnd.out / 'acceptance-small.log').read_text()
    assert done.returncode != 0


def test_a_failed_need_leaves_the_tiers_behind_it_not_run_with_the_reason(rnd: Round) -> None:
    fake_nodes(rnd, 'build_test_images test-images 0', extra='build_images() { TIER_RC=1; }\n')
    done = rnd.run('--only', 'py-live,fe-unit', FAKE_NODE_LOG=str(rnd.root.parent / 'nodes.log'))
    codes = status_codes(rnd.out)
    assert codes['build-images'] == '0' or codes['build-images'] == '1', done.stdout
    assert codes['py-live'] == '4', done.stdout + done.stderr
    assert 'the node test-images failed' in (rnd.out / 'py-live.log').read_text() or (
        'the node images failed' in (rnd.out / 'py-live.log').read_text()
    )
    assert codes['stack-live-up'] == '4'
    assert 'docker compose -p op-r3-live up' not in rnd.calls()
    assert 'fe-unit' in codes, 'a node that does not wait for the images still runs'
    assert done.returncode != 0


def test_an_interrupt_stops_every_node_that_is_running(rnd: Round) -> None:
    log = fake_nodes(rnd, 'track_cpu_a cpu-a 300', 'track_cpu_d cpu-d 300')
    proc = subprocess.Popen(
        rnd.command('--only', 'py-offline,fe-unit'),
        env=rnd.env(FAKE_NODE_LOG=str(log)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        while not (log.is_file() and len(log.read_text().splitlines()) == 2):
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, 'the two nodes never ran together'
            time.sleep(0.5)
        steps = [int(p.read_text().split()[0]) for p in (rnd.out / '.pids').iterdir()]
        assert len(steps) == 2
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143
    for pid in steps:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
