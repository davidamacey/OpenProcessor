"""The s6-overlay members of the combined ``api`` container (``docker/app/``), checked as files.

Plan: docs/design/v080_rust/07_deployment_layouts_plan.md sections 3.1 to 3.3. Docs read:
https://github.com/just-containers/s6-overlay/blob/v3.2.3.2/README.md (service layout, ``with-contenv``,
``user-bundles.d``), https://skarnet.org/software/s6-rc/s6-rc-compile.html (``type``, ``up``,
``dependencies.d``, ``timeout-up``, ``timeout-down``, ``notification-fd``, ``contents.d``),
https://skarnet.org/software/s6/servicedir.html (``run``, ``finish``, ``timeout-kill``). The built image
is booted by wave row E0; these tests hold what a file can prove: names, scripts, timeouts, order.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.config.queue import TaskQueues
from src.config.retired_env import EX_CONFIG


REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / 'docker' / 'app'
RC = APP / 's6-rc.d'
LIB = APP / 'lib'

SHEBANG = '#!/command/with-contenv sh'

# Section 3.1 of the plan: member -> (timeout-kill ms, timeout-down ms, dependencies).
LONGRUNS = {
    'front': (35000, 40000, {'settings-check'}),
    'api-py': (35000, 40000, {'settings-check'}),
    'worker': (210000, 215000, {'front', 'api-py'}),
    'worker-fast': (60000, 65000, {'front', 'api-py'}),
    'beat': (10000, 15000, {'settings-check'}),
    'curation-detection': (60000, 65000, {'front', 'api-py'}),
    'curation-vlm': (60000, 65000, {'front', 'api-py'}),
}
ONESHOTS = ('settings-check',)
MEMBERS = {*LONGRUNS, *ONESHOTS}
READINESS = ('front', 'api-py')
TIER_MEMBERS = ('curation-detection', 'curation-vlm')
FINISH_GRACE_MS = 5000


def _text(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def _script_files() -> list[Path]:
    """Every script the image runs: run, finish and check files, the oneshot's command, the library."""
    return sorted(
        [
            *RC.glob('*/run'),
            *RC.glob('*/finish'),
            *RC.glob('*/data/check'),
            LIB / 'settings-check',
            LIB / 'member.sh',
        ]
    )


def _code_lines(path: Path) -> list[str]:
    return [
        ln.strip()
        for ln in _text(path).splitlines()
        if ln.strip() and not ln.lstrip().startswith('#')
    ]


def test_the_source_folder_holds_exactly_the_members_and_no_user_bundle() -> None:
    assert {p.name for p in RC.iterdir()} == MEMBERS
    # defining `user` under s6-rc.d is deprecated: rc.init warns (README, user-bundles.d)
    assert not (RC / 'user').exists()


def test_the_user_bundle_lists_exactly_the_members() -> None:
    contents = APP / 'user-bundles.d' / 'user' / 'contents.d'
    assert {p.name for p in contents.iterdir()} == MEMBERS
    assert all(_text(p) == '' for p in contents.iterdir())
    assert {p.name for p in (APP / 'user-bundles.d').iterdir()} == {'user'}


@pytest.mark.parametrize('member', sorted(LONGRUNS))
def test_a_longrun_has_its_type_run_and_finish_scripts(member: str) -> None:
    folder = RC / member
    assert _text(folder / 'type') == 'longrun\n'
    for name in ('run', 'finish'):
        script = folder / name
        assert _text(script).splitlines()[0] == SHEBANG, f'{member}/{name}'
        assert script.stat().st_mode & 0o111, f'{member}/{name} is not executable'


def test_the_oneshot_names_a_script_that_reads_the_container_environment() -> None:
    folder = RC / 'settings-check'
    assert _text(folder / 'type') == 'oneshot\n'
    command = _text(folder / 'up').strip()
    assert command == '/etc/s6-overlay/lib/settings-check'
    script = LIB / 'settings-check'
    assert _text(script).splitlines()[0] == SHEBANG
    assert script.stat().st_mode & 0o111
    assert _text(folder / 'timeout-down') == '20000\n'


@pytest.mark.parametrize('member', sorted(LONGRUNS))
def test_the_stop_clock_of_a_member(member: str) -> None:
    kill, down, _ = LONGRUNS[member]
    assert _text(RC / member / 'timeout-kill') == f'{kill}\n'
    assert _text(RC / member / 'timeout-down') == f'{down}\n'
    # timeout-down is the longest s6-rc waits for the stop: the kill clock plus what a finish script may take
    assert down >= kill + FINISH_GRACE_MS


@pytest.mark.parametrize('member', sorted(LONGRUNS))
def test_a_member_depends_on_what_it_needs(member: str) -> None:
    deps = {p.name for p in (RC / member / 'dependencies.d').iterdir()}
    assert deps == LONGRUNS[member][2]


def test_the_workers_start_after_the_front_and_uvicorn_answer() -> None:
    for member in ('worker', 'worker-fast', *TIER_MEMBERS):
        assert {p.name for p in (RC / member / 'dependencies.d').iterdir()} == set(READINESS)
    for member in READINESS:
        assert _text(RC / member / 'notification-fd') == '3\n'
        assert _text(RC / member / 'timeout-up') == '180000\n'
        check = RC / member / 'data' / 'check'
        assert _text(check).splitlines()[0] == SHEBANG
        assert check.stat().st_mode & 0o111
        run = ' '.join(_code_lines(RC / member / 'run'))
        assert '/command/s6-notifyoncheck' in run


def test_only_the_two_that_declare_readiness_carry_the_readiness_files() -> None:
    for member in set(LONGRUNS) - set(READINESS):
        folder = RC / member
        assert not (folder / 'notification-fd').exists(), member
        assert not (folder / 'timeout-up').exists(), member
        assert not (folder / 'data').exists(), member


def test_the_readiness_checks_ask_what_the_split_layout_asks() -> None:
    assert _code_lines(RC / 'front' / 'data' / 'check') == [
        'exec op-server health --path / --timeout-s 9'
    ]
    assert _code_lines(RC / 'api-py' / 'data' / 'check') == [
        'exec curl -fsS -o /dev/null --max-time 9 http://127.0.0.1:4613/live'
    ]


@pytest.mark.parametrize('path', _script_files(), ids=lambda p: str(p.relative_to(APP)))
def test_every_script_is_valid_posix_sh(path: Path) -> None:
    done = subprocess.run(
        ['sh', '-n', str(path)], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize('path', _script_files(), ids=lambda p: str(p.relative_to(APP)))
def test_every_s6_program_is_called_by_its_absolute_command_path(path: Path) -> None:
    # /command is not on the image's PATH (plan section 3.2): a bare s6-svc would not be found.
    bare = [
        word
        for line in _code_lines(path)
        for word in re.split(r'[\s;|&()]+', line)
        if re.fullmatch(r's6-[a-z-]+', word)
    ]
    assert bare == [], f'{path.name}: {bare}'


def test_the_run_scripts_do_not_hold_the_s6_tools_by_a_symlink_path() -> None:
    for path in _script_files():
        assert '/usr/bin/s6-' not in _text(path), path


@pytest.mark.parametrize('member', sorted(LONGRUNS))
def test_a_member_names_itself_in_its_log_lines(member: str) -> None:
    run = _text(RC / member / 'run')
    assert re.search(rf'^OP_LOG_SOURCE={re.escape(member)}$', run, re.M), member
    assert re.search(r'^export .*\bOP_LOG_SOURCE\b', run, re.M), member


def test_the_run_and_finish_scripts_of_a_member_share_the_back_off_record() -> None:
    for member in LONGRUNS:
        assert f'member_finish {member} "$1"' in _text(RC / member / 'finish'), member
        run = _text(RC / member / 'run')
        assert f'member_backoff_wait {member}' in run, member


def _metrics_ports() -> dict[str, str]:
    ports: dict[str, str] = {}
    for member in LONGRUNS:
        for match in re.finditer(
            r'^(OP_WORKER_METRICS_PORT|OP_REGION_WORKER_METRICS_PORT|OP_VLM_WORKER_METRICS_PORT)=(\d+)$',
            _text(RC / member / 'run'),
            re.M,
        ):
            ports[member] = match.group(2)
    return ports


def test_the_metrics_ports_of_the_members_are_unique() -> None:
    ports = _metrics_ports()
    assert set(ports) == {'worker', 'worker-fast', *TIER_MEMBERS}
    assert sorted(ports.values()) == ['4609', '4610', '9808', '9809']
    assert len(set(ports.values())) == len(ports)
    # the ports Python's own defaults give the stream workers (scripts/curation/...)
    assert ports['curation-detection'] == '4609'
    assert ports['curation-vlm'] == '4610'


def _queues(member: str) -> list[str]:
    run = _text(RC / member / 'run')
    base = re.search(r'^queues=(\S+)$', run, re.M)
    if base is None:
        match = re.search(r'-Q (\S+)', run)
        assert match, member
        return match.group(1).split(',')
    queues = base.group(1).split(',')
    extra = re.search(r'^\s+queues=\$queues,(\S+)$', run, re.M)
    assert extra, member
    return [*queues, *extra.group(1).split(',')]


def test_the_celery_members_read_each_queue_once_and_leave_backup_to_its_own_container() -> None:
    bulk, fast = _queues('worker'), _queues('worker-fast')
    assert bulk == [
        'jobs',
        'library',
        'library_scan',
        'open_vocab',
        'media_analyse',
        'media_transcode',
        'cluster',
        'autolabel',
        'assist_loop',
    ]
    assert fast == ['interactive', 'periodic', 'media_remux']
    assert len(set(bulk + fast)) == len(bulk + fast)
    assert 'backup' not in bulk + fast
    assert set(bulk + fast) <= set(TaskQueues.ALL)


def test_the_curation_queues_of_the_bulk_worker_follow_the_tier_variable() -> None:
    run = _text(RC / 'worker' / 'run')
    assert 'if [ -n "${OP_HOME_CURATION:-}" ]; then' in run
    assert 'OP_HOME_CURATION_QUEUES' not in run


@pytest.mark.parametrize('member', TIER_MEMBERS)
def test_a_stream_worker_sleeps_when_its_tier_is_off_and_names_its_own_key(member: str) -> None:
    lines = _code_lines(RC / member / 'run')
    gate = lines.index('if [ -z "${OP_HOME_CURATION:-}" ]; then')
    assert lines[gate + 1] == 'exec /command/s6-pause'
    # the gate comes before the back-off and before any work
    assert gate < lines.index(f'member_backoff_wait {member}')
    key = {'curation-detection': 'detection-worker', 'curation-vlm': 'vlm-worker'}[member]
    assert f'OP_SERVICE_KEY_FILE=/run/secrets/op_service_keys/{key}' in lines


def test_the_oom_order_puts_the_workers_before_the_front_and_uvicorn() -> None:
    adjust = {
        member: (
            found.group(1)
            if (found := re.search(r'^member_oom_adjust (\d+)$', _text(RC / member / 'run'), re.M))
            else None
        )
        for member in LONGRUNS
    }
    assert adjust['front'] is None
    assert adjust['api-py'] is None
    assert adjust['worker'] == '500'
    for member in ('worker-fast', *TIER_MEMBERS):
        assert adjust[member] == '300'


def _celery_command(member: str) -> str:
    return ' '.join(_code_lines(RC / member / 'run')).replace('\\ ', ' ')


@pytest.mark.parametrize('member', ['worker', 'worker-fast'])
def test_a_celery_worker_keeps_the_options_the_merged_workers_had(member: str) -> None:
    """The command lines of the home layout's old `worker` and `worker-fast` services: one-task
    prefetch for long tasks, task events, a node name the health check asks for, and no embedded beat
    (the beat is its own member; https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html says
    `-B` is not for production)."""
    run = _text(RC / member / 'run')
    command = _celery_command(member)
    assert 'REMAP_SIGTERM=SIGQUIT' in run
    assert command.count('celery -A src.tasks.app worker') == 1
    assert '--prefetch-multiplier=1' in command
    assert re.search(r'--hostname \S+@%h -E$', command)
    assert f'--hostname {member}@%h' in command
    assert not re.search(r'(^|\s)(-B|--beat)(\s|$)', command)


def test_the_recycling_options_of_each_worker() -> None:
    bulk, fast = _celery_command('worker'), _celery_command('worker-fast')
    assert '--max-tasks-per-child=20' in bulk
    assert '--max-memory-per-child="${OP_HOME_MAX_MEMORY_PER_CHILD_KB:-1200000}"' in bulk
    assert '--concurrency="${OP_HOME_BULK_CONCURRENCY:-1}"' in bulk
    assert '--max-tasks-per-child=200' in fast
    assert '--concurrency="${OP_HOME_FAST_CONCURRENCY:-3}"' in fast
    assert '--max-memory-per-child' not in fast


def test_the_container_health_check_asks_the_node_names_the_workers_run_as() -> None:
    """`app_healthcheck.py --members` runs celery_pool_healthcheck.py with the member name, which that
    script completes to `<name>@<hostname>`: the node a member's `--hostname <member>@%h` creates."""
    spec = importlib.util.spec_from_file_location(
        'app_healthcheck_under_test', REPO_ROOT / 'scripts' / 'healthcheck' / 'app_healthcheck.py'
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    nodes = {
        re.search(r'--hostname (\S+)@%h', _celery_command(member)).group(1)  # type: ignore[union-attr]
        for member in module.CELERY_MEMBERS
    }
    assert nodes == set(module.CELERY_MEMBERS) == {'worker', 'worker-fast'}


def test_the_bulk_worker_keeps_the_thread_caps_of_the_autolabel_embedding_libraries() -> None:
    run = _text(RC / 'worker' / 'run')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert f'{name}=${{{name}:-4}}' in run


def test_the_beat_runs_alone_with_its_schedule_file_under_run() -> None:
    beat = _text(RC / 'beat' / 'run')
    assert 'celery -A src.tasks.app beat -s /run/beat/celerybeat-schedule' in beat
    assert 'worker' not in _celery_command('beat')


def test_the_front_overrides_what_differs_from_the_python_environment() -> None:
    run = _text(RC / 'front' / 'run')
    for line in (
        'OP_SOURCE_ROOT=/data/keys',
        'OP_API_LISTEN=0.0.0.0:8000',
        'OP_API_INTERNAL_LISTEN=0.0.0.0:8001',
        'OP_PY_API_URL=http://127.0.0.1:4613',
    ):
        assert line in run.splitlines()
    assert 'op-server api' in run


def test_uvicorn_keeps_its_flags_and_the_per_process_malloc_settings() -> None:
    run = ' '.join(_code_lines(RC / 'api-py' / 'run')).replace('\\', ' ')
    for flag in (
        '--host=0.0.0.0',
        '--port=4613',
        '--no-proxy-headers',
        '--timeout-graceful-shutdown=30',
        '--limit-max-requests=10000',
        '--limit-max-requests-jitter=1000',
        '--loop=uvloop',
        '--http=httptools',
    ):
        assert flag in run
    for setting in (
        'WEB_CONCURRENCY=${API_WORKERS:-8}',
        'MALLOC_TRIM_THRESHOLD_=134217728',
        'MALLOC_TOP_PAD_=67108864',
        'MALLOC_MMAP_THRESHOLD_=33554432',
    ):
        assert setting in run


def test_the_oneshot_runs_the_refusal_command_that_exits_78() -> None:
    assert _code_lines(LIB / 'settings-check') == [
        'cd /app || exit 1',
        'exec python -m src.config.retired_env',
    ]
    assert EX_CONFIG == 78


def test_nothing_in_the_image_rewrites_the_run_folder_the_base_gives() -> None:
    """s6-overlay's preinit needs `/var/run` to be a symlink to `/run`, and the slim Debian base has
    it; nothing in the root Dockerfile may replace either path (plan section 3.2; row E0 reads it)."""
    for line in _code_lines(REPO_ROOT / 'Dockerfile'):
        if line.startswith(('RUN ', 'COPY ', 'ADD ')):
            assert not re.search(r'/var/run\b', line), line
            assert not re.search(r'\s/run(/|\s|$)', line), line


def test_a_finish_script_never_halts_the_container() -> None:
    for member in LONGRUNS:
        assert 'halt' not in _text(RC / member / 'finish'), member
