"""acceptance_run.sh --layout / --upgrade-from / the video phase against a fake HTTP server, a fake
`docker` and a fake install CLI: the phases are registered, optional unless asked for, and only ever
address the run's own `-p <name>` compose project."""

from __future__ import annotations

import json
import re
import stat
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from tests.release.test_acceptance_run import KEY, SCRIPT, SLUG, _happy_routes, by_name, run


NAME = 'op-acc-test'
HOME_SERVICES = [
    'postgres', 'valkey', 'backup-verify-db', 'frame-engine', 'api', 'backup-worker',
    'cropwright', 'phone-upload',
]  # fmt: skip
SCALE_SERVICES = [
    'postgres', 'valkey', 'backup-verify-db', 'frame-engine', 'api', 'api-py', 'jobs-beat',
    'jobs-worker', 'interactive-worker', 'periodic-worker', 'backup-worker', 'open-vocab-worker',
    'library-worker', 'library-scan-worker', 'phone-ingest-worker', 'media-remux-worker',
    'media-transcode-worker', 'media-analyse-worker',
]  # fmt: skip
N = 3


def _exe(path: Path, body: str) -> None:
    path.write_text('#!/bin/bash\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _fake_docker(bindir: Path, state: Path) -> Path:
    """A docker that logs its argv and answers from files in `state` (services, pids, exit code)."""
    log = state / 'docker.log'
    _exe(
        bindir / 'docker',
        f"""S={state}
echo "$*" >> {log}
pidfile() {{ echo "$S/pid.$(basename "$1")"; }}
case "$1" in
  ps) cat "$S/services" ;;
  inspect)
    case "$3" in
      *working_dir*) cat "$S/workdir" ;;
      *config_files*) echo "$(cat "$S/workdir")/docker-compose.yml,$(cat "$S/workdir")/deploy/compose/docker-compose.home.yml" ;;
      *environment_file*) echo "$(cat "$S/workdir")/.install/managed.env,$(cat "$S/workdir")/.env" ;;
      *Health*) echo healthy ;;
      *ExitCode*) cat "$S/exitcode" 2>/dev/null || echo 0 ;;
      *StopTimeout*) echo 260 ;;
      *StartedAt*) cat "$S/started" ;;
    esac ;;
  compose)
    shift
    envs=()
    while [[ "$1" == -* ]]; do
      [[ "$1" == --env-file ]] && envs+=("$2")
      shift 2
    done
    case "$1" in
      ps) cat "$S/cid" ;;
      up)
        # the container's own settings check (docker/app/lib/settings-check) on what compose hands it
        if [[ ! -e "$S/no-settings-check" ]] && (( ${{#envs[@]}} )) && grep -qs '^{RETIRED}=' "${{envs[@]}}"; then
          echo 1 > $S/exitcode
          if [[ -e "$S/no-refusal-log" ]]; then : > $S/containerlog
          else
            echo "settings-check: retired env var(s) set: {RETIRED} was removed" > $S/containerlog
            # a container that keeps restarting: its log goes on long after the refusal line
            [[ -e "$S/long-log" ]] && seq 400000 >> $S/containerlog
          fi
        else echo 0 > $S/exitcode; : > $S/containerlog; fi
        echo cid-$RANDOM > $S/cid; date +%N > $S/started ;;
      stop) : ;;
      # as compose: a reader that leaves early stops the writer (SIGPIPE), and the exit status says so
      logs) if [[ -e "$S/containerlog" ]]; then exec cat "$S/containerlog"; fi ;;
      exec)
        shift 3
        case "$1" in
          /command/s6-svstat)
            if [[ "$3" == up ]]; then echo true; else cat "$(pidfile "$4")" 2>/dev/null || echo 100; fi ;;
          /command/s6-svc)
            f="$(pidfile "$3")"; n=$(cat "$S/kills" 2>/dev/null || echo 0); echo $((n+1)) > "$S/kills"
            cur=$(cat "$f" 2>/dev/null || echo 100)
            # as s6: a new pid at once, also while the run script waits out its back-off
            echo $((cur+1)) > "$f"
            if (( n >= 3 )) && [[ "$f" == *worker && ! -e "$S/no-backoff" ]]; then
              echo $(( $(date +%s) + 5 )) > "$S/serves-at"
              echo "worker: 4 exits in the last 60s, waiting 5s before the next start" >> "$S/containerlog"
            fi ;;
          cat)
            case "$2" in
              /proc/*/cmdline)
                if (( $(date +%s) < $(cat "$S/serves-at" 2>/dev/null || echo 0) )); then printf 'sh\\0./run\\0'
                else printf 'python\\0/usr/local/bin/celery\\0-A\\0'; fi ;;
              *) echo 0 ;;
            esac ;;
          getent) echo "10.0.0.2 STREAM api-py" ;;
        esac ;;
    esac ;;
esac
""",
    )
    return log


RETIRED = json.loads(
    (Path(__file__).resolve().parents[2] / 'contracts' / 'json' / 'retired_env.json').read_text()
)['retired'][0]['name']


def _fake_cli(inst: Path, state: Path) -> None:
    _exe(
        inst / 'openprocessor',
        f"""S={state}
echo "$*" >> {state}/cli.log
# as the real CLI (openprocessor main): a retired name in .env refuses every command but these, before any container
case "$1" in
  help | version | upgrade | repair) ;;
  *) if grep -q '^{RETIRED}=' {inst}/.env; then echo "[ERROR] {RETIRED} is now a secret file" >&2; exit 2; fi ;;
esac
case "$1" in
  restart)
    echo 0 > $S/exitcode; : > $S/containerlog
    echo cid-$RANDOM > $S/cid; date +%N > $S/started ;;
  reload) f=$S/pid.worker; echo $(( $(cat $f 2>/dev/null || echo 100) + 1 )) > $f ;;
esac
exit 0
""",
    )


@pytest.fixture
def stack(tmp_path):
    """A fake bin dir with docker and an install dir whose CLI and .env the phases drive."""
    bindir, state, inst = tmp_path / 'bin', tmp_path / 'state', tmp_path / 'inst'
    for d in (bindir, state, inst, inst / '.install'):
        d.mkdir()
    (state / 'cid').write_text('cid-first\n')
    (state / 'started').write_text('t0\n')
    (state / 'workdir').write_text(f'{inst}\n')
    (state / 'services').write_text('\n'.join(HOME_SERVICES) + '\n')
    (inst / '.env').write_text('OP_LAYOUT=home\nOP_FOOTPRINT=tiny\n')
    (inst / '.install' / 'state.json').write_text('{\n  "version": "v0.7.0"\n}\n')
    log = _fake_docker(bindir, state)
    _fake_cli(inst, state)
    return {'bin': bindir, 'state': state, 'inst': inst, 'log': log, 'tmp': tmp_path}


def _lib_routes(slug: str = f'{SLUG}-lay') -> dict:
    routes = _happy_routes()
    life = {'created': False, 'deleted': False, 'uploaded': False}
    p = f'/curation/projects/{slug}'
    base_create = cast('Any', routes[('POST', '/curation/projects')][1])

    def create(payload: str):
        if json.loads(payload)['slug'] == slug:
            life['created'] = True
            return 202, {'project': {'slug': slug, 'status': 'building'}, 'job_id': 'jl'}
        return base_create(payload)

    def get_lib(_payload: str):
        if not life['created'] or life['deleted']:
            return 404, {'detail': 'nf'}
        return 200, {'slug': slug, 'status': 'active'}

    def upload(_payload: str):
        life['uploaded'] = True
        return 200, {}

    def delete(_payload: str):
        life['deleted'] = True
        return 200, {}

    routes[('POST', '/curation/projects')] = (200, create)
    routes[('GET', p)] = (200, get_lib)
    routes[('DELETE', p)] = (200, delete)
    routes[('POST', f'{p}/ingest/upload')] = (200, upload)
    routes[('GET', f'{p}/ingest/status')] = (
        200,
        lambda _p: (200, {'total': N if life['uploaded'] else 0}),
    )
    return routes


@pytest.fixture
def images(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    for i in range(N):
        (d / f'p{i}.jpg').write_bytes(b'x')
    return d


def _run_layout(fake, stack, images, layout, routes=None, args=()):
    prefix = f'{stack["bin"]}:'
    return run(
        fake(routes or _lib_routes()), stack['tmp'], '--only', 'layout', '--layout', layout,
        '--project-name', NAME, '--install-dir', str(stack['inst']), '--images-dir', str(images),
        *args, path_prefix=prefix,
    )  # fmt: skip


def _docker_calls(stack) -> list[str]:
    return stack['log'].read_text().splitlines() if stack['log'].exists() else []


def test_list_has_the_new_phases() -> None:
    out = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert {'upgrade_layout', 'layout', 'video'} <= set(out)


def test_new_phases_skip_without_their_option(fake, tmp_path) -> None:
    _proc, data = run(fake(), tmp_path, '--skip', 'x') if False else (None, None)
    proc, data = run(fake(), tmp_path, '--only', 'health')
    assert proc.returncode == 0
    ph = by_name(data)
    for name in ('layout', 'upgrade_layout', 'video'):
        assert ph[name]['status'] == 'skip'
        assert ph[name]['required'] is False


@pytest.mark.parametrize(
    'args',
    [
        ['--layout', 'bogus'],
        ['--upgrade-from', '0.7'],
        ['--prepare-only'],
        ['--no-layout-supervision'],
        ['--layout', 'scale', '--no-layout-supervision'],
    ],
)
def test_bad_layout_options_are_usage_errors(fake, tmp_path, args) -> None:
    proc, _ = run(fake(), tmp_path, *args)
    assert proc.returncode == 2, proc.stderr


def _every_phase_but(keep: str) -> str:
    out = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    return ','.join(n for n in out if n != keep)


def test_layout_and_upgrade_phases_are_required_when_asked_for(fake, stack, tmp_path) -> None:
    prefix = f'{stack["bin"]}:'
    _proc, data = run(
        fake(), tmp_path, '--layout', 'scale', '--skip', _every_phase_but('layout'),
        '--project-name', NAME, '--install-dir', str(stack['inst']), '--phase-timeout', '5',
        path_prefix=prefix,
    )  # fmt: skip
    assert by_name(data)['layout']['required'] is True
    _proc, data = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--skip', _every_phase_but('upgrade_layout'),
        '--project-name', NAME, '--install-dir', str(stack['inst']), '--phase-timeout', '5',
        path_prefix=prefix,
    )  # fmt: skip
    assert by_name(data)['upgrade_layout']['required'] is True


def test_layout_home_passes_and_only_addresses_its_own_project(fake, stack, images) -> None:
    proc, data = _run_layout(fake, stack, images, 'home')
    assert data, (proc.stdout, proc.stderr)
    ph = by_name(data)['layout']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'], proc.stderr)
    calls = _docker_calls(stack)
    assert calls
    for c in calls:
        own_ps = c.startswith('ps ') and f'label=com.docker.compose.project={NAME}' in c
        assert c.startswith((f'compose -p {NAME} ', 'inspect -f ')) or own_ps, c

    assert not any(re.match(r'compose (?!-p )', c) for c in calls)
    assert (stack['inst'] / '.env').read_text() == 'OP_LAYOUT=home\nOP_FOOTPRINT=tiny\n'


def test_layout_home_without_the_supervision_checks_the_container_set_alone(
    fake, stack, images
) -> None:
    proc, data = _run_layout(fake, stack, images, 'home', args=('--no-layout-supervision',))
    ph = by_name(data)['layout']
    assert ph['status'] == 'pass', (ph['message'], proc.stderr)
    assert '--no-layout-supervision' in ' '.join(ph['evidence'])
    assert not [c for c in _docker_calls(stack) if 's6-svc' in c or ' stop' in c]
    services = stack['state'] / 'services'
    services.write_text(services.read_text() + 'jobs-worker\n')
    again = {**stack, 'tmp': stack['tmp'] / 'again'}
    again['tmp'].mkdir()
    _proc, data = _run_layout(fake, again, images, 'home', args=('--no-layout-supervision',))
    assert by_name(data)['layout']['status'] == 'fail'


def test_layout_home_times_the_worker_program_and_not_its_waiting_run_script(
    fake, stack, images
) -> None:
    """rr18: s6 showed the run script's pid at once, 2 s after the kill, while the script waited out its back-off."""
    proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'], proc.stderr)
    assert any('back-off of 5s' in e for e in ph['evidence']), ph['evidence']


def test_layout_home_fails_without_a_back_off(fake, stack, images) -> None:
    (stack['state'] / 'no-backoff').touch()
    _proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail', ph['evidence']
    assert 'no back-off' in ph['message']


def test_layout_home_proves_both_refusals_of_a_retired_variable(fake, stack, images) -> None:
    proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'], proc.stderr)
    assert any(f'CLI refused {RETIRED}' in e for e in ph['evidence'])
    assert any('retired variable refused: the container stopped' in e for e in ph['evidence'])
    up = [c for c in _docker_calls(stack) if ' up -d ' in c]
    inst = stack['inst']
    want = (
        f'compose -p {NAME} --project-directory {inst} -f {inst}/docker-compose.yml'
        f' -f {inst}/deploy/compose/docker-compose.home.yml --env-file {inst}/.install/managed.env'
        f' --env-file {inst}/.env up -d --force-recreate --no-deps api'
    )
    assert up == [want]


def test_layout_fails_when_the_container_starts_with_a_retired_variable(
    fake, stack, images
) -> None:
    (stack['state'] / 'no-settings-check').touch()
    # every wait of the phase has this bound, and the fake's worker waits 5 s after its fourth death
    _proc, data = _run_layout(fake, stack, images, 'home', args=('--phase-timeout', '15'))
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail'
    assert f'a retired variable ({RETIRED}) did not stop the container' in ph['message']
    assert (stack['inst'] / '.env').read_text() == 'OP_LAYOUT=home\nOP_FOOTPRINT=tiny\n'


def test_the_refusal_is_found_in_a_long_container_log(fake, stack, images) -> None:
    """RR11: `docker compose logs | grep -q` under pipefail failed on a match (grep left, compose took SIGPIPE)."""
    (stack['state'] / 'long-log').touch()
    proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'], proc.stderr)
    assert any('retired variable refused: the container stopped' in e for e in ph['evidence'])


def test_a_failed_refusal_check_makes_the_api_container_again(fake, stack, images) -> None:
    """RR11: the check failed after the container was made with the retired variable; only .env came back, the
    container kept stopping itself, and every later phase and tier met a dead API."""
    (stack['state'] / 'no-refusal-log').touch()
    proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail', (ph['evidence'], proc.stderr)
    assert f'the refusal of {RETIRED} is not visible in the container log' in ph['message']
    assert (stack['inst'] / '.env').read_text() == 'OP_LAYOUT=home\nOP_FOOTPRINT=tiny\n'
    restarts = [
        c for c in (stack['state'] / 'cli.log').read_text().splitlines() if c == 'restart api'
    ]
    assert len(restarts) == 2, restarts  # the refused one, then the one from the restored .env
    assert (stack['state'] / 'exitcode').read_text().strip() == '0'


def test_layout_home_fails_when_a_split_service_runs(fake, stack, images) -> None:
    (stack['state'] / 'services').write_text('\n'.join([*HOME_SERVICES, 'jobs-beat']) + '\n')
    _proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail'
    assert 'jobs-beat' in ph['message']


def test_layout_fails_when_the_install_records_the_other_layout(fake, stack, images) -> None:
    (stack['inst'] / '.env').write_text('OP_LAYOUT=scale\n')
    _proc, data = _run_layout(fake, stack, images, 'home')
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail'
    assert 'OP_LAYOUT' in ph['message']


def test_layout_scale_checks_the_container_set_only(fake, stack, images) -> None:
    (stack['inst'] / '.env').write_text('OP_LAYOUT=scale\n')
    (stack['state'] / 'services').write_text('\n'.join(SCALE_SERVICES) + '\n')
    _proc, data = _run_layout(fake, stack, images, 'scale')
    assert by_name(data)['layout']['status'] == 'pass'
    assert not any('/command/' in c for c in _docker_calls(stack))


def test_layout_scale_fails_when_a_queue_has_no_worker(fake, stack, images) -> None:
    (stack['inst'] / '.env').write_text('OP_LAYOUT=scale\n')
    (stack['state'] / 'services').write_text(
        '\n'.join(s for s in SCALE_SERVICES if s != 'jobs-worker') + '\n'
    )
    _proc, data = _run_layout(fake, stack, images, 'scale')
    ph = by_name(data)['layout']
    assert ph['status'] == 'fail'
    assert 'jobs-worker' in ph['message']


def test_upgrade_layout_checks_the_derived_layout_and_the_kept_photos(fake, stack, images) -> None:
    (stack['inst'] / '.env').write_text('OP_FOOTPRINT=tiny\n')
    routes = _lib_routes(f'{SLUG}-up')
    prefix = f'{stack["bin"]}:'
    # the fake CLI plays the upgrade: it writes the derived layout
    cli = stack['inst'] / 'openprocessor'
    cli.write_text(
        cli.read_text().replace(
            'case "$1" in',
            f'case "$1" in\n  upgrade) echo OP_LAYOUT=home >> {stack["inst"]}/.env ;;',
            1,
        )
    )
    _proc, data = run(
        fake(routes), stack['tmp'], '--only', 'upgrade_layout', '--upgrade-from', 'v0.7.0',
        '--project-name', NAME, '--install-dir', str(stack['inst']), '--images-dir', str(images),
        '--installer-args', '--image-tag wave', path_prefix=prefix,
    )  # fmt: skip
    ph = by_name(data)['upgrade_layout']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'])
    assert 'upgrade --yes --image-tag wave' in (stack['state'] / 'cli.log').read_text()


def test_upgrade_layout_fails_when_the_wrong_layout_is_derived(fake, stack, images) -> None:
    (stack['inst'] / '.env').write_text('OP_FOOTPRINT=standard\n')
    cli = stack['inst'] / 'openprocessor'
    cli.write_text(
        cli.read_text().replace(
            'case "$1" in',
            f'case "$1" in\n  upgrade) echo OP_LAYOUT=home >> {stack["inst"]}/.env ;;',
            1,
        )
    )
    _proc, data = run(
        fake(_lib_routes(f'{SLUG}-up')), stack['tmp'], '--only', 'upgrade_layout',
        '--upgrade-from', 'v0.7.0', '--project-name', NAME, '--install-dir', str(stack['inst']),
        '--images-dir', str(images), path_prefix=f'{stack["bin"]}:',
    )  # fmt: skip
    ph = by_name(data)['upgrade_layout']
    assert ph['status'] == 'fail'
    assert 'scale' in ph['message']


def test_upgrade_layout_refuses_an_install_that_is_not_the_old_release(fake, stack) -> None:
    (stack['inst'] / '.install' / 'state.json').write_text('{\n  "version": "v0.8.0"\n}\n')
    _proc, data = run(
        fake(), stack['tmp'], '--only', 'upgrade_layout', '--upgrade-from', 'v0.7.0',
        '--project-name', NAME, '--install-dir', str(stack['inst']), path_prefix=f'{stack["bin"]}:',
    )  # fmt: skip
    ph = by_name(data)['upgrade_layout']
    assert ph['status'] == 'fail'
    assert 'v0.7.0' in ph['message']


@pytest.mark.parametrize('with_key', [True, False], ids=['key-set', 'no-key'])
def test_prepare_only_installs_the_old_release_from_its_published_installer(
    fake, tmp_path, with_key
) -> None:
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    rel = tmp_path / 'rel'
    rel.mkdir()
    installer = rel / 'setup-openprocessor.sh'
    # the old installer leaves a model repository, an .env, a compose file with the default model list and the
    # cached checkpoint, which --prepare-only seeds
    installer.write_text(
        f'#!/bin/bash\necho "$@" > {tmp_path}/installer.args\n'
        'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\n'
        'mkdir -p "$d/models/yolo26_small_trt" "$d/pytorch_models"\n'
        'echo \'name: "yolo26_small_trt"\' > "$d/models/yolo26_small_trt/config.pbtxt"\n'
        'echo OP_FOOTPRINT=tiny > "$d/.env"\n'
        'echo "      - OP_TRITON_PRELOAD=\\${OP_TRITON_PRELOAD:-det,face_a}" > "$d/docker-compose.yml"\n'
        'echo cached > "$d/pytorch_models/acc_legacy_up.pt"\n'
    )
    digest = subprocess.run(
        ['sha256sum', str(installer)], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    (rel / 'SHA256SUMS').write_text(f'{digest}  setup-openprocessor.sh\n')
    _exe(
        bindir / 'gh',
        f'echo "$@" > {tmp_path}/gh.args\n'
        'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\n'
        f'cp {rel}/* "$d"/\n',
    )
    inst = tmp_path / 'newinst'
    proc, _ = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--prepare-only', '--install-dir', str(inst),
        '--project-name', NAME, '--old-install-args', '--footprint tiny --port-base 4700',
        path_prefix=f'{bindir}:', extra_env=None if with_key else {'OP_API_KEY': None},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'release download v0.7.0' in (tmp_path / 'gh.args').read_text()
    args = (tmp_path / 'installer.args').read_text()
    for part in (
        '--unattended',
        '--version v0.7.0',
        f'--dir {inst}',
        f'--project {NAME}',
        '--footprint tiny',
    ):
        assert part in args
    assert KEY not in proc.stdout + proc.stderr
    assert (
        'OP_TRITON_PRELOAD=det,face_a,acc_legacy_up,acc_legacy_pr,acc_legacy_gone'
        in (inst / '.env').read_text().splitlines()
    )


def test_prepare_only_refuses_a_tampered_installer(fake, tmp_path) -> None:
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    rel = tmp_path / 'rel'
    rel.mkdir()
    (rel / 'setup-openprocessor.sh').write_text('#!/bin/bash\n')
    (rel / 'SHA256SUMS').write_text(f'{"0" * 64}  setup-openprocessor.sh\n')
    _exe(
        bindir / 'gh',
        f'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\ncp {rel}/* "$d"/\n',
    )
    proc, _ = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--prepare-only',
        '--install-dir', str(tmp_path / 'i'), '--project-name', NAME, path_prefix=f'{bindir}:',
    )  # fmt: skip
    assert proc.returncode == 2
    assert 'SHA256SUMS' in proc.stderr


VID = f'{SLUG}-vid'
V = f'/curation/projects/{VID}'


def _video_routes(analysis_state: str = 'done', objects: int = 1) -> dict:
    routes = _lib_routes(VID)
    life = {'analysed': False}

    def detail(_payload: str):
        state = analysis_state if life['analysed'] else 'waiting'
        return 200, {
            'image_id': 'v1',
            'analysis': {'state': state, 'refusal': 'video_codec'},
            'objects': [{'class_name': 'car', 'spans': []}] * objects,
            'poster_url': f'{V}/library/videos/v1/preview',
        }

    def analyse(payload: str):
        life['analysed'] = True
        assert json.loads(payload) == {'selection': {'image_ids': ['v1']}}
        return 202, {'id': 'j', 'kind': 'video_analysis', 'kind_label': 'k', 'label': 'l'}

    routes[('POST', f'{V}/ingest/bulk')] = (202, {'run_id': 'r1'})
    routes[('GET', f'{V}/ingest/bulk/r1')] = (200, {'status': 'completed'})
    routes[('GET', f'{V}/library/videos')] = (200, {'total': 1, 'videos': [{'image_id': 'v1'}]})
    routes[('POST', f'{V}/library/videos/analyse')] = (202, analyse)
    routes[('GET', f'{V}/library/videos/v1')] = (200, detail)
    routes[('GET', f'{V}/library/videos/v1/preview')] = (200, 'jpeg')
    routes[('GET', f'{V}/library/videos/v1/face_tracks')] = (200, {'tracks': [], 'note': ''})
    return routes


def _run_video(fake, tmp_path, routes, *args):
    return run(
        fake(routes), tmp_path, '--only', 'video', '--phase-timeout', '5', *args
    )  # fmt: skip


def test_video_phase_reads_back_the_analysis(fake, tmp_path) -> None:
    _proc, data = _run_video(fake, tmp_path, _video_routes(), '--video-dir', '/data/source/clip')
    ph = by_name(data)['video']
    assert ph['status'] == 'pass', (ph['message'], ph['evidence'])


def test_video_phase_fails_when_the_analysis_is_refused(fake, tmp_path) -> None:
    _proc, data = _run_video(
        fake, tmp_path, _video_routes('refused'), '--video-dir', '/data/source/clip'
    )
    ph = by_name(data)['video']
    assert ph['status'] == 'fail'
    assert 'refused' in ph['message']


def test_video_phase_fails_without_an_object_track(fake, tmp_path) -> None:
    _proc, data = _run_video(
        fake, tmp_path, _video_routes(objects=0), '--video-dir', '/data/source/clip'
    )
    assert by_name(data)['video']['status'] == 'fail'


def test_video_phase_is_required_when_the_video_tier_runs(fake, stack, tmp_path) -> None:
    (stack['state'] / 'services').write_text('video-engine-0\n')
    _exe(
        stack['bin'] / 'docker',
        'case "$1" in ps) echo c1 ;; esac\n',
    )
    _proc, data = run(
        fake(), tmp_path, '--skip', _every_phase_but('video'), '--project-name', NAME,
        path_prefix=f'{stack["bin"]}:',
    )  # fmt: skip
    ph = by_name(data)['video']
    assert ph['required'] is True
    assert ph['status'] == 'fail'
    assert '--video-dir' in ph['message']
