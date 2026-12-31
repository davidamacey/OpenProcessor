"""The rehearsal steps of the round (`scripts/test/lib/round_release.sh`) and the owner's stack installer
(`scripts/release/owner_stack.sh`): their dry runs and refusals. Nothing here runs a step, a container or a card."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.scripts.test_round_sh import make_sandbox, run_round


REPO = Path(__file__).resolve().parents[2]
OWNER_STACK = REPO / 'scripts' / 'release' / 'owner_stack.sh'
SPEED_TIERS = ['speed-image', 'speed-video', 'leak-check', 'leak-check-small']
SPEED_PHOTO_COUNT = 500
SPEED_INPUTS = {
    'OP_R3_QUIET_ACK': 'relay message 1234, agreed by both sessions',
    'OP_CMP_DATA_ROOT': '/public/bench',
    'OP_R3_SPEED_CLIPS': '/public/clips',
}


def release_shell(
    tmp_path: Path, call: str, inputs: dict[str, str], dry: int = 1, before: str = ''
) -> subprocess.CompletedProcess[str]:
    """Source the round's libraries as round.sh does and call one release function as a dry run."""
    inputs_file = tmp_path / 'inputs.env'
    inputs_file.write_text(''.join(f'{k}={v}\n' for k, v in inputs.items()))
    script = f"""
set -uo pipefail
ROOT={REPO} MAIN_ROOT={REPO} OUT={tmp_path / 'round'} INPUTS_FILE={inputs_file}
PY={sys.executable} DRY={dry} ONLY=() UI_STAGE= ROUND_IMAGE_TAG=9.9.9-r3-deadbeef
for lib in round_core round_install round_release; do source "$ROOT/scripts/test/lib/$lib.sh"; done
load_tiers
load_inputs
{before}
{call}
rc=$?
echo "plan errors: $PLAN_ERRORS"
exit $rc
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith('OP_')}
    return subprocess.run(
        ['bash', '-c', script], env=env, capture_output=True, text=True, check=False, timeout=60
    )


def command_lines(stdout: str) -> list[str]:
    return [
        line.replace('\\', '')
        for line in stdout.splitlines()
        if line.startswith('[') and ': cd ' in line
    ]


def count(lines: list[str], *needles: str) -> int:
    return sum(all(n in line for n in needles) for line in lines)


@pytest.fixture(scope='module')
def speed_plan(tmp_path_factory: pytest.TempPathFactory) -> str:
    done = release_shell(tmp_path_factory.mktemp('speed'), 'release_speed', SPEED_INPUTS)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_speed_dry_run_lists_each_tier_once_and_repeats_no_command(speed_plan: str) -> None:
    tiers = [ln.split()[2] for ln in speed_plan.splitlines() if ln.startswith('== tier ')]
    assert tiers == SPEED_TIERS
    assert speed_plan.rstrip().endswith('plan errors: 0')


def test_the_speed_dry_run_runs_each_tool_for_every_cell(speed_plan: str) -> None:
    """Two executor arms, two presets twice each; two per-stage passes and one table an arm; one video run; a leak
    check on each install."""
    lines = command_lines(speed_plan)
    for arm in ('auto', 'rust'):
        for preset in ('full', 'photo_library'):
            assert count(lines, 'immich_compare.op_cmp run', f'--label speed-{arm}-{preset} ') == 2
        for name in ('attribution', 'throughput'):
            assert count(lines, 'stage_cost.py run', f'--pass {name}', f'stage-{arm} ') == 1
        assert count(lines, 'stage_cost.py table', f'stage-{arm}') == 1
    assert count(lines, 'immich_compare.op_cmp run') == 8
    assert count(lines, 'bench3.video_hold', '--slots 1,6,16', '--passes 3') == 1
    assert count(lines, 'scripts/bench/leak_check.py', '--cycles 8') == 1
    assert (
        count(lines, 'scripts/bench/leak_check.py', '--cycles 4', '--project-name op-r3-small') == 1
    )
    assert (
        count(lines, 'scripts/bench/leak_check.py', '--folder /data/seed/speed-s1', '--on-demand')
        == 2
    )


def test_the_per_stage_pass_with_synced_stages_runs_on_a_restarted_engine(speed_plan: str) -> None:
    lines = command_lines(speed_plan)

    def at(*needles: str) -> int:
        (found,) = [i for i, line in enumerate(lines) if all(n in line for n in needles)]
        return found

    for arm in ('auto', 'rust'):
        synced = at(f'] engine-{arm}-sync: ', f'OP_FRAME_ENGINE_EXECUTOR: "{arm}"')
        assert 'OP_FRAME_ENGINE_STAGE_SYNC: "1"' in lines[synced]
        plain = at(f'] engine-{arm}: ', f'OP_FRAME_ENGINE_EXECUTOR: "{arm}"')
        assert 'STAGE_SYNC' not in lines[plain]
        assert synced < at('--pass attribution', f'stage-{arm} ') < plain
        assert plain < at('--pass throughput', f'stage-{arm} ')
    # the kept install gets its own settings back before the leak check reads it
    restore = at('[speed-image] engine-restore: ', 'up -d')
    assert 'OP_FRAME_ENGINE_EXECUTOR' not in lines[restore]
    assert restore < at('scripts/bench/leak_check.py', '--cycles 8')


def test_the_video_service_is_added_to_the_install_by_the_overlay(speed_plan: str) -> None:
    lines = command_lines(speed_plan)
    (up,) = [line for line in lines if '] video-service: ' in line]
    assert 'docker/test/compose.video-service.yml' in up
    assert 'OP_SPEED_VIDEO_DIR=/public/clips' in up
    overlay = yaml.safe_load((REPO / 'docker/test/compose.video-service.yml').read_text())
    engine = overlay['services']['frame-engine']
    env = engine['environment']
    assert env['OP_VIDEO_ENGINE_PORT'] == '50051'
    assert env['OP_VIDEO_MEDIA_ROOTS'] == '/bench-data'
    assert env['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'
    assert engine['ports'] == ['127.0.0.1:${OP_SPEED_VIDEO_PORT:?set OP_SPEED_VIDEO_PORT}:50051']
    assert engine['volumes'] == ['${OP_SPEED_VIDEO_DIR:?set OP_SPEED_VIDEO_DIR}:/bench-data:ro']


def test_the_video_client_signs_in_with_the_secret_of_the_install_it_calls(speed_plan: str) -> None:
    """The engine of an install asks every caller for a secret, the video service's callers too."""
    (video,) = [line for line in command_lines(speed_plan) if 'bench3.video_hold' in line]
    assert re.search(
        r'env OP_FRAME_ENGINE_CLIENT_SECRET_FILE=\S+/inst/fresh/secrets/engine/clients/openprocessor ',
        video,
    ), video


def test_the_12_gb_leak_check_installs_its_own_small_install_and_takes_it_down(
    speed_plan: str,
) -> None:
    heads = [
        ln.split()[2] for ln in speed_plan.splitlines() if ln.startswith(('== tier ', '== stage '))
    ]
    assert heads[-4:] == [
        'installs-small-up',
        'installs-small-key',
        'leak-check-small',
        'installs-small-down',
    ]
    (install,) = [
        ln for ln in command_lines(speed_plan) if ln.startswith('[installs-small-up] install:')
    ]
    # the leak check ingests the speed photos, which the small install sees only through this mount
    assert '--extra-source-root seed=' in install


def test_the_speed_runs_ignore_the_tier_list_of_the_round_on_this_folder(tmp_path: Path) -> None:
    done = release_shell(tmp_path, 'release_speed', SPEED_INPUTS, before='ONLY=(py-offline)')
    assert done.returncode == 0, done.stderr
    tiers = [ln.split()[2] for ln in done.stdout.splitlines() if ln.startswith('== tier ')]
    assert tiers == SPEED_TIERS


@pytest.mark.parametrize(('red', 'code'), [('', 0), ('leak-check', 1)])
def test_the_speed_phase_fails_when_a_speed_tier_does(tmp_path: Path, red: str, code: int) -> None:
    (tmp_path / 'round').mkdir()
    stubs = (
        f'tier_run() {{ local rc=0; [[ $1 != "{red}" ]] || rc=1; echo "rc=$rc" > "$OUT/$1.log"; }};'
        ' stage_run() { :; }'
    )
    done = release_shell(tmp_path, 'release_speed', SPEED_INPUTS, dry=0, before=stubs)
    assert done.returncode == code, done.stdout + done.stderr


@pytest.mark.parametrize(
    ('phase', 'expected'),
    [
        ('speed', '== tier leak-check '),
        ('shots', 'capture_backend_screens.py capture'),
        ('owner-stack', 'scripts/release/owner_stack.sh'),
    ],
)
def test_round_sh_runs_each_release_step_as_a_phase(
    tmp_path: Path, phase: str, expected: str
) -> None:
    root = make_sandbox(tmp_path / 'repo')
    done = run_round(root, '--dry-run', '--phase', phase)
    assert done.returncode == 0, done.stderr
    assert expected in done.stdout.replace('\\', '')


def test_a_missing_quiet_input_refuses_the_speed_runs(tmp_path: Path) -> None:
    inputs = {k: v for k, v in SPEED_INPUTS.items() if k != 'OP_R3_QUIET_ACK'}
    done = release_shell(tmp_path, 'release_speed', inputs, dry=0)
    assert done.returncode == 3
    assert 'OP_R3_QUIET_ACK' in done.stderr
    assert not (tmp_path / 'round').exists()


def test_the_shots_phase_runs_the_three_captures_and_checks_the_hero(tmp_path: Path) -> None:
    done = release_shell(tmp_path, 'release_shots', {})
    assert done.returncode == 0, done.stderr
    lines = command_lines(done.stdout)
    for tool in ('capture_docs_screenshots.py', 'capture_user_screenshots.py'):
        assert count(lines, tool, f'{tmp_path}/round/shots/') == 1, tool
    assert (
        count(
            lines,
            'capture_backend_screens.py capture',
            '--round-install-base 4700',
            f'{tmp_path}/round/shots/',
        )
        == 1
    )
    assert count(lines, 'render_detect_hero.py --check', f'{tmp_path}/round/shots/hero') == 1
    # the kept install requires sign-in: the Cropwright docs pages are opened as the round's owner
    (docs,) = [line for line in lines if 'capture_docs_screenshots.py' in line]
    assert 'OP_LIVE_OWNER_EMAIL=' in docs
    assert 'keys/op-r3-inst/owner.password' in docs
    assert 'SSL_CERT_FILE=' in docs
    # only the states the install renders, the seeded workspace read for both its own pages and its import
    assert '--needs project vlm import config throwaway life ' in docs
    assert '--project r3-ws --import-project r3-ws ' in docs
    # the seeded workspace and library are the owner's, and only a project's members open it
    (user,) = [line for line in lines if 'capture_user_screenshots.py' in line]
    assert 'keys/op-r3-inst/owner.password' in user
    assert '--round-install' in user
    # the states that need a write get it first, after the app pictures (their switchers list every project)
    order = [
        'capture_user_screenshots.py',
        'docs_screenshot_fixtures.py config',
        'docs_screenshot_fixtures.py setup',
        'docs_screenshot_fixtures.py life',
        'docs_screenshot_fixtures.py bulk',
        'capture_docs_screenshots.py',
    ]
    found = [next(i for i, ln in enumerate(lines) if tool in ln) for tool in order]
    assert found == sorted(found)
    (backend,) = [line for line in lines if 'capture_backend_screens.py' in line]
    assert '--mlflow http://127.0.0.1:4709 ' in backend
    assert done.stdout.rstrip().endswith('plan errors: 0')


def test_the_owner_stack_phase_installs_from_the_rounds_bundle(tmp_path: Path) -> None:
    done = release_shell(
        tmp_path,
        'release_owner_stack',
        {'OP_R3_MODEL_STORE': '/public/store', 'OP_TRT_TEST_MODELS': '/public/engines'},
    )
    assert done.returncode == 0, done.stderr
    seed, line = command_lines(done.stdout)
    assert 'engine_store_seed' in seed
    assert f'{tmp_path}/round/owner-stack/models' in seed
    assert 'scripts/release/owner_stack.sh' in line
    assert '--force-existing-dir' in line
    assert f'--bundle {tmp_path}/round/release' in line
    assert '--gpu 2 ' in line
    assert '--project-name openprocessor-owner' in line
    assert '--image-tag 9.9.9-r3-deadbeef' in line
    assert '--model-store /public/store' in line
    # it stays up: no teardown recipe is registered for it
    assert not (tmp_path / 'round' / '.down').exists()


STUB = """#!/bin/bash
echo "${0##*/} $*" >> "$STUB_LOG"
case "${0##*/} $*" in
    "docker ps"*) echo engine123 ;;
    "nvidia-smi"*) echo GPU-0000 ;;
    *"docs_screenshot_fixtures.py setup"*) echo "  POST /projects -> 202"; echo "export COMBINE_JOB_ID=job-1" ;;
    *"docs_screenshot_fixtures.py bulk"*) echo "export BULK_RUN_PROJECT=cwlife-run BULK_FAIL_PROJECT=cwlife-fail" ;;
    *"docs_screenshot_fixtures.py slugs"*) echo r3-lib,r3-ws ;;
    *capture_docs_screenshots.py*) echo "job=${COMBINE_JOB_ID:-} bulk=${BULK_RUN_PROJECT:-}" >> "$STUB_LOG" ;;
esac
"""


def stubbed_run(tmp_path: Path, call: str, inputs: dict[str, str]) -> list[str]:
    """Run the steps for real with every outside tool replaced by a recorder, so their quoting is proven too."""
    root, out, stubs = tmp_path / 'root', tmp_path / 'round', tmp_path / 'bin'
    for path in [stubs / n for n in ('docker', 'nvidia-smi', 'curl', 'py')] + [
        root / 'frontend/e2e/.venv/bin/python'
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STUB)
        path.chmod(0o755)
    (root / 'scripts').mkdir()
    (root / 'scripts/lib').symlink_to(REPO / 'scripts/lib')
    (root / 'scripts/test').symlink_to(REPO / 'scripts/test')
    (root / 'VERSION').write_text('9.9.9\n')
    # what a finished round leaves: its release bundle, the kept fresh install and no 12 GB install
    (out / 'release').mkdir(parents=True)
    (out / 'release' / 'setup-openprocessor.sh').write_text(STUB)
    (out / 'release' / 'setup-openprocessor.sh').chmod(0o755)
    (out / '.up').mkdir()
    (out / '.up' / 'op-r3-inst').write_text('')
    # inst/small: the folder the installer (a recorder here) would have made; its teardown works in it
    for folder in (
        out / 'inst/fresh',
        out / 'inst/small',
        out / 'keys/op-r3-inst',
        out / 'keys/op-r3-small',
    ):
        folder.mkdir(parents=True)
        (folder / 'docker-compose.yml').write_text('services: {}\n')
    (out / 'keys/op-r3-inst/owner.key').write_text('key-inst')
    (out / 'keys/op-r3-inst/owner.email').write_text('owner@example.test')
    (out / 'keys/op-r3-inst/owner.password').write_text('pw-owner')
    (out / 'keys/op-r3-small/owner.key').write_text('key-small')
    log = tmp_path / 'stub.log'
    done = release_shell(
        tmp_path,
        f'ROOT={root} PY={stubs / "py"}; export STUB_LOG={log} PATH={stubs}:$PATH; {call}',
        inputs,
        dry=0,
    )
    assert done.returncode == 0, done.stderr
    return log.read_text().splitlines()


def test_the_speed_steps_run_as_written(tmp_path: Path) -> None:
    coco = tmp_path / 'data/op-bench-v1/images/coco'
    coco.mkdir(parents=True)
    for n in range(SPEED_PHOTO_COUNT + 1):
        (coco / f'{n:012d}.jpg').write_text('x')
    calls = stubbed_run(
        tmp_path, 'release_speed', SPEED_INPUTS | {'OP_CMP_DATA_ROOT': str(tmp_path / 'data')}
    )

    out = tmp_path / 'round'
    status = {
        line.split('\t')[0]: line.split('\t')[1]
        for line in (out / 'status.tsv').read_text().splitlines()
    }
    stages = ['installs-small-up', 'installs-small-key', 'installs-small-down']
    assert status == dict.fromkeys(SPEED_TIERS + stages, '0'), (
        out / 'speed-image.log'
    ).read_text()[-3000:]
    (install,) = [c for c in calls if c.startswith('setup-openprocessor.sh ')]
    assert f'--extra-source-root seed={out}/seed-source ' in install
    assert any(c.startswith('docker compose -p op-r3-small down -v') for c in calls)
    manifest = (out / 'seed-source/speed-s1.manifest').read_text().splitlines()
    assert len(manifest) == SPEED_PHOTO_COUNT
    assert manifest[0] == '/data/seed/speed-s1/000000000000.jpg'
    override = yaml.safe_load((out / 'speed/engine-rust-sync.yml').read_text())
    assert override['services']['frame-engine']['environment'] == {
        'OP_FRAME_ENGINE_EXECUTOR': 'rust',
        'OP_FRAME_ENGINE_STAGE_SYNC': '1',
    }
    cells = [c for c in calls if 'immich_compare.op_cmp run' in c]
    assert len(cells) == 8
    assert all('--gpu GPU-0000 ' in c for c in cells)
    assert all('--engine-container engine123 ' in c for c in cells)
    assert len({c.split('--run-tag ')[1].split()[0] for c in cells}) == 8
    compose = [c for c in calls if c.startswith('docker compose -p op-r3-inst') and ' up ' in c]
    assert all('frame-engine' in c for c in compose)
    (leak,) = [c for c in calls if 'leak_check.py' in c and '--project-name op-r3-small' in c]
    assert '--gpu 1 ' in leak
    assert '--cycles 4' in leak
    assert 'key-small' not in leak
    assert '--metrics-url http://127.0.0.1:5113/metrics' in leak


def test_the_shots_allowlist_names_the_projects_the_round_makes(tmp_path: Path) -> None:
    done = release_shell(tmp_path, 'printf "%s\\n" "$SHOTS_PUBLIC"', {})
    pattern = re.compile(done.stdout.splitlines()[0])

    made = [
        'default',
        'r3-lib',
        'r3-ws',
        'r3-ws-imp',
        'wheels',
        'coco-editors',
        'cwlife-merged-1700000000',
        'b-1a2b3c-coco-val',
        'cmp-s1-r3-rust-default-1-1700000000',
    ]
    assert [slug for slug in made if not pattern.fullmatch(slug)] == []
    # a UI acceptance project may hold the owner's photos; anything the round did not name fails the pages
    others = ('ui-acc-1', 'setp200', 'b-family-coco-val', 'cmp-setp-r3-1', 'holiday')
    assert [slug for slug in others if pattern.fullmatch(slug)] == []


def test_the_shots_steps_run_as_written(tmp_path: Path) -> None:
    calls = stubbed_run(tmp_path, 'release_shots', {})

    out = tmp_path / 'round'
    (app,) = [c for c in calls if 'capture_user_screenshots.py' in c]
    assert '--email owner@example.test ' in app
    assert not any('key-inst' in c or 'pw-owner' in c for c in calls)
    (bulk,) = [c for c in calls if 'docs_screenshot_fixtures.py bulk' in c]
    assert '--images data/samples/coco_va/images ' in bulk
    (docs,) = [c for c in calls if 'capture_docs_screenshots.py' in c]
    assert docs.endswith('--public-projects r3-lib,r3-ws')
    # what the fixture steps printed reaches the capture
    assert 'job=job-1 bulk=cwlife-run' in calls
    # the round passes no option a capture script does not have
    scripts = REPO / 'frontend' / 'scripts'
    for name, line in (('capture_user_screenshots', app), ('capture_docs_screenshots', docs)):
        help_text = subprocess.run(
            [sys.executable, str(scripts / f'{name}.py'), '--help'],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout  # fmt: skip
        unknown = [w for w in line.split() if w.startswith('--') and w not in help_text]
        assert not unknown, (name, unknown)
    assert (out / 'status.tsv').read_text() == 'shots\t0\n'


def bundle(tmp_path: Path) -> Path:
    folder = tmp_path / 'release'
    folder.mkdir()
    for name in ('setup-openprocessor.sh', 'SHA256SUMS', 'openprocessor-deploy-v9.9.9.tar.gz'):
        (folder / name).write_text('')
    return folder


def owner_stack(*args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith('OP_')}
    return subprocess.run(
        ['bash', str(OWNER_STACK), *args],
        env=env, capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip


def test_the_owner_stack_dry_run_prints_the_installer_line(tmp_path: Path) -> None:
    folder = bundle(tmp_path)
    done = owner_stack(
        '--bundle', str(folder), '--gpu', '2', '--project-name', 'op-owner',
        '--image-tag', '9.9.9-r3-deadbeef', '--dry-run',
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    line = done.stdout.replace('\\', '').strip()
    assert f'OP_IMAGE_REPO=op-local {folder}/setup-openprocessor.sh --unattended' in line
    for option in (
        f'--dir {tmp_path}/owner-stack',
        '--project op-owner',
        f'--release-dir {folder}',
        '--version v9.9.9',
        '--image-tag 9.9.9-r3-deadbeef',
        '--gpu-plan engine=2,segmenter=2,vlm=2,trainer=2',
        '--port-base 6100',
    ):
        assert option in line, option
    assert '--model-store' not in line
    assert not (tmp_path / 'owner-stack').exists()


def test_the_owner_stack_passes_the_model_folders_to_the_installer(tmp_path: Path) -> None:
    done = owner_stack(
        '--bundle', str(bundle(tmp_path)), '--gpu', '2', '--project-name', 'op-owner',
        '--force-existing-dir', '--model-store', '/public/store', '--dry-run',
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    line = done.stdout.replace('\\', '')
    assert '--model-store /public/store' in line
    assert '--force-existing-dir' in line


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'--gpu': 'all'}, '--gpu'),
        ({'--project-name': 'Bad Name'}, '--project-name'),
        ({'--image-tag': ''}, '--image-tag'),
        ({'--bundle': '/nonexistent'}, 'bundle'),
    ],
)
def test_the_owner_stack_refuses_bad_input(
    tmp_path: Path, change: dict[str, str], message: str
) -> None:
    args = {
        '--bundle': str(bundle(tmp_path)),
        '--gpu': '0',
        '--project-name': 'op-owner',
        '--image-tag': 't1',
        **change,
    }
    done = owner_stack(*[word for pair in args.items() for word in pair], '--dry-run')
    assert done.returncode == 2, done.stdout
    assert message in done.stderr


@pytest.mark.parametrize(
    ('args', 'message'),
    [
        (['--colour', 'x'], 'unknown option --colour'),
        (['--port-base', 'high'], '--port-base'),
        (['--tiers'], '--tiers needs a value'),
    ],
)
def test_the_owner_stack_refuses_a_bad_option(
    tmp_path: Path, args: list[str], message: str
) -> None:
    good = [
        '--bundle',
        str(bundle(tmp_path)),
        '--gpu',
        '0',
        '--project-name',
        'op-owner',
        '--dry-run',
    ]
    done = owner_stack(*good, *args)
    assert done.returncode == 2, done.stdout
    assert message in done.stderr


def test_the_owner_stack_refuses_a_bundle_with_two_archives(tmp_path: Path) -> None:
    folder = bundle(tmp_path)
    (folder / 'openprocessor-deploy-v9.9.8.tar.gz').write_text('')
    done = owner_stack(
        '--bundle', str(folder), '--gpu', '0', '--project-name', 'op-owner', '--dry-run'
    )
    assert done.returncode == 2
    assert 'must hold one' in done.stderr


def test_the_owner_stack_without_an_image_tag_keeps_the_bundles_images(tmp_path: Path) -> None:
    done = owner_stack(
        '--bundle', str(bundle(tmp_path)), '--gpu', '0', '--project-name', 'op-owner', '--dry-run'
    )
    assert done.returncode == 0, done.stderr
    assert 'OP_IMAGE_REPO' not in done.stdout
    assert '--image-tag' not in done.stdout
