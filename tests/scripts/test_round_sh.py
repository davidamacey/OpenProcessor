"""The test round script (`scripts/test/round.sh`): its plan, its refusals and its JUnit helper.

Nothing here runs a tier. `--dry-run` prints every command and touches nothing; the real-mode cases stop at the
preconditions (a dirty tree, a wrong head) before any step. Each planted case copies `scripts/test/` into a
scratch git repository so the plant never touches the checkout.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / 'scripts' / 'test'
TIERS = tomllib.loads((SCRIPTS / 'tiers.toml').read_text(encoding='utf-8'))['tier']
# what a full round runs: a tier on a track, not one that runs on request only (`--phase speed`)
ROUND_TIERS = [t for t in TIERS if not t['round'].startswith('none:') and not t.get('on_request')]


def run_round(
    root: Path, *args: str, check_returncode: bool = False, cargo_root: bool = True
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != 'ROUND_CARGO_ROOT'}
    if cargo_root:
        env['ROUND_CARGO_ROOT'] = str(root / 'cargo')
    done = subprocess.run(
        ['bash', str(root / 'scripts' / 'test' / 'round.sh'), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if check_returncode:
        assert done.returncode == 0, done.stderr
    return done


def make_sandbox(root: Path) -> Path:
    """A git repository holding a copy of scripts/test, with one commit and a VERSION file."""
    shutil.copytree(
        SCRIPTS, root / 'scripts' / 'test', ignore=shutil.ignore_patterns('__pycache__')
    )
    # what round.sh reads besides scripts/test: the version, the pytest -m expression, the image table
    (root / 'VERSION').write_text('9.9.9\n')
    (root / '.gitignore').write_text('__pycache__/\n.claude/cache/\n')
    shutil.copy(REPO / 'pyproject.toml', root / 'pyproject.toml')
    # the product flag a `feature:` need reads (scripts/test/tiers.py FEATURES): its source file, parsed never imported
    (root / 'src' / 'domain').mkdir(parents=True)
    shutil.copy(REPO / 'src' / 'domain' / 'redaction.py', root / 'src' / 'domain' / 'redaction.py')
    (root / 'scripts' / 'lib').mkdir()
    shutil.copy(
        REPO / 'scripts' / 'lib' / 'image_keys.sh', root / 'scripts' / 'lib' / 'image_keys.sh'
    )
    git = ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run([*git[:3], 'init', '-q', str(root)], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run(
        [*git, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'sandbox'], check=True
    )
    return root


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return make_sandbox(tmp_path / 'repo')


def tier_headers(stdout: str) -> list[str]:
    return [line.split()[2] for line in stdout.splitlines() if line.startswith('== tier ')]


def command_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith('[') and ': cd ' in line]


@pytest.fixture(scope='module')
def full_plan(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The dry run of a whole round, made once for the read-only checks."""
    root = tmp_path_factory.mktemp('plan') / 'repo'
    make_sandbox(root)
    return run_round(root, '--dry-run', check_returncode=True).stdout


def test_the_dry_run_plans_every_tier_of_a_round_once(full_plan: str) -> None:
    assert sorted(tier_headers(full_plan)) == sorted(t['name'] for t in ROUND_TIERS)
    assert len(tier_headers(full_plan)) == len(set(tier_headers(full_plan)))


def test_every_step_of_the_plan_has_a_numeric_timeout(full_plan: str) -> None:
    """GNU timeout exits 125 on a bad duration, which would make the tier NOT RUN every time."""
    for line in command_lines(full_plan):
        command = line.split(' && ', 1)[1]
        assert re.match(r'timeout --kill-after=60 [0-9]+ ', command), line


def test_the_dry_run_prints_no_command_line_twice(full_plan: str) -> None:
    lines = command_lines(full_plan)
    assert len(lines) > 60
    assert len(lines) == len(set(lines))


def test_every_pytest_tier_selects_what_tiers_toml_says(full_plan: str) -> None:
    for tier in ROUND_TIERS:
        if tier['kind'] == 'pytest':
            if f'== tier {tier["name"]} NOT RUN: ' in full_plan:
                # an excluded tier (a `feature:` need whose flag is off) plans no command; its own test pins the reason
                assert any(n.startswith('feature:') for n in tier['needs']), tier['name']
                continue
            expected = subprocess.run(
                ['python3', str(SCRIPTS / 'tiers.py'), 'marker', tier['name']],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            lines = [
                ln.replace('\\', '')
                for ln in command_lines(full_plan)
                if ln.startswith(f'[{tier["name"]}] ')
            ]
            assert any(expected in ln for ln in lines), tier['name']


def test_the_image_tests_use_the_image_names_of_the_release_table(full_plan: str) -> None:
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[py-image] pytest'))
    assert 'OP_API_IMAGE=op-local/openprocessor:9.9.9-r3-' in line
    assert 'OP_TRAINER_IMAGE=op-local/openprocessor-trainer:' in line
    assert 'openprocessor-api' not in full_plan


def test_the_round_builds_every_image_the_built_overlay_names_that_the_release_does_not(
    full_plan: str,
) -> None:
    """`up --no-build` on compose.built.yml pulls an image the round never built and fails with
    `pull access denied`; the test-only images (the fake VLM) are built by the round's own item."""
    release = subprocess.run(
        [
            'bash',
            '-c',
            (
                'source scripts/lib/image_keys.sh; for k in $(image_keys build); do '
                'image_key_field "$k" image; done'
            ),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    overlay = (REPO / 'docker' / 'test' / 'compose.built.yml').read_text(encoding='utf-8')
    named = set(re.findall(r'image: op-local/([a-z0-9-]+):\$\{OP_TEST_IMAGE_TAG', overlay))
    # the video engine is the profile `video` build of its own tier, not part of the stacks
    test_only = named - set(release) - {'openprocessor-video-engine'}
    assert test_only == {'openprocessor-fake-vlm', 'openprocessor-fake-segmenter'}
    plan = full_plan.replace('\\', '')
    for image in test_only:
        assert f'-t op-local/{image}:9.9.9-r3-' in plan, image


def test_only_a_stack_tier_builds_the_test_images(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'py-live', check_returncode=True)
    built = [ln.split()[-1] for ln in done.stdout.splitlines() if ln.startswith('== build item ')]
    assert sorted(built) == ['images', 'scan', 'sizes', 'test-images']


def test_the_gpu_stack_runs_the_residency_an_install_picks_for_its_card(sandbox: Path) -> None:
    """RR2: a hand-picked 13-model preload did not fit the 12 GB GPU 1 and the engine exited before the stack came up;
    the stack takes the preload and on-demand switch of the installer's footprint rule for that card, and a failure
    to read them fails the step (an assignment, not `eval "$(...)"`, which would swallow it)."""
    done = run_round(sandbox, '--dry-run', '--only', 'py-gpu', check_returncode=True)
    up = next(ln for ln in command_lines(done.stdout) if ln.startswith('[stack-gpu-up] up'))
    assert 'OP_TEST_GPU_ID=1' in up
    assert 'residency=$(scripts/test/lib/card_residency.sh 1); eval "$residency";' in up.replace(
        '\\', ''
    )
    assert up.index('card_residency.sh') < up.index('docker compose')


def test_the_export_tier_runs_in_the_export_image_plus_pytest_built_by_the_round(
    sandbox: Path,
) -> None:
    """RR2: `python3 -m pytest` in the shipped export image is "No module named pytest" (it carries none, rightly);
    the tier runs in a test twin of the round's export image, built by the item `test-images` after `images`; the tier also needs the card-1 engines."""
    done = run_round(sandbox, '--dry-run', '--only', 'py-export', check_returncode=True)
    built = [ln.split()[-1] for ln in done.stdout.splitlines() if ln.startswith('== build item ')]
    assert built == ['images', 'scan', 'sizes', 'test-images', 'engines-1']
    lines = [ln.replace('\\', '') for ln in command_lines(done.stdout)]
    build = next(ln for ln in lines if ln.startswith('[build-test-images] export-test'))
    assert '-f docker/test/Dockerfile.export-test' in build
    assert 'EXPORT_IMAGE=op-local/openprocessor-export:9.9.9-r3-' in build
    assert re.search(r'-t (op-local/openprocessor-export-test:9\.9\.9-r3-\S+)', build)
    image = re.search(r'-t (\S+)', build)
    assert image is not None
    run = next(ln for ln in lines if ln.startswith('[py-export] pytest'))
    assert f' {image.group(1)} bash -c ' in run
    assert 'op-local/openprocessor-export:' not in run


def test_the_export_test_image_adds_only_the_pinned_pytest_family() -> None:
    text = (REPO / 'docker' / 'test' / 'Dockerfile.export-test').read_text(encoding='utf-8')
    assert re.search(r'^FROM \$\{EXPORT_IMAGE\}$', text, re.M)
    pinned = (REPO / 'requirements' / 'requirements-test.txt').read_text(encoding='utf-8')
    for name in ('pytest', 'pytest-cov', 'pytest-timeout', 'pytest-asyncio', r'coverage\[toml\]'):
        assert re.search(rf'^{name}==\S+', pinned, re.M), name
        assert name.replace('\\', '') in text.replace('\\', ''), name
    assert 'comm -23 /tmp/image.freeze /tmp/test.freeze' in text


def test_the_export_tier_mounts_each_part_of_a_colon_list_input_on_its_own(
    sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`-v DIR:RECORD:DIR:RECORD:ro` is "too many colons" (R1, py-export): one `--mount` per part, each once, the
    inputs file's own ${NAME} forms expanded, no mount for an output that does not exist yet, and no host
    LD_LIBRARY_PATH passed into the export image."""
    corpus, models = tmp_path / 'corpus', tmp_path / 'models'
    corpus.mkdir()
    models.mkdir()
    record = tmp_path / 'record.json'
    record.write_text('{}')
    monkeypatch.setenv('ROUND_TEST_INPUT_DIR', str(tmp_path))
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(
        'OP_TEST_ICC_CORPUS=${ROUND_TEST_INPUT_DIR}/corpus:${ROUND_TEST_INPUT_DIR}/record.json\n'
        f'LD_LIBRARY_PATH={models}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n'
        f'OP_TRT_TEST_MODELS={models}\nOP_VIDEO_TEST_MODELS={models}\n'
        f'OP_MEDIA_OUT={tmp_path}/not-yet/capture.jsonl\n'
    )
    done = run_round(
        sandbox, '--dry-run', '--only', 'py-export', '--inputs', str(inputs), check_returncode=True
    )
    line = next(ln for ln in command_lines(done.stdout) if ln.startswith('[py-export] pytest'))
    line = line.replace('\\', '')
    sources = re.findall(r'--mount type=bind,src=(\S+?),dst=', line)
    inputs_mounted = [s for s in sources if not s.startswith(str(sandbox))]
    assert sorted(inputs_mounted) == sorted([str(corpus), str(record), str(models)])
    assert ' -v ' not in line
    assert '-e LD_LIBRARY_PATH' not in line
    for name in ('OP_TEST_ICC_CORPUS', 'OP_TRT_TEST_MODELS', 'OP_MEDIA_OUT'):
        assert f'-e {name}' in line


def test_a_file_the_export_tier_names_comes_with_its_folder(sandbox: Path, tmp_path: Path) -> None:
    """RR4 py-export: the plate reader's converter reads cct_s_v2_global_plate_config.yaml beside PLATE_READER_ONNX
    (test_inputs.env.example says so), and only the .onnx file was mounted. A file the tier names by `input:` is
    mounted with its folder; a file of the shared pool keeps a mount of its own."""
    plate = tmp_path / 'plate_reader'
    plate.mkdir()
    onnx = plate / 'cct_s_v2_global.onnx'
    onnx.write_bytes(b'')
    (plate / 'cct_s_v2_global_plate_config.yaml').write_text('{}')
    pooled = tmp_path / 'pool' / 'record.json'
    pooled.parent.mkdir()
    pooled.write_text('{}')
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'PLATE_READER_ONNX={onnx}\nOP_TEST_ICC_CORPUS={pooled}\n')
    done = run_round(
        sandbox, '--dry-run', '--only', 'py-export', '--inputs', str(inputs), check_returncode=True
    )
    line = next(ln for ln in command_lines(done.stdout) if ln.startswith('[py-export] pytest'))
    line = line.replace('\\', '')
    sources = re.findall(r'--mount type=bind,src=(\S+?),dst=(\S+?),readonly', line)
    inputs_mounted = sorted(s for s in sources if not s[0].startswith(str(sandbox)))
    assert inputs_mounted == sorted([(str(plate), str(plate)), (str(pooled), str(pooled))])
    assert '-e PLATE_READER_ONNX' in line


def test_the_capture_lines_output_is_the_rounds_own_file(sandbox: Path, tmp_path: Path) -> None:
    """R1: the capture-lines test wrote OP_MEDIA_OUT into a folder nobody made (NotFound)."""
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_MEDIA_OUT={tmp_path}/no/such/dir/out.jsonl\n')
    done = run_round(
        sandbox,
        '--dry-run',
        '--only',
        'rust-host-data',
        '--inputs',
        str(inputs),
        check_returncode=True,
    )
    rust = next(
        ln.replace('\\', '')
        for ln in command_lines(done.stdout)
        if ln.startswith('[rust-host-data] nextest')
    )
    assert re.search(r'OP_MEDIA_OUT=\S*/rust-host-data\.media_out\.jsonl ', rust)
    assert 'no/such/dir' not in rust


def test_the_caption_test_gets_video_set_v_under_the_name_it_reads(
    sandbox: Path, tmp_path: Path
) -> None:
    """R1: the caption test reads VIDEO_SET_V_ROOT, the inputs file names the folder OP_VIDEO_SET_V."""
    set_v = tmp_path / 'set_v'
    set_v.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_VIDEO_SET_V={set_v}\n')
    done = run_round(
        sandbox,
        '--dry-run',
        '--only',
        'py-host-data',
        '--inputs',
        str(inputs),
        check_returncode=True,
    )
    py = next(
        ln.replace('\\', '')
        for ln in command_lines(done.stdout)
        if ln.startswith('[py-host-data] pytest')
    )
    assert f'VIDEO_SET_V_ROOT={set_v} ' in py


def test_the_python_host_data_tier_needs_the_video_set_input() -> None:
    tier = next(t for t in TIERS if t['name'] == 'py-host-data')
    assert 'input:OP_VIDEO_SET_V' in tier['needs']


def test_every_pytest_and_nextest_tier_records_its_ids_for_the_verdict(full_plan: str) -> None:
    """The verdict marks a pytest or nextest tier without an ids file NOT MEASURED."""
    for tier in ROUND_TIERS:
        if tier['kind'] in ('pytest', 'nextest'):
            ids = f'ids_{tier["name"]}.txt'
            collected = f'gate_collect_ids.sh {tier["name"]} ' in full_plan.replace('\\', '')
            assert ids in full_plan or collected or tier['name'] == 'py-export', tier['name']


def test_only_runs_the_tier_and_the_builds_it_needs(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'rust-host', check_returncode=True)
    assert tier_headers(done.stdout) == ['rust-host']
    built = [ln.split()[-1] for ln in done.stdout.splitlines() if ln.startswith('== build item ')]
    assert sorted(built) == ['archive-cpu']


def test_only_a_tier_with_no_build_has_no_phase_0(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline', check_returncode=True)
    assert tier_headers(done.stdout) == ['py-offline']
    assert '== phase 0' not in done.stdout


def _tier_pytest_line(sandbox: Path, tier: str) -> str:
    out = run_round(sandbox, '--dry-run', '--only', tier, check_returncode=True).stdout
    return next(ln for ln in command_lines(out) if ln.startswith(f'[{tier}] pytest'))


THREAD_CAP = ('OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1')


def test_the_offline_tier_runs_worksteal_with_one_thread_per_numeric_library(
    sandbox: Path,
) -> None:
    """pytest-xdist distribution page: the default `load` leaves workers idle on this tier (CONTRIBUTING.md, Parallel runs)."""
    line = _tier_pytest_line(sandbox, 'py-offline')
    assert '--dist worksteal' in line
    assert all(cap in line for cap in THREAD_CAP)


def test_the_db_tier_takes_its_workers_from_one_variable_and_keeps_loadfile(
    sandbox: Path,
) -> None:
    """`worksteal` splits a module over workers and each rebuilds its seed, so no --dist: the plugin picks loadfile."""
    line = _tier_pytest_line(sandbox, 'py-db').replace('\\', '')
    assert ' -n 12 ' in line
    assert (
        'export OP_TEST_POSTGRES_IMAGE_BUILT=1 ' in line
    )  # else every worker refuses the seed server
    assert '--dist' not in line
    assert all(cap in line for cap in THREAD_CAP)


def test_the_db_worker_count_variable_overrides_the_default(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('ROUND_DB_WORKERS', '5')
    line = _tier_pytest_line(sandbox, 'py-db').replace('\\', '')
    assert ' -n 5 ' in line


def test_a_stack_tier_brings_its_stack_up_and_down(sandbox: Path) -> None:
    out = run_round(sandbox, '--dry-run', '--only', 'py-live-s3', check_returncode=True).stdout
    order = [ln for ln in out.splitlines() if ln.startswith(('== stage ', '== tier '))]
    assert order == [
        '== stage stack-s3-up',
        '== stage stack-s3-key',
        '== tier py-live-s3 (track stack-live, needs: images,harness:op-r3-s3,owner-key:op-r3-s3)',
        '== stage stack-s3-down',
    ]


def test_a_new_stack_drops_the_owner_key_of_the_one_before(sandbox: Path) -> None:
    out = run_round(sandbox, '--dry-run', '--only', 'py-live-s3', check_returncode=True).stdout
    up = next(line for line in out.splitlines() if 'up -d --no-build --wait' in line)
    assert re.search(r'rm -rf "\$VERIFY_DATA_DIR" "[^"]*/keys/op-r3-s3"', up), up


def test_the_direct_upload_stack_signs_for_the_address_its_test_host_reaches(sandbox: Path) -> None:
    """RR5 audit C8: with OP_UPLOAD_DIRECT on and no public endpoint the API signs for the store's own
    `http://minio:9000`, which the host's upload tool cannot resolve. The public endpoint is the S3 server's
    published port of the stack (S3TEST_PORT, compose.s3.yml), set for `up` (compose reads it into the API's
    environment) and for the tests alike."""
    out = run_round(sandbox, '--dry-run', '--only', 'py-live-s3', check_returncode=True).stdout
    lines = [ln.replace('\\', '') for ln in command_lines(out)]
    up = next(ln for ln in lines if ln.startswith('[stack-s3-up] up'))
    pytest_line = next(ln for ln in lines if ln.startswith('[py-live-s3] pytest'))
    for line in (up, pytest_line):
        assert ' S3TEST_PORT=14772' in line
        assert ' OP_UPLOAD_DIRECT=true OP_STORAGE_S3_PUBLIC_ENDPOINT=http://127.0.0.1:14772' in line


def test_an_unknown_tier_is_a_misuse(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'no-such-tier')
    assert done.returncode == 2
    assert 'unknown tier' in done.stderr


def test_help_names_every_option(sandbox: Path) -> None:
    text = run_round(sandbox, '--help', check_returncode=True).stdout
    for option in (
        '--out',
        '--expect-head',
        '--inputs',
        '--only',
        '--phase',
        '--mac-host',
        '--dry-run',
    ):
        assert option in text


def test_the_round_skips_the_hooks_of_the_tiers_it_runs(sandbox: Path) -> None:
    both = run_round(
        sandbox, '--dry-run', '--only', 'precommit,rust-host', check_returncode=True
    ).stdout
    skip = next(ln for ln in command_lines(both) if ln.startswith('[precommit] all-files'))
    for hook in ('cargo-fmt', 'cargo-clippy', 'cargo-test', 'cargo-deny-advisories'):
        assert hook in skip
    alone = run_round(sandbox, '--dry-run', '--only', 'precommit', check_returncode=True).stdout
    assert 'SKIP=' in alone
    assert 'cargo-fmt' not in alone


def test_every_hook_a_tier_covers_is_a_hook_of_the_config() -> None:
    config = (REPO / '.pre-commit-config.yaml').read_text(encoding='utf-8')
    for tier in TIERS:
        for hook in tier.get('covers_hooks', []):
            assert f'id: {hook}\n' in config, (tier['name'], hook)


def test_a_planted_tier_without_a_function_stops_the_plan(sandbox: Path) -> None:
    toml = sandbox / 'scripts' / 'test' / 'tiers.toml'
    toml.write_text(
        toml.read_text()
        + '\n[[tier]]\nname = "planted"\nkind = "script"\nselect = "all"\npaths = []\nround = "cpu-a"\n'
        + 'ci = "none: planted"\nneeds = []\njunit = "planted.xml"\ncovers_hooks = []\n'
    )
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 3
    assert 'tier planted has no runner function tier_planted' in done.stderr


def test_a_planted_tier_on_an_unknown_track_is_an_error(sandbox: Path) -> None:
    toml = sandbox / 'scripts' / 'test' / 'tiers.toml'
    toml.write_text(
        toml.read_text()
        + '\n[[tier]]\nname = "py-offline-twin"\nkind = "pytest"\nselect = "pyproject"\npaths = ["tests/"]\n'
        + 'round = "cpu-z"\nci = "none: planted"\nneeds = []\njunit = "twin.xml"\ncovers_hooks = []\n'
    )
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(lib.read_text() + '\ntier_py_offline_twin() { :; }\n')
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert 'cpu-z' in done.stderr


def test_a_tier_its_track_never_runs_is_an_error(sandbox: Path) -> None:
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(lib.read_text().replace('    tier_run py-families\n', ''))
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert (
        'tier py-families (track cpu-c) is in tiers.toml but its track does not run it'
        in done.stderr
    )


def test_a_planted_repeated_command_is_refused(sandbox: Path) -> None:
    lib = sandbox / 'scripts' / 'test' / 'lib' / 'round_host.sh'
    lib.write_text(
        lib.read_text().replace(
            'tier_py_families() { _pytest 3600; }',
            'tier_py_families() { _pytest 3600; _pytest 3600; }',
        )
    )
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 1
    assert 'the command line is repeated' in done.stderr


def test_a_real_round_refuses_a_dirty_tree(sandbox: Path) -> None:
    (sandbox / 'stray.txt').write_text('x')
    done = run_round(sandbox, '--out', str(sandbox / 'out'))
    assert done.returncode == 3
    assert 'not clean' in done.stderr
    assert not (sandbox / 'out').exists()


def test_a_real_round_refuses_another_head(sandbox: Path) -> None:
    done = run_round(sandbox, '--expect-head', 'deadbeef', '--out', str(sandbox / 'out'))
    assert done.returncode == 3
    assert 'not the expected deadbeef' in done.stderr
    assert not (sandbox / 'out').exists()


# -- round_junit.py ------------------------------------------------------------------------------------------


def junit(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['python3', str(SCRIPTS / 'lib' / 'round_junit.py'), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def cases(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    found: dict[str, Any] = {
        str(c.get('name')): c.find('failure') is not None for c in root.iter('testcase')
    }
    found['__tests__'] = int(root.get('tests', '-1'))
    found['__failures__'] = int(root.get('failures', '-1'))
    return found


def test_a_step_that_failed_is_a_failed_case(tmp_path: Path) -> None:
    out = tmp_path / 'tier.xml'
    assert (
        junit('--out', str(out), '--suite', 't', '--log', 't.log', 'fmt=0', 'clippy=101').returncode
        == 0
    )
    assert cases(out) == {'fmt': False, 'clippy': True, '__tests__': 2, '__failures__': 1}
    assert 'exited 101; see t.log' in out.read_text()


def test_steps_are_appended_to_a_nextest_file_and_its_totals_stay_right(tmp_path: Path) -> None:
    base = tmp_path / 'nextest.xml'
    base.write_text(
        '<testsuites name="nextest-run" tests="2" failures="1" errors="0">'
        '<testsuite name="op_storage" tests="2" failures="1"><testcase name="a"/>'
        '<testcase name="b"><failure message="x"/></testcase></testsuite></testsuites>'
    )
    out = tmp_path / 'tier.xml'
    assert (
        junit(
            '--out', str(out), '--suite', 'rust-host', '--base', str(base), 'doctests=1'
        ).returncode
        == 0
    )
    assert cases(out) == {
        'a': False,
        'b': True,
        'doctests': True,
        '__tests__': 3,
        '__failures__': 2,
    }


def test_junit_files_are_merged(tmp_path: Path) -> None:
    one, two = tmp_path / 'one.xml', tmp_path / 'two.xml'
    one.write_text('<testsuite name="a" tests="1" failures="0"><testcase name="x"/></testsuite>')
    two.write_text(
        '<testsuites><testsuite name="b" tests="1" failures="1" errors="0">'
        '<testcase name="y"><failure message="m"/></testcase></testsuite></testsuites>'
    )
    out = tmp_path / 'merged.xml'
    assert (
        junit('--out', str(out), '--suite', 'android', '--merge', str(one), str(two)).returncode
        == 0
    )
    assert cases(out) == {'x': False, 'y': True, '__tests__': 2, '__failures__': 1}


def test_a_step_without_an_exit_code_is_a_misuse(tmp_path: Path) -> None:
    done = junit('--out', str(tmp_path / 'x.xml'), '--suite', 't', 'fmt')
    assert done.returncode == 2
    assert 'NAME=EXIT_CODE' in done.stderr


def test_a_round_without_a_cargo_cache_folder_stops(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', cargo_root=False)
    assert done.returncode == 3
    assert 'op.cargoScratch' in done.stderr


# -- the findings of the review of the pass-3 runner (each test is red on the runner it was written against) ----------


def plan_lines(plan: str, tier: str) -> list[str]:
    return [ln for ln in command_lines(plan) if ln.startswith(f'[{tier}] ')]


def test_the_rust_ids_are_listed_with_the_profile_and_the_extract_folder_of_the_run(
    full_plan: str,
) -> None:
    """B5: `cargo nextest list` without the profile ignores its default-filter and lists tests the tier never runs."""
    for tier in ROUND_TIERS:
        if tier['kind'] != 'nextest':
            continue
        profile = tier['select'].removeprefix('profile=').split()[0]
        ids = next(ln for ln in plan_lines(full_plan, tier['name']) if '] ids:' in ln)
        plain = ids.replace('\\', '').replace("'", '')
        assert f'--profile {profile}' in plain, tier['name']
        assert 'filter-match' in plain
        assert '--extract-to' in plain


def test_the_rust_run_unpacks_into_the_round_folder_and_reports_every_test(full_plan: str) -> None:
    """S12: nextest unpacks into /tmp (the root disk) unless told; --no-fail-fast lets every test report."""
    for tier in ('rust-host', 'rust-host-data', 'rust-s3'):
        run = next(ln for ln in plan_lines(full_plan, tier) if '] nextest:' in ln)
        assert '--extract-to' in run
        assert '--no-fail-fast' in run


def test_the_cpu_side_is_one_archive_built_once_with_every_cpu_feature(full_plan: str) -> None:
    """S9: five archives compiled five feature sets of the same crates."""
    archives = [
        ln for ln in full_plan.splitlines() if ' archive-' in ln and 'nextest archive' in ln
    ]
    names = sorted(ln.split(']')[0].removeprefix('[build-archive-') for ln in archives)
    assert names == ['cpu', 'gpu']
    cpu = next(ln for ln in archives if 'archive-cpu' in ln)
    features = {
        f
        for t in ROUND_TIERS
        if t['kind'] == 'nextest'
        for f in t['select'].partition('features=')[2].split()[:1]
        for f in f.split(',')
        if f
    }
    assert features
    for feature in features:
        assert feature in cpu


def test_the_postgres_image_is_tagged_from_the_built_one_not_built_again(full_plan: str) -> None:
    assert 'docker tag op-local/openprocessor-postgres:9.9.9-r3-' in full_plan
    assert 'openprocessor-postgres:test' in full_plan
    assert 'make postgres-image' not in full_plan.replace('\\', '')
    assert 'make -o postgres-image test-seed-server' in full_plan.replace('\\', '')


def test_phase_0_collects_the_universe_the_verdict_compares_the_tiers_with(full_plan: str) -> None:
    """B6: the round itself proves that every test is in a tier."""
    assert 'gate_collect_ids.sh universe-pytest' in full_plan.replace('\\', '')
    assert 'ids_universe-nextest.txt' in full_plan.replace('\\', '')
    verdict = next(ln for ln in full_plan.splitlines() if ln.startswith('[verdict]'))
    for option in ('--partition', '--status', '--stale'):
        assert option in verdict


def test_the_gpu_device_ids_are_those_the_runner_runs() -> None:
    """The lister reads the runner's own filter and lists only the ignored card tests it runs."""
    stacks = (SCRIPTS / 'lib' / 'round_stacks.sh').read_text(encoding='utf-8')
    body = stacks[stacks.index('tier_rust_gpu_device() {') :]
    body = body[: body.index('\n}\n')]
    assert 'ids_nextest gpu gpu-device only' in body
    assert 'gpu_device_tests.sh" --print-filter' in body
    assert 'GPU_DEVICE_PACKAGES' not in stacks


def test_the_installs_ask_for_the_images_the_round_built(full_plan: str) -> None:
    """B9: in tag mode the installer asks OP_IMAGE_REPO/<image>:<tag>, and OP_IMAGE_REPO defaults to the published namespace."""
    for tier, label in (('install-trt', 'reinstall'), ('installs-fresh', 'install')):
        line = next(ln for ln in command_lines(full_plan) if ln.startswith(f'[{tier}] {label}:'))
        assert 'OP_IMAGE_REPO=op-local' in line
    upgrade = next(ln for ln in command_lines(full_plan) if ln.startswith('[acceptance-upgrade] '))
    assert 'OP_IMAGE_REPO=op-local' in upgrade
    assert '--image-tag' in upgrade


def test_every_install_names_its_card(full_plan: str) -> None:
    """S8: every install names its card (the two big ones share card 2); without --gpu-plan the installer places the services."""
    for tier, label in (
        ('installs-fresh', 'install'),
        ('install-trt', 'reinstall'),
        ('installs-v070', 'prepare'),
    ):
        line = next(ln for ln in command_lines(full_plan) if ln.startswith(f'[{tier}] {label}:'))
        assert '--gpu-plan' in line.replace('\\', '') or 'gpu-plan' in line, tier


def test_the_v070_install_uses_the_footprint_its_installer_can_start(full_plan: str) -> None:
    """0.7.0 cannot start its home footprints: docker-compose.home.yml caps api-py at 1g (tiny) or 1536m
    (small) under the base file's 2g reservation, which Docker refuses ("Minimum memory limit can not be
    less than memory reservation limit"), and tiny's micro TensorRT target builds faces, PE and the
    identity-text detector with opt batch above max batch 4. Its `standard` footprint (what its `auto`
    picks on this host) with the `standard` GPU profile starts and keeps the shared card bounded."""
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[installs-v070] prepare:'))
    line = line.replace('\\', '')
    assert '--footprint standard' in line
    assert '--profile standard' in line
    assert '--footprint tiny' not in line
    assert '--footprint small' not in line


def test_each_install_and_stack_gets_an_owner_key_from_a_stage_not_from_the_inputs(
    full_plan: str,
) -> None:
    """B8: one OP_API_KEY input cannot belong to installs the round creates itself."""
    for tier in TIERS:
        needs = tier.get('needs', [])
        assert 'input:OP_API_KEY' not in needs, tier['name']
        if tier['name'].startswith('py-live'):
            assert any(n.startswith('owner-key:') for n in needs), tier['name']
        if tier['name'] != 'install-trt':
            for need in needs:
                if need.startswith('install:'):
                    assert f'owner-key:{need.removeprefix("install:")}' in needs, tier['name']
    assert 'round_owner_key.py --base-url http://127.0.0.1:' in full_plan
    assert 'OP_API_KEY=' not in re.sub(r'OP_API_KEY="\\?\$', '', full_plan.replace('\\', ''))


def test_the_differential_tier_sends_each_stacks_key(full_plan: str) -> None:
    """B10: two stacks that both answer 401 agree."""
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[py-differential] pytest:'))
    assert 'OP_DIFF_REFERENCE_KEY' in line
    assert 'OP_DIFF_CANDIDATE_KEY' in line


def test_the_differential_tier_compares_the_live_stacks_python_api_with_its_front(
    sandbox: Path,
) -> None:
    """RR5 audit C4: the runner compares one build's Python API (reference) with its Rust front (candidate)
    (tests/differential/runner.py: `--reference http://127.0.0.1:4603 --candidate http://127.0.0.1:4613`), and 0.7.0
    against 0.8.0 differs in 91 response schemas and in data. The tier runs on op-r3-live, which publishes the Python API
    on loopback in its own port block (compose.py-api.yml, base + 3), reads only (GET, one database behind both) and
    needs neither install."""
    tier = next(t for t in TIERS if t['name'] == 'py-differential')
    assert tier['round'] == 'stack-live'
    assert tier['needs'] == ['images', 'harness:op-r3-live', 'owner-key:op-r3-live']
    out = run_round(
        sandbox, '--dry-run', '--only', 'py-live-serial,py-differential', check_returncode=True
    ).stdout
    order = [
        ln.split(' (')[0] for ln in out.splitlines() if ln.startswith(('== stage ', '== tier '))
    ]
    assert order == [
        '== stage stack-live-up',
        '== stage stack-live-key',
        '== tier py-live-serial',
        '== tier py-differential',
        '== stage stack-live-down',
    ]
    lines = [ln.replace('\\', '') for ln in command_lines(out)]
    up = next(ln for ln in lines if ln.startswith('[stack-live-up] up'))
    serial = next(ln for ln in lines if ln.startswith('[py-live-serial] pytest'))
    run = next(ln for ln in lines if ln.startswith('[py-differential] pytest'))
    # every compose call of the live tests names the overlay too, or a recreate drops the published port
    for line in (up, serial):
        assert 'VERIFY_COMPOSE_OVERLAYS=compose.py-api.yml ' in line
        assert ' VERIFY_PY_API_PORT=14763' in line
    assert (
        'OP_DIFF_REFERENCE_URL=http://127.0.0.1:14763 OP_DIFF_CANDIDATE_URL=http://127.0.0.1:14761 '
        in run
    )
    assert 'OP_DIFF_METHODS=GET ' in run
    key = re.findall(r'OP_DIFF_(?:REFERENCE|CANDIDATE)_KEY="\$\(< (\S+)\)"', run)
    assert len(key) == 2
    assert key[0] == key[1]
    assert key[0].endswith('/keys/op-r3-live/owner.key')
    assert 'installs-' not in out


def test_db_scale_runs_on_its_own_track_within_the_sum_of_the_gates_part_bounds(
    full_plan: str,
) -> None:
    """S7: eight hours on the database track held phase 2 for the whole run, and 28,800 s is below 32,700 s."""
    assert next(t for t in TIERS if t['name'] == 'db-scale')['round'] == 'scale'
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[db-scale] gate:'))
    found = re.search(r'--kill-after=60 (\d+) ', line)
    assert found is not None
    bound = int(found.group(1))
    parts = (7200, 14400, 3600, 7200)
    assert bound >= sum(parts)
    core = (SCRIPTS / 'lib' / 'round_core.sh').read_text(encoding='utf-8')
    assert re.search(r'^DETACHED_TRACKS=\(scale mac\)', core, re.MULTILINE)


def test_db_scale_starts_its_own_migrated_database_and_reads_no_input_for_it(
    full_plan: str,
) -> None:
    """The round brings up postgres and db-migrate of the harness (project op-r3-scale), publishes postgres on the
    port the preflight picked, and points the gate at it by the variables DatabaseSettings reads."""
    tier = next(t for t in TIERS if t['name'] == 'db-scale')
    assert not [n for n in tier['needs'] if n.startswith('input:')]
    assert 'harness:op-r3-scale' in tier['needs']
    assert 'OP_R3_SCALE_DATABASE_URL' not in full_plan
    up = next(ln for ln in command_lines(full_plan) if ln.startswith('[stack-scale-up] up:'))
    assert 'compose.scale-db.yml' in up
    assert 'VERIFY_POSTGRES_PORT=14790' in up
    assert 'up -d --no-build --wait --wait-timeout 1800 postgres ||' in up
    # a one-shot service that exits 0 is not a service `up --wait` can wait for: db-migrate runs on its own and its
    # exit code is the step's
    assert '--exit-code-from db-migrate db-migrate' in up
    assert '--wait --wait-timeout 1800 postgres db-migrate' not in up
    assert 'ps -a' in up
    assert 'logs --no-color --tail 100 postgres' in up
    gate = next(ln for ln in command_lines(full_plan) if ln.startswith('[db-scale] gate:'))
    flat = gate.replace('\\', '')
    for name in (
        'OP_DB_HOST=127.0.0.1',
        'OP_DB_PORT=14790',
        'OP_DB_SUPER_PASSWORD_FILE=',
        'OP_TEST_DATABASE_URL=',
    ):
        assert name in flat
    assert 'op-r3-scale/secrets/postgres/super_password' in flat
    stacks = (SCRIPTS / 'lib' / 'round_stacks.sh').read_text(encoding='utf-8')
    assert stacks.index('register_down "$name"') < stacks.index('step_sh up 5400')


def test_the_scale_database_overlay_publishes_postgres_on_loopback_from_the_round_image() -> None:
    overlay = (REPO / 'docker' / 'test' / 'compose.scale-db.yml').read_text(encoding='utf-8')
    assert '127.0.0.1:${VERIFY_POSTGRES_PORT:?' in overlay
    assert 'image:' not in overlay, 'the image comes from compose.built.yml'


def test_rust_stack_writes_the_python_answers_from_its_own_engine(full_plan: str) -> None:
    tier = next(t for t in TIERS if t['name'] == 'rust-stack')
    assert 'input:OP_R1E_EXPECTED' not in tier['needs']
    assert 'input:OP_R1E_LIST' in tier['needs']
    line = next(ln for ln in command_lines(full_plan) if ln.startswith('[rust-stack] nextest:'))
    flat = line.replace('\\', '')
    assert flat.index('frame_engine_client_answers.py') < flat.index('cargo nextest')
    assert 'r1e_expected.jsonl' in flat
    assert '--url $addr' in flat


def test_the_gate_script_bounds_are_the_ones_the_round_sums() -> None:
    gate = (REPO / 'scripts' / 'validation' / 'ch2_gate.sh').read_text(encoding='utf-8')
    found = re.search(
        r'DEFAULT_TIMEOUT=\(\[seed\]=(\d+) \[rebuild\]=(\d+) \[load\]=(\d+) \[plans\]=(\d+)\)',
        gate,
    )
    assert found
    assert tuple(map(int, found.groups())) == (7200, 14400, 3600, 7200)


def test_every_stack_and_install_is_taken_down_by_a_recipe_the_round_wrote_before_it_started(
    full_plan: str,
) -> None:
    """S1 and S2: the exit trap and phase 4 run the same recipes, so a failed `up` or an interrupt leaves nothing."""
    for name in ('op-r3-live', 'op-r3-s3', 'op-r3-gpu', 'inst-op-r3-v070', 'inst-op-r3-inst'):
        assert f'[cleanup] down-{name}:' in full_plan
    assert '[cleanup] down-op-r3-scale:' in full_plan
    core = (SCRIPTS / 'lib' / 'round_core.sh').read_text(encoding='utf-8')
    assert 'register_down()' in core
    stacks = (SCRIPTS / 'lib' / 'round_stacks.sh').read_text(encoding='utf-8')
    assert stacks.index('register_down "$name"') < stacks.index('step_sh up 5400')


def test_help_names_the_preflight(sandbox: Path) -> None:
    assert '--preflight' in run_round(sandbox, '--help', check_returncode=True).stdout


def test_a_playwright_tier_records_its_ids(full_plan: str) -> None:
    for tier in ('fe-e2e', 'fe-live', 'fe-live-writes', 'fe-ui-acceptance'):
        assert any(
            '] collect-ids:' in ln and 'frontend/e2e/.venv' in ln
            for ln in plan_lines(full_plan, tier)
        ), tier


def test_the_second_stage_of_the_ui_acceptance_run_finds_what_the_first_wrote(
    full_plan: str,
) -> None:
    """S6: the apply stage re-runs the tier, and the first stage's report must survive its clean-up."""
    core = (SCRIPTS / 'lib' / 'round_core.sh').read_text(encoding='utf-8')
    assert 'fe-ui-acceptance && $UI_STAGE == apply' in core
    install = (SCRIPTS / 'lib' / 'round_install.sh').read_text(encoding='utf-8')
    assert '.keep-installs' in install


# -- round_junit.py: the acceptance report as JUnit ---------------------------------------------------------------


def test_an_acceptance_report_becomes_one_case_per_phase_and_a_skip_stays_a_skip(
    tmp_path: Path,
) -> None:
    report = tmp_path / 'acceptance.json'
    report.write_text(
        '{"phases": ['
        '{"name": "health", "status": "pass", "seconds": 1.5, "message": "ok"},'
        '{"name": "video", "status": "skip", "seconds": 0, "message": "no --video-dir"},'
        '{"name": "train", "status": "fail", "seconds": 9, "message": "no model"},'
        '{"name": "upgrade_seed", "status": "skip", "seconds": 0, "message": "not an upgrade"}'
        ']}'
    )
    out = tmp_path / 'acceptance.xml'
    done = junit(
        '--out',
        str(out),
        '--suite',
        'acceptance',
        '--acceptance',
        str(report),
        '--omit',
        'upgrade_seed',
    )
    assert done.returncode == 0, done.stderr
    root = ET.parse(out).getroot()
    outcomes = {c.get('name'): [child.tag for child in c] for c in root.iter('testcase')}
    assert outcomes == {'health': [], 'video': ['skipped'], 'train': ['failure']}
    assert root.get('tests') == '3'
    assert root.get('failures') == '1'


def test_a_report_that_is_not_there_is_a_misuse_not_a_crash(tmp_path: Path) -> None:
    done = junit(
        '--out',
        str(tmp_path / 'x.xml'),
        '--suite',
        't',
        '--acceptance',
        str(tmp_path / 'none.json'),
    )
    assert done.returncode == 2
    assert 'unreadable' in done.stderr


def test_a_missing_file_to_merge_is_a_misuse_not_a_crash(tmp_path: Path) -> None:
    """The ios-screens tier merges two files; a traceback there left the tier without a file and without a reason."""
    done = junit(
        '--out', str(tmp_path / 'x.xml'), '--suite', 't', '--merge', str(tmp_path / 'gone.xml')
    )
    assert done.returncode == 2
    assert 'missing or unreadable' in done.stderr


def test_every_step_that_runs_the_0_7_0_release_drops_the_rounds_secrets_folder(
    full_plan: str,
) -> None:
    """0.7.0's installer and CLI hand the shell's OP_SECRETS_DIR to compose; the round's points at the main
    checkout's secrets, so the 0.7.0 install mounted those (RR4: compose up failed on the missing secrets/tls, and
    the owner key's `user setup-link` printed no link). Every step that runs its installer or its own CLI drops it."""
    lines = [
        line
        for line in command_lines(full_plan)
        if '--upgrade-from v0.7.0' in line or '/inst/v070/openprocessor' in line
    ]
    assert any('setup-link' in line for line in lines)
    for line in lines:
        assert '-u OP_SECRETS_DIR' in line, line


def _flag(line: str, name: str) -> str:
    words = line.replace('\\', '').split()
    return words[words.index(name) + 1]


def test_the_fresh_install_has_the_workspace_tiers_its_tiers_use(full_plan: str) -> None:
    """RR4: a library-only install refuses a workspace (409 project_tiers_off), so the acceptance run, the
    label-and-train walk and the workspace screens failed. The tiers are on from the install; the wheel example's
    second installer run adds the segmenter and drops none of them (INSTALLATION.md "Library, projects, or both")."""
    install = next(ln for ln in plan_lines(full_plan, 'installs-fresh') if '] install:' in ln)
    tiers = set(_flag(install, '--tiers').split(','))
    assert {'core', 'cropwright', 'curation', 'vlm', 'trainer'} <= tiers
    widen = next(ln for ln in plan_lines(full_plan, 'example-wheel') if '] add-tiers:' in ln)
    assert set(_flag(widen, '--tiers').split(',')) == tiers | {'segmenter'}


def test_every_service_of_the_fresh_install_and_its_training_sit_on_its_card(
    full_plan: str,
) -> None:
    """Plan 21: GPU 2 is the installs' card. A --gpu-plan naming the engine alone lets the installer place the VLM
    and the trainer elsewhere, and the acceptance run trains on GPU 0 unless told otherwise."""
    for tier, label in (
        ('installs-fresh', 'install'),
        ('install-trt', 'reinstall'),
        ('example-wheel', 'add-tiers'),
    ):
        line = next(ln for ln in plan_lines(full_plan, tier) if f'] {label}:' in ln)
        plan = dict(kv.split('=') for kv in _flag(line, '--gpu-plan').split(','))
        assert plan == {'engine': '2', 'segmenter': '2', 'vlm': '2', 'trainer': '2'}, tier
    acceptance = next(ln for ln in plan_lines(full_plan, 'acceptance') if '] acceptance:' in ln)
    assert _flag(acceptance, '--train-gpu') == '2'


def test_the_browser_tiers_trust_the_installs_own_authority(full_plan: str) -> None:
    """RR4: every fe-live, fe-live-writes and fe-ui-acceptance test stopped at CERTIFICATE_VERIFY_FAILED on the
    install's https Cropwright. The install signs it with its own authority, secrets/tls-ca/ca.pem
    (INSTALLATION.md); Python's ssl trusts it through SSL_CERT_FILE, Playwright's Node driver through
    NODE_EXTRA_CA_CERTS, the accounts kit through --ca-file. Verification is never turned off."""
    ca = '/inst/fresh/secrets/tls-ca/ca.pem'
    steps = {
        'fe-live': 'pytest',
        'fe-live-writes': 'pytest',
        'fe-ui-acceptance': 'prepare',
        'fe-passkeys': 'accounts-kit',
    }
    lines = [
        ln
        for tier, label in steps.items()
        for ln in plan_lines(full_plan, tier)
        if f'] {label}:' in ln
    ]
    lines += [ln for ln in plan_lines(full_plan, 'fe-ui-acceptance') if '] apply:' in ln]
    assert len(lines) == 5
    for line in lines:
        plain = line.replace('\\', '')
        for name in ('SSL_CERT_FILE', 'NODE_EXTRA_CA_CERTS'):
            assert f'{name}=' in plain, (name, line)
            assert plain.split(f'{name}=')[1].split()[0].endswith(ca), (name, line)
        assert 'insecure' not in plain, line
    kit = next(ln for ln in lines if '] accounts-kit:' in ln).replace('\\', '')
    assert _flag(kit, '--ca-file').endswith(ca)


def test_the_upgraded_0_7_0_install_has_a_vlm_and_a_trainer_on_its_own_card(full_plan: str) -> None:
    """L2: the upgrade keeps the tiers of the 0.7.0 install, and the acceptance run after it labels with the VLM
    and trains, so the 0.7.0 install has those tiers. L3: the upgrade kept 0.7.0's services on its card only if it
    says so; the round's bundle arguments used to name the fresh install's card."""
    prepare = next(ln for ln in plan_lines(full_plan, 'installs-v070') if '] prepare:' in ln)
    old = prepare.replace('\\', '').split('--old-install-args ')[1]
    assert set(_flag(old, '--tiers').split(',')) >= {'core', 'curation', 'vlm', 'trainer'}
    assert _flag(old, '--gpu-plan') == 'triton=2,vlm=2,trainer=2'
    upgrade = next(
        ln for ln in plan_lines(full_plan, 'acceptance-upgrade') if '] acceptance:' in ln
    )
    args = upgrade.replace('\\', '').split('--installer-args ')[1]
    assert _flag(args, '--gpu-plan').strip('\'"') == 'engine=2,vlm=2,trainer=2'
    assert _flag(upgrade, '--train-gpu') == '2'


def test_each_ui_acceptance_stage_runs_its_own_test_and_names_the_run_folder(
    full_plan: str,
) -> None:
    """C5: `-m ui_acceptance` alone selects test_prepare and test_apply in each stage, and the test of the
    other stage skips itself (an unlisted skip under the strict gate). C10: the sheets and verdicts live in
    <OP_UI_ACCEPTANCE_DIR>/<OP_UI_ACCEPTANCE_RUN> (ui_acceptance_api.run_config), not in the parent folder."""
    for stage in ('prepare', 'apply'):
        line = next(
            ln for ln in plan_lines(full_plan, 'fe-ui-acceptance') if f'] {stage}:' in ln
        ).replace('\\', '')
        assert f'e2e/live/test_ui_label_train.py::test_{stage}' in line, line
        other = 'apply' if stage == 'prepare' else 'prepare'
        assert f'::test_{other}' not in line
        assert 'OP_UI_ACCEPTANCE_RUN=round3' in line
        name = re.search(r'OP_UI_ACCEPTANCE_RUN=(\S+)', line)
        assert name is not None
        assert re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,40}', name.group(1)), name.group(1)
    install = (SCRIPTS / 'lib' / 'round_install.sh').read_text(encoding='utf-8')
    assert 'sheets in $run/round3/pending' in install
    assert 'into $run/round3/verdicts' in install


def _omit(base: str, inputs: dict[str, str]) -> set[str]:
    script = (
        f'source {SCRIPTS}/lib/round_install.sh; declare -A INPUT_VALUES=(); '
        + ''.join(f'INPUT_VALUES[{k}]={v}; ' for k, v in inputs.items())
        + 'input_value() { printf "%s" "${INPUT_VALUES[$1]:-}"; }; '
        + f'_acceptance_omit {base}'
    )
    done = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    return set(done.stdout.split(','))


def test_the_12_gb_install_asks_for_no_local_vlm_and_labels_without_one(full_plan: str) -> None:
    """No catalog VLM fits a 12 GB card: the installer refuses the tier there."""
    install = next(ln for ln in plan_lines(full_plan, 'installs-small') if '] install:' in ln)
    assert 'vlm' not in _flag(install, '--tiers')
    assert 'vlm=' not in _flag(install, '--gpu-plan')
    run = next(ln for ln in plan_lines(full_plan, 'acceptance-small') if '] acceptance:' in ln)
    assert '--skip vlm_label' in run.replace('\\', '')
    assert '--vlm-switch-id' not in run
    assert '--vlm-live' not in run


def test_an_acceptance_tier_leaves_out_the_phases_that_cannot_apply_to_it(full_plan: str) -> None:
    """C3: a phase that skips itself is a skipped case, which the verdict does not accept (NOT MEASURED). The
    phases a tier cannot run are left out by name: the ingest routes the run does not take, and the phases
    whose round input is unset. The upgrade checks the layout a 0.7.0 standard install lands on (scale)."""
    assert _omit('installer_uninstall', {}) == {
        'installer_uninstall', 'ingest', 'ingest_folder', 'video', 'vlm_switch', 'vlm_live',
    }  # fmt: skip
    given = {'OP_R3_VIDEO_DIR': '/v', 'OP_R3_VLM_ID': 'qwen'}
    assert _omit('installer_uninstall', given) == {'installer_uninstall', 'ingest', 'ingest_folder'}
    install = (SCRIPTS / 'lib' / 'round_install.sh').read_text(encoding='utf-8')
    assert '"$(_acceptance_omit "$omit")"' in install
    assert '"$(_acceptance_omit installer_uninstall)"' in install
    upgrade = next(
        ln for ln in plan_lines(full_plan, 'acceptance-upgrade') if '] acceptance:' in ln
    )
    assert _flag(upgrade, '--layout') == 'scale'


def test_the_preflight_refuses_a_volume_an_earlier_round_left(tmp_path: Path) -> None:
    """L1: RR4's install volumes outlived their containers, and an install of the same project name mounts them
    (an old database whose passwords are not the new secrets). Containers and volumes of op-r3-* projects that
    this round did not start are refused; the round's own (a recipe in --out) and other projects are not."""
    bindir, out = tmp_path / 'bin', tmp_path / 'out'
    (out / '.down').mkdir(parents=True)
    (out / '.down' / 'inst-op-r3-inst.sh').write_text('true\n')
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text(
        '#!/bin/bash\n'
        'case "$1" in\n'
        '  ps) printf "%s\\n" other-project ;;\n'
        '  volume) printf "%s\\n" op-r3-v070 op-r3-v070 op-r3-inst other-project "" ;;\n'
        'esac\n'
    )
    docker.chmod(0o755)
    done = subprocess.run(
        [
            'bash',
            '-c',
            f'source {SCRIPTS}/lib/round_preflight.sh; pf_no_strays; echo "fails=$PREFLIGHT_FAILS"',
        ],
        env={**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}', 'OUT': str(out)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == 'fails=1', done.stderr
    assert 'a volume of compose project op-r3-v070 exists' in done.stderr
    assert 'op-r3-inst' not in done.stderr


def test_the_install_cli_tier_runs_last_on_the_inst_track_against_the_fresh_install(
    full_plan: str,
) -> None:
    """The checkout's command line refuses the harness project, so the backup tests run against the round's install,
    after install-trt (a backup holds the library's maintenance state)."""
    headers = tier_headers(full_plan)
    assert headers.index('py-install-cli') == headers.index('install-trt') + 1
    assert headers.index('py-install-cli') > headers.index('fe-ui-acceptance')
    line = next(ln for ln in plan_lines(full_plan, 'py-install-cli') if '] pytest:' in ln)
    plain = line.replace('\\', '')
    assert 'OP_TEST_INSTALL_DIR=' in plain
    assert plain.split('OP_TEST_INSTALL_DIR=')[1].split()[0].endswith('/inst/fresh')
    assert 'tests/install' in plain
    # RR11: `backup now|list` go through the API with the caller's key, and the tier passed none
    assert 'export OP_API_KEY="$(< ' in plain
    assert '/keys/op-r3-inst/owner.key' in plain


def test_the_scale_database_comes_up_only_for_the_tier_that_reads_it(sandbox: Path) -> None:
    """RR4 and RR5 brought the scale database up and down on runs without db-scale, on a port nothing had checked."""
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline', check_returncode=True)
    assert 'stack-scale' not in done.stdout
    done = run_round(sandbox, '--dry-run', '--only', 'db-scale', check_returncode=True)
    assert '== stage stack-scale-up' in done.stdout
    assert '== stage stack-scale-down' in done.stdout


def test_the_browser_tiers_sign_the_browser_in_as_the_owner_the_round_made(full_plan: str) -> None:
    """A browser cannot send a key: with only OP_API_KEY every page of fe-live, fe-live-writes and both
    fe-ui-acceptance stages opened on the sign-in screen. The login is the owner of keys/op-r3-inst (the e-mail
    read from its file when the step runs, the password by its path), beside the key of the plain HTTP calls."""
    steps = [('fe-live', 'pytest'), ('fe-live-writes', 'pytest')]
    steps += [('fe-ui-acceptance', 'prepare'), ('fe-ui-acceptance', 'apply')]
    for tier, label in steps:
        line = next(ln for ln in plan_lines(full_plan, tier) if f'] {label}:' in ln)
        plain = line.replace('\\', '')
        assert 'OP_LIVE_OWNER_EMAIL="$(< ' in plain, line
        assert (
            plain.split('OP_LIVE_OWNER_EMAIL="$(< ')[1]
            .split(')')[0]
            .endswith('/keys/op-r3-inst/owner.email')
        ), line
        assert (
            plain.split('OP_LIVE_OWNER_PASSWORD_FILE=')[1]
            .split()[0]
            .endswith('/keys/op-r3-inst/owner.password;')
        ), line
        assert 'OP_API_KEY="$(< ' in plain, line


def test_the_passkey_tier_takes_its_junit_file_from_the_one_the_kit_writes(full_plan: str) -> None:
    """The kit starts the browser test with its own --junitxml (<work>/passkeys_junit.xml) and pytest takes the
    later of two: a --junitxml in PYTEST_ADDOPTS never wrote the tier's file, so the verdict read NOT RUN."""
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, 'fe-passkeys')]
    assert not [ln for ln in lines if 'PYTEST_ADDOPTS' in ln]
    kit = next(ln for ln in lines if '] accounts-kit:' in ln)
    work = _flag(kit, '--work')
    copy = next(ln for ln in lines if '] junit:' in ln)
    assert f' cp {work}/passkeys_junit.xml ' in copy
    assert copy.rstrip().endswith('/fe-passkeys.xml')
    assert lines.index(copy) > lines.index(kit)


def _link_shared(root: Path, main: Path) -> subprocess.CompletedProcess[str]:
    """`pf_link_shared` of a checkout at `root` whose main checkout is `main`, with every tier selected."""
    script = (
        f'source {SCRIPTS}/lib/round_preflight.sh; pf_tier_selected_any() {{ return 0; }}; '
        'pf_link_shared; echo "fails=$PREFLIGHT_FAILS"'
    )
    env = {**os.environ, 'ROOT': str(root), 'MAIN_ROOT': str(main), 'PY': '/bin/true'}
    return subprocess.run(
        ['bash', '-c', script], env=env, capture_output=True, text=True, check=True
    )


def test_the_writes_tier_gets_the_public_sample_photo_of_the_main_checkout(tmp_path: Path) -> None:
    """frontend/e2e/live/test_writes.py uploads test_images/coco/000000001584.jpg, which is git-ignored (COCO photos
    are never committed): a worktree links the folder like the other shared inputs, and a host without it is told
    the documented command before any install starts, not by four failed tests hours later."""
    root, main = tmp_path / 'wt', tmp_path / 'main'
    shared = ('frontend/node_modules', 'frontend/e2e/.venv', 'docs-site/node_modules')
    for rel in (*shared, 'data/samples/coco_va'):
        (main / rel).mkdir(parents=True)
    root.mkdir()
    done = _link_shared(root, main)
    assert done.stdout.strip() == 'fails=1', done.stderr
    assert 'test_images/coco is missing' in done.stderr
    assert 'make download-test-images' in done.stderr
    (main / 'test_images' / 'coco').mkdir(parents=True)
    (main / 'test_images' / 'coco' / '000000001584.jpg').write_bytes(b'jpeg')
    done = _link_shared(root, main)
    assert done.stdout.strip() == 'fails=0', done.stderr
    assert (root / 'test_images' / 'coco' / '000000001584.jpg').read_bytes() == b'jpeg'
    assert (root / 'test_images' / 'coco').is_symlink()


def test_the_wheel_example_checks_its_evaluator_runs_and_has_time_for_its_own_waits(
    full_plan: str,
) -> None:
    """RR4: the evaluator step exited 0 and started nothing, and the example then waited ten minutes for a bake-off
    no worker read. The step fails at once when no evaluator container runs. The example's own bounds (two drains
    of 900 s, a training run of 900 s, a promotion of 600 s and a bake-off of 600 s) add up to more than 1800 s."""
    lines = [ln.replace('\\', '') for ln in plan_lines(full_plan, 'example-wheel')]
    evaluator = next(ln for ln in lines if '] evaluator:' in ln)
    assert 'openprocessor curation up curation-evaluator' in evaluator
    assert 'docker ps -q' in evaluator
    assert 'label=com.docker.compose.project=op-r3-inst' in evaluator
    assert 'label=com.docker.compose.service=curation-evaluator' in evaluator
    example = next(ln for ln in lines if '] wheel-example:' in ln)
    found = re.search(r'--kill-after=60 (\d+) ', example)
    assert found is not None
    assert int(found.group(1)) >= 900 * 2 + 900 + 600 + 600


def _install_lines(sandbox: Path, *args: str) -> dict[str, str]:
    """The installer runs of a dry round, by `<stage or tier> <step>`."""
    done = run_round(sandbox, '--dry-run', *args, check_returncode=True)
    wanted = {
        'installs-v070 prepare': '[installs-v070] prepare:',
        'installs-fresh install': '[installs-fresh] install:',
        'example-wheel add-tiers': '[example-wheel] add-tiers:',
        'install-trt reinstall': '[install-trt] reinstall:',
    }
    lines = [ln.replace('\\', '') for ln in command_lines(done.stdout)]
    return {name: next(ln for ln in lines if ln.startswith(head)) for name, head in wanted.items()}


def test_only_the_fresh_install_keeps_its_model_downloads_in_the_cache_the_inputs_name(
    sandbox: Path, tmp_path: Path
) -> None:
    """The fresh install puts the hub cache, the vLLM cache and the source weights in the host folder
    OP_R3_MODEL_CACHE names (--model-cache, INSTALLATION.md "One folder for the model files"), so a round does
    not download them again. The 0.7.0 install gets none: with a cache its ./pytorch_models would not be a folder
    of the install, and the upgrade would no longer prove that it moves to ./cache."""
    cache = tmp_path / 'model-cache'
    cache.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_R3_MODEL_CACHE={cache}\n')
    lines = _install_lines(sandbox, '--inputs', str(inputs))
    for name, line in lines.items():
        if name.startswith('installs-v070'):
            assert '--model-cache' not in line, name
        else:
            assert f'--model-cache {cache}/fresh' in line, name
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    assert 'weights-reset' not in plan
    for name, line in _install_lines(sandbox).items():
        assert '--model-cache' not in line, name


def _stage_lines(plan: str, stage: str) -> list[str]:
    return [ln.replace('\\', '') for ln in command_lines(plan) if ln.startswith(f'[{stage}] ')]


def test_the_fresh_install_is_seeded_with_public_data_before_the_browser_tiers(
    full_plan: str,
) -> None:
    """The acceptance run deletes what it made, so fe-live and fe-live-writes opened an install with no library, no
    clusters and no region profile, and every data test skipped (a failure under strict mode). The seed stage runs
    after the acceptance tier and before both tiers, through the product's own tools and routes."""
    heads = [ln for ln in full_plan.splitlines() if ln.startswith(('== tier ', '== stage '))]
    seed = heads.index('== stage installs-fresh-seed')
    tier = {name: next(i for i, h in enumerate(heads) if h.startswith(f'== tier {name} ')) for name in ('acceptance', 'fe-live', 'fe-live-writes')}  # fmt: skip
    assert tier['acceptance'] < seed < tier['fe-live-writes'] < tier['fe-live']
    steps = _stage_lines(full_plan, 'installs-fresh-seed')
    labels = [ln.split('] ', 1)[1].split(':', 1)[0] for ln in steps]
    assert labels == ['people-library', 'clips', 'workspace', 'documents', 'check']  # fmt: skip
    by_label = dict(zip(labels, steps, strict=True))
    kit = by_label['people-library']
    assert 'scripts/bench/accounts_eval.py' in kit
    assert _flag(kit, '--a-library') == 'r3-lib=/data/seed/library'
    assert _flag(kit, '--b-upload-folder').endswith('/seed-source/library')
    assert kit.rstrip().endswith('/seed/.people-library')
    assert '--row bootstrap' in kit
    assert ') && : > ' in kit
    assert '--project r3-lib --folder /data/seed/clips' in by_label['clips']
    workspace = by_label['workspace']
    assert 'scripts/release/acceptance_run.sh --keep-data --only ' in workspace
    only = _flag(workspace, '--only').split(',')
    assert not {'teardown', 'model_delete', 'train'} & set(only)
    assert {'cluster', 'vlm_label', 'dataset_import', 'combine'} <= set(only)
    assert _flag(workspace, '--project') == 'r3-ws'
    assert _flag(workspace, '--images-dir') == 'data/samples/coco_va'
    assert _flag(by_label['documents'], '--people').endswith('/seed/accounts/state/people.json')
    assert _flag(by_label['documents'], '--workspace') == 'r3-ws'
    assert 'round_seed.py check ' in by_label['check']
    for line in steps:
        assert 'OP_API_KEY="$(< ' in line or 'accounts_eval.py' in line


def test_the_seed_stage_runs_only_for_a_browser_tier_that_reads_it(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'acceptance', check_returncode=True)
    assert 'installs-fresh-seed' not in done.stdout
    done = run_round(sandbox, '--dry-run', '--only', 'fe-live', check_returncode=True)
    assert '== stage installs-fresh-seed' in done.stdout


def test_the_browser_tiers_open_the_seeded_library_and_workspace(full_plan: str) -> None:
    for tier in ('fe-live', 'fe-live-writes'):
        line = next(ln for ln in _stage_lines(full_plan, tier) if '] pytest:' in ln)
        assert ' OP_CROPWRIGHT_LIVE_PROJECT=r3-ws ' in line
        assert ' OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT=r3-lib ' in line


def test_every_installer_run_of_the_fresh_install_mounts_the_seed_folder(sandbox: Path) -> None:
    """The folder exists before the install (Docker makes a missing mount source as an empty folder of root) and a
    later installer run names it again, so the seeded library keeps its files."""
    plan = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    fresh = _stage_lines(plan, 'installs-fresh')
    assert [ln.split('] ', 1)[1].split(':', 1)[0] for ln in fresh] == ['seed-folder', 'install']
    assert ' folder --out ' in fresh[0]
    assert '--photos data/samples/coco_va/images' in fresh[0]
    root = _flag(fresh[0], '--out')
    assert root.endswith('/seed-source')
    lines = _install_lines(sandbox, '--out', str(Path(root).parent))
    del lines['installs-v070 prepare']
    for name, line in lines.items():
        assert _flag(line, '--extra-source-root') == f'seed={root}', name


def test_the_seed_folder_takes_its_person_from_the_face_set_the_inputs_name(
    sandbox: Path, tmp_path: Path
) -> None:
    """COCO's strangers never make a person (three matching faces), so the people screens had no id; the
    optional input OP_R3_SEED_FACES names the public Commons face set the seed takes one person from."""
    faces = tmp_path / 'commons_faces'
    faces.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_R3_SEED_FACES={faces}\n')
    plan = run_round(sandbox, '--dry-run', '--inputs', str(inputs), check_returncode=True).stdout
    folder = next(ln for ln in _stage_lines(plan, 'installs-fresh') if '] seed-folder:' in ln)
    assert _flag(folder, '--faces') == str(faces)
    plan = run_round(sandbox, '--dry-run', check_returncode=True).stdout
    folder = next(ln for ln in _stage_lines(plan, 'installs-fresh') if '] seed-folder:' in ln)
    assert '--faces' not in folder


def test_the_passkey_tier_loads_a_kit_library_for_its_bootstrap_row(full_plan: str) -> None:
    """The row passes only with a kit library loaded; the tier passed none, so the kit exited 1."""
    kit = next(ln for ln in _stage_lines(full_plan, 'fe-passkeys') if '] accounts-kit:' in ln)
    assert _flag(kit, '--a-library') == 'r3-kit=/data/seed/library'


def test_the_engine_stage_runs_once_per_needed_card_before_the_gpu_tiers(
    sandbox: Path, tmp_path: Path
) -> None:
    """Plan 29 moved the engine record to schema 2; the round read stale engines. The round builds them itself,
    for card 2 (rust-gpu-device, by default) and card 1 (py-gpu's stack), after the images and before either tier."""
    models, cache = tmp_path / 'models', tmp_path / 'cache'
    models.mkdir()
    cache.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_TRT_TEST_MODELS={models}\nOP_TRT_TEST_CACHE={cache}\n')
    done = run_round(
        sandbox,
        '--dry-run',
        '--only',
        'rust-gpu-device,py-gpu',
        '--inputs',
        str(inputs),
        check_returncode=True,
    )
    lines = done.stdout.splitlines()
    items = [ln for ln in lines if ln.startswith('== build item ')]
    assert items.index('== build item engines-0') + 1 == items.index('== build item engines-1')
    assert items.index('== build item images') < items.index('== build item engines-0')
    # card 1 runs the real-engine stack: its engines are those of its profile's view of the repository
    for item, card, folder in ((0, 2, f'{models}'), (1, 1, f'{models}-small')):
        row = next(
            ln
            for ln in command_lines(done.stdout)
            if ln.startswith(f'[build-engines-{item}] engines-card-{card}')
        )
        assert f'scripts/test/build_test_engines.sh --card {card} --tag 9.9.9-r3-' in row
        assert f'--models {folder} --cache {cache}' in row
        assert re.search(r'timeout --kill-after=60 [0-9]+ ', row)
    first_tier = min(lines.index(ln) for ln in lines if ln.startswith('== tier '))
    assert lines.index('== build item engines-1') < first_tier


def test_the_engine_stage_cache_defaults_to_the_main_checkout_cache(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'rust-gpu-device', check_returncode=True)
    row = next(ln for ln in command_lines(done.stdout) if ln.startswith('[build-engines-0] '))
    assert f'--cache {sandbox}/cache' in row
    assert 'engines-1' not in done.stdout


def test_no_engine_stage_without_a_tier_that_reads_the_engines(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'py-offline', check_returncode=True)
    assert 'engines' not in done.stdout
    done = run_round(sandbox, '--dry-run', '--only', 'native-parity-real', check_returncode=True)
    assert 'build-engines' not in done.stdout


def test_a_tier_that_reads_the_engines_is_not_run_when_their_build_failed() -> None:
    """A tier names `engines:N`; check_needs reads the marker only a successful build leaves."""
    for tier in ('rust-gpu-device', 'py-gpu', 'py-live-burn', 'rust-stack', 'py-export'):
        needs = next(t for t in TIERS if t['name'] == tier)['needs']
        assert any(n.startswith('engines:') for n in needs), tier
    core = (SCRIPTS / 'lib' / 'round_core.sh').read_text(encoding='utf-8')
    assert 'engines:*)' in core


def _check_needs_of_fe_live(out: Path, inst_base: int) -> str:
    """``check_needs fe-live`` of the real libraries, the install marked up, its API at ``inst_base + 3``."""
    (out / '.up').mkdir(parents=True)
    (out / '.up' / 'op-r3-inst').touch()
    script = f"""
set -u
ROOT={REPO}; OUT={out}; DRY=0
source {SCRIPTS}/lib/round_core.sh
source {SCRIPTS}/lib/round_install.sh
tier_get() {{ [[ $2 == needs ]] && printf 'install:op-r3-inst\\n'; return 0; }}
INST_BASE={inst_base}; INSTALL_READY_RETRIES=0; LAST_TIER=acceptance
check_needs fe-live
"""
    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, timeout=120, check=True
    )
    return done.stdout.strip()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def test_a_tier_after_one_that_left_the_install_down_is_not_run_naming_it(tmp_path: Path) -> None:
    """RR11: the acceptance tier left op-r3-inst down (still marked up); the seed and four browser tiers then ran
    into connection resets and 502s. A tier that needs the install now checks it answers, and says who left it."""
    port = _free_port()  # nothing listens there
    reason = _check_needs_of_fe_live(tmp_path / 'down', port - 3)
    assert reason.startswith(
        f'install:op-r3-inst does not answer http://127.0.0.1:{port}/ready after acceptance'
    )
    assert 'acceptance.log' in reason


def test_a_tier_runs_when_the_install_answers(tmp_path: Path) -> None:
    import http.server
    import threading

    class Ready(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == '/ready' else 404)
            self.end_headers()

        def log_message(self, *_a: object) -> None:
            return

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Ready)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert _check_needs_of_fe_live(tmp_path / 'up', srv.server_address[1] - 3) == ''
    finally:
        srv.shutdown()
        srv.server_close()
