"""scripts/test/build_test_engines.sh: the request lines it sends to the engine build.

A fake ``docker`` on PATH plays both images: the frame engine's ``engines needed --all`` answers one line per model
at the precision its ``-e`` settings ask for, and the export image's build records what it is given. No daemon, no
card.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'test' / 'build_test_engines.sh'
POSE = 'yolo26_small_pose'
DETECTOR = 'yolo26_small_trt'

#: The fake engine: compact JSON lines, as the Rust side writes them.
DOCKER = """#!{python}
import json, os, sys
argv = sys.argv[1:]
settings = dict(argv[i + 1].split('=', 1) for i, a in enumerate(argv) if a == '-e')
if 'FAKE_CALLS' in os.environ:
    with open(os.environ['FAKE_CALLS'], 'a') as handle:
        handle.write(json.dumps(argv) + '\\n')
if 'needed' in argv:
    yolo = settings.get('OP_FRAME_ENGINE_YOLO_PRECISION', 'fp16')
    ocr = settings.get('OP_FRAME_ENGINE_OCR_PRECISION', 'fp32')
    if os.environ.get('FAKE_NEEDED_FAILS') == json.dumps(settings, sort_keys=True):
        sys.exit('the engine could not say')
    rows = [('{pose}', 'yolo', yolo), ('{detector}', 'yolo', yolo), ('paddleocr_det_trt_uint8', 'ppocr', ocr)]
    for model, family, precision in rows:
        print(json.dumps({{'model': model, 'family': family, 'precision': precision}}, separators=(',', ':')))
else:
    with open(os.environ['FAKE_BUILD_STDIN'], 'w') as handle:
        handle.write(sys.stdin.read())
"""


@pytest.fixture
def work(tmp_path: Path) -> Path:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    docker = bin_dir / 'docker'
    docker.write_text(DOCKER.format(python=sys.executable, pose=POSE, detector=DETECTOR))
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    (tmp_path / 'models').mkdir()
    (tmp_path / 'cache' / 'pytorch_models').mkdir(parents=True)
    return tmp_path


def run(work: Path, *extra: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            'bash',
            str(SCRIPT),
            *('--card', '1', '--tag', 't', '--models', str(work / 'models')),
            *('--cache', str(work / 'cache'), *extra),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
        env={**os.environ, 'PATH': f'{work / "bin"}{os.pathsep}{os.environ["PATH"]}', **env},
    )


def asked(text: str) -> set[tuple[str, str]]:
    return {(row['model'], row['precision']) for row in map(json.loads, text.splitlines())}


DEFAULTS = {
    (POSE, 'fp16'),
    (DETECTOR, 'fp16'),
    ('paddleocr_det_trt_uint8', 'fp32'),
    ('paddleocr_det_trt_uint8', 'fp16'),
}


def test_without_the_option_the_two_requests_are_the_ones_printed(work: Path) -> None:
    done = run(work, '--print-needed')
    assert done.returncode == 0, done.stderr
    assert asked(done.stdout) == DEFAULTS


def test_a_named_model_is_asked_a_third_time_at_fp32_and_no_other(work: Path) -> None:
    done = run(work, '--fp32-yolo', POSE, '--print-needed')
    assert done.returncode == 0, done.stderr
    assert asked(done.stdout) == DEFAULTS | {(POSE, 'fp32')}


def test_the_option_repeats(work: Path) -> None:
    done = run(work, '--fp32-yolo', POSE, '--fp32-yolo', DETECTOR, '--print-needed')
    assert done.returncode == 0, done.stderr
    assert asked(done.stdout) == DEFAULTS | {(POSE, 'fp32'), (DETECTOR, 'fp32')}


def test_the_build_is_given_the_fp32_line(work: Path) -> None:
    (work / 'models').mkdir(exist_ok=True)
    for model in subprocess.run(
        ['bash', str(SCRIPT), '--print-models'],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.split():
        folder = work / 'models' / model / '1'
        folder.mkdir(parents=True)
        (folder / 'model.safetensors').write_bytes(b'x')
    sent = work / 'sent.jsonl'
    done = run(work, '--fp32-yolo', POSE, FAKE_BUILD_STDIN=str(sent))
    assert done.returncode == 0, done.stderr
    assert asked(sent.read_text()) == DEFAULTS | {(POSE, 'fp32')}


@pytest.mark.parametrize('name', ['yolo26_smal_pose', 'paddleocr_det_trt_uint8'])
def test_a_name_that_is_no_yolo_model_of_the_request_is_refused(work: Path, name: str) -> None:
    done = run(work, '--fp32-yolo', name, '--print-needed')
    assert done.returncode != 0
    assert name in done.stderr
    assert done.stdout == ''


@pytest.mark.parametrize(
    'failing',
    [{}, {'OP_FRAME_ENGINE_OCR_PRECISION': 'fp16'}, {'OP_FRAME_ENGINE_YOLO_PRECISION': 'fp32'}],
)
def test_a_request_the_engine_cannot_answer_stops_the_script(
    work: Path, failing: dict[str, str]
) -> None:
    """A list made of the answers that did come would build some engines and pass."""
    done = run(
        work,
        '--fp32-yolo',
        POSE,
        '--print-needed',
        FAKE_NEEDED_FAILS=json.dumps(failing, sort_keys=True),
    )
    assert done.returncode != 0
    assert 'could not say' in done.stderr
    assert done.stdout == ''


@pytest.mark.parametrize('named', [False, True])
def test_the_source_checkpoints_come_from_the_named_folder_read_only(
    work: Path, named: bool
) -> None:
    """A model store is read by the weights step and the engine build and written by neither."""
    store = work / 'store' / 'pytorch_models'
    store.mkdir(parents=True)
    calls = work / 'calls.jsonl'
    extra = ('--sources', str(store)) if named else ()
    if named:
        (work / 'cache' / 'pytorch_models').rmdir()

    done = run(work, *extra, FAKE_BUILD_STDIN=str(work / 'sent'), FAKE_CALLS=str(calls))

    assert done.returncode == 0, done.stderr
    mounts = [
        arg
        for line in calls.read_text().splitlines()
        for arg in json.loads(line)
        if arg.endswith(('dst=/app/pytorch_models', 'dst=/app/pytorch_models,readonly'))
    ]
    mount = (
        f'type=bind,src={store},dst=/app/pytorch_models,readonly'
        if named
        else f'type=bind,src={work}/cache/pytorch_models,dst=/app/pytorch_models'
    )
    assert mounts == [mount, mount]


def test_a_named_source_folder_that_is_not_there_is_refused(work: Path) -> None:
    done = run(work, '--sources', str(work / 'nowhere'), '--print-needed')
    assert done.returncode == 2
    assert f'--sources: no folder {work}/nowhere' in done.stderr
    assert not (work / 'nowhere').exists()


def test_help_names_the_option() -> None:
    done = subprocess.run(
        ['bash', str(SCRIPT), '--help'], check=True, capture_output=True, text=True, timeout=60
    )
    assert '--fp32-yolo MODEL' in done.stdout
    assert '--sources DIR' in done.stdout
    assert 'set -euo pipefail' not in done.stdout
