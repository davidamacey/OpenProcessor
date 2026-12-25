"""scripts/bench/engine_speed: the plan files, and the shell scripts run against stand-in tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.domain.frame_engine_wire import parse_plan


ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'scripts' / 'bench' / 'engine_speed'

# The plans of docs/design/v080_rust/33_engine_speed_review/12_yolo_family.md, "The plans to measure".
DETECTOR = {
    'model': 'yolo26_small_trt',
    'input_size': 640,
    'letterbox_fill': 114,
    'suppression': {'conf': 0.25},
}
POSE = {**DETECTOR, 'model': 'yolo26_small_pose'}
YOLO11 = {**DETECTOR, 'model': 'yolov11_small_trt_end2end'}
NEW_PLANS: dict[str, dict[str, Any]] = {
    'only_pose': {'branches': ['pose'], 'pose': POSE},
    'detect_pose': {'branches': ['detect', 'pose'], 'detector': DETECTOR, 'pose': POSE},
    'only_detect_yolo11': {'branches': ['detect'], 'detector': YOLO11},
    'two_detectors': {'branches': ['detect'], 'detector': DETECTOR, 'more_detectors': [YOLO11]},
}
LINE_READER = {
    'model': 'plate_reader',
    'height': 64,
    'width': 128,
    'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
    'pad_char': '_',
}


@pytest.fixture(scope='module')
def plans(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    out = tmp_path_factory.mktemp('plans')
    # in a process of its own: make_plans binds a project and leaves it bound
    subprocess.run([sys.executable, str(KIT / 'make_plans.py'), str(out)], check=True, cwd=ROOT)
    return {path.stem: json.loads(path.read_text()) for path in out.glob('*.json')}


@pytest.mark.parametrize('name', NEW_PLANS)
def test_a_single_task_plan_is_written_as_measured(
    plans: dict[str, dict[str, Any]], name: str
) -> None:
    assert plans[name] == {'version': 1, 'crops': 'none', **NEW_PLANS[name]}


def test_the_plate_reader_plan_reads_one_line_of_the_whole_photo(
    plans: dict[str, dict[str, Any]],
) -> None:
    plan = plans['only_plate_reader']
    assert plan['branches'] == ['ocr']
    assert plan['ocr']['line_reader'] == LINE_READER
    assert (plan['ocr']['max_lines'], plan['ocr']['batch'], plan['ocr']['det_side']) == (1, 16, 736)


def test_the_plan_without_text_is_the_full_plan_without_text(
    plans: dict[str, dict[str, Any]],
) -> None:
    full = dict(plans['library_full'])
    assert 'ocr' in full['branches']
    del full['ocr']
    full['branches'] = [branch for branch in full['branches'] if branch != 'ocr']
    assert plans['library_full_no_ocr'] == full


def test_every_written_plan_is_one_the_engine_accepts(plans: dict[str, dict[str, Any]]) -> None:
    for name, plan in plans.items():
        parse_plan(json.dumps(plan), has_boxes=False)
        assert plan['branches'], name


# A stand-in for docker: nothing to remove, a started engine is healthy at once, `run` is recorded.
FAKE_DOCKER = """#!/bin/bash
case "$1" in
  run) echo "$*" >> "$FAKE_LOG.docker" ;;
  inspect) echo 'true healthy' ;;
  *) exit 1 ;;
esac
"""
FAKE_LOADGEN = """#!/bin/bash
echo "$*" >> "$FAKE_LOG.loadgen"
"""


@pytest.fixture
def stand_ins(tmp_path: Path) -> dict[str, str]:
    """The environment of a run: the stand-in tools first on ``PATH``, and the folders it names."""
    tools = {
        'docker': FAKE_DOCKER,
        'nvidia-smi': '#!/bin/bash\n',
        'curl': '#!/bin/bash\n',
        'op-fe-loadgen': FAKE_LOADGEN,
    }
    (tmp_path / 'bin').mkdir()
    for name, text in tools.items():
        (tmp_path / 'bin' / name).write_text(text)
        (tmp_path / 'bin' / name).chmod(0o755)
    lists = tmp_path / 'results' / 'lists'
    lists.mkdir(parents=True)
    for name in ('coco_0.3mp', 'commons_3mp', 'commons_12mp'):
        (lists / f'{name}.txt').write_text('a.jpg\n')
    (tmp_path / 'cpu.stat').write_text('usage_usec 1\n')
    return {
        **os.environ,
        'PATH': f'{tmp_path / "bin"}:{os.environ["PATH"]}',
        'FAKE_LOG': str(tmp_path / 'log'),
        'BENCH_IMAGE': 'img',
        'BENCH_GPU': '0',
        'BENCH_MODELS': str(tmp_path),
        'BENCH_PHOTO_DATA': str(tmp_path),
        'BENCH_VIDEO_DATA': str(tmp_path),
    }


def script(env: dict[str, str], name: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', str(KIT / name), *args], env=env, capture_output=True, text=True, check=False
    )


def calls(env: dict[str, str], tool: str) -> list[list[str]]:
    return [line.split() for line in Path(f'{env["FAKE_LOG"]}.{tool}').read_text().splitlines()]


def option(call: list[str], name: str) -> str | None:
    return call[call.index(name) + 1] if name in call else None


def test_every_row_writes_its_answers_beside_its_metrics(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    results = tmp_path / 'results'
    done = script(
        stand_ins, 'photo_rows.sh', '--tag', 't', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(results), '--gpu-bus-id', 'b', '--cpu-stat', str(tmp_path / 'cpu.stat'),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    warm, *rows = calls(stand_ins, 'loadgen')
    assert option(warm, '--answers-out') is None
    for call in rows:
        name = str(option(call, '--label')).replace('|', '_')
        assert (
            option(call, '--answers-out') == f'{results}/rows/photos_t.metrics/{name}.answers.jsonl'
        )
    labels = {option(call, '--label') for call in rows}
    for plan in (*NEW_PLANS, 'only_plate_reader'):
        assert f'coco_0.3mp|{plan}|32' in labels


def preload(run: list[str]) -> set[str]:
    values = [a.partition('=')[2] for a in run if a.startswith('OP_FRAME_ENGINE_PRELOAD=')]
    return set(values[-1].split(','))


def test_the_engine_preloads_every_model_a_plan_names(
    stand_ins: dict[str, str], plans: dict[str, dict[str, Any]]
) -> None:
    done = script(stand_ins, 'engine_up.sh', 'up')
    assert done.returncode == 0, done.stderr

    def named(value: Any) -> set[str]:
        if isinstance(value, list):
            return set().union(*map(named, value))
        if not isinstance(value, dict):
            return set()
        keys = ('model', 'detector', 'recogniser', 'landmarker', 'blendshapes')
        own = {value[key] for key in keys if isinstance(value.get(key), str)}
        return own.union(*map(named, value.values()))

    assert named(list(plans.values())) <= preload(calls(stand_ins, 'docker')[0])


def settings_of(run: list[str]) -> list[str]:
    """The test's own settings of one ``docker run``, in order."""
    return [arg for arg in run if arg.startswith(('X=', 'Y='))]


def test_common_options_reach_every_leg_and_the_variant_wins(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    done = script(
        stand_ins, 'settings_ab.sh', '--abba', '1', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(tmp_path / 'results'), '--common', '--env X=rule --env Y=1',
        'v=--env X=apart',
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    base = ['X=rule', 'Y=1']
    variant = [*base, 'X=apart']  # docker takes the last of two
    # four legs, then the engine with no options is left running
    assert [settings_of(run) for run in calls(stand_ins, 'docker')] == [
        base,
        variant,
        variant,
        base,
        [],
    ]


def test_common_options_are_refused_for_two_engines(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    done = script(
        stand_ins, 'settings_ab.sh', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--common', '--env X=1', 'two-engines', 'coco_0.3mp', 'frame', '1',
    )  # fmt: skip
    assert done.returncode != 0
    assert 'two-engines takes no --common' in done.stderr
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()
