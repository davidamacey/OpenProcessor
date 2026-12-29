"""scripts/bench/engine_speed: the plan files, and the shell scripts run against stand-in tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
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
  kill|start|rm) echo "$*" >> "$FAKE_LOG.lifecycle" ;;
  container) echo engine_speed ;;
  inspect) case "$*" in *.Id*) echo box ;; *) echo 'true healthy' ;; esac ;;
  *) exit 1 ;;
esac
"""
# Writes the row the real client writes. The row whose label holds $FAKE_BAD goes wrong as $FAKE_HOW says.
FAKE_LOADGEN = """#!/bin/bash
# a binary built before the door has no sign-in flags in its help
if [[ $* == *--help* ]]; then [[ -z ${FAKE_SIGNS:-} ]] || echo '--secret-file <SECRET_FILE>'; exit 0; fi
echo "$*" >> "$FAKE_LOG.loadgen"
out='' label=''
while [[ $# -gt 0 ]]; do
  case $1 in --out) out=$2 ;; --label) label=$2 ;; esac
  shift
done
photos=5 failed=0
if [[ -n ${FAKE_BAD:-} && $label == *"$FAKE_BAD"* ]]; then
  case $FAKE_HOW in
    exit) exit 3 ;;
    failed) failed=2 ;;
    empty) photos=0 ;;
    silent) exit 0 ;;
  esac
fi
[[ -z $out ]] || printf '{"label":"%s","photos":%s,"failed":%s,"failures_by_status":{}}\\n' \\
  "$label" "$photos" "$failed" >> "$out"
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
    (tmp_path / 'cgroup' / 'box').mkdir(parents=True)
    (tmp_path / 'cgroup' / 'box' / 'cpu.stat').write_text('usage_usec 1\n')
    plan_files = tmp_path / 'results' / 'plans'
    plan_files.mkdir()
    for name in ('frame', 'library_full', 'only_pose'):
        (plan_files / f'{name}.json').write_text('{}\n')
    return {
        **os.environ,
        'PATH': f'{tmp_path / "bin"}:{os.environ["PATH"]}',
        'PYTHON': sys.executable,
        'FAKE_LOG': str(tmp_path / 'log'),
        'BENCH_IMAGE': 'img',
        'BENCH_GPU': '0',
        'BENCH_MODELS': str(tmp_path),
        'BENCH_PHOTO_DATA': str(tmp_path),
        'BENCH_VIDEO_DATA': str(tmp_path),
        'BENCH_CGROUP_ROOT': str(tmp_path / 'cgroup'),
        'BENCH_CLIENT_DIR': str(tmp_path / 'clients'),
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


def photo_rows(env: dict[str, str], tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return script(
        env, 'photo_rows.sh', '--tag', 't', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(tmp_path / 'results'), *args,
    )  # fmt: skip


def labels_run(env: dict[str, str]) -> list[str]:
    """The labels the load client was asked for, the warm row left out."""
    return [str(option(call, '--label')) for call in calls(env, 'loadgen')][1:]


def test_only_the_chosen_rows_run_in_the_order_given(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    (tmp_path / 'big.txt').write_text('b.jpg\n')
    for name in ('commons_3mp', 'commons_12mp'):  # a chosen row needs no other list
        (tmp_path / 'results' / 'lists' / f'{name}.txt').unlink()
    done = photo_rows(
        stand_ins, tmp_path, '--extra-list', f'big={tmp_path}/big.txt',
        '--row', 'big:library_full:64', '--row', 'coco_0.3mp:only_pose:1',
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert labels_run(stand_ins) == ['big|library_full|64', 'coco_0.3mp|only_pose|1']
    row = calls(stand_ins, 'loadgen')[1]
    assert option(row, '--in-flight') == '64'
    assert option(row, '--list') == f'{tmp_path}/big.txt'
    assert option(row, '--plan-file') == f'{tmp_path}/results/plans/library_full.json'


@pytest.mark.parametrize(
    ('args', 'why'),
    [
        (('--row', 'nolist:frame:1'), 'no list named nolist'),
        (('--row', 'coco_0.3mp:frame:0'), '--row needs LIST:PLAN:N'),
        (('--row', 'coco_0.3mp:frame'), '--row needs LIST:PLAN:N'),
        (('--row', 'coco_0.3mp:no_such_plan:1'), 'no plan file'),
        (('--short', '--row', 'coco_0.3mp:frame:1'), '--short or --row'),
    ],
)
def test_a_row_that_cannot_run_is_refused_before_anything_starts(
    stand_ins: dict[str, str], tmp_path: Path, args: tuple[str, ...], why: str
) -> None:
    done = photo_rows(stand_ins, tmp_path, *args)
    assert done.returncode == 1
    assert why in done.stderr
    assert not Path(f'{stand_ins["FAKE_LOG"]}.loadgen').exists()


def test_a_dry_run_prints_the_rows_and_touches_nothing(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    done = photo_rows(stand_ins, tmp_path, '--dry-run', '--row', 'coco_0.3mp:only_pose:8')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['row coco_0.3mp|only_pose|8']
    assert not Path(f'{stand_ins["FAKE_LOG"]}.loadgen').exists()
    assert not (tmp_path / 'results' / 'rows').exists()
    full = photo_rows(stand_ins, tmp_path, '--dry-run')
    assert 'row commons_12mp|library_full|8' in full.stdout.splitlines()


@pytest.mark.parametrize('how', ['exit', 'failed', 'empty', 'silent'])
def test_a_failed_row_is_named_and_the_pass_exits_not_zero(
    stand_ins: dict[str, str], tmp_path: Path, how: str
) -> None:
    env = {**stand_ins, 'FAKE_BAD': '|only_pose|', 'FAKE_HOW': how}
    args = ('--row', 'coco_0.3mp:only_pose:8', '--row', 'coco_0.3mp:frame:8')
    done = photo_rows(env, tmp_path, *args)
    assert done.returncode == 1
    assert 'rows failed: coco_0.3mp|only_pose|8' in done.stderr
    assert 'coco_0.3mp|frame|8' not in done.stderr
    assert labels_run(env) == ['coco_0.3mp|only_pose|8', 'coco_0.3mp|frame|8']
    if how in ('failed', 'empty'):
        # the row is in the file, so a second pass skips it: it must not pass for it
        again = photo_rows(env, tmp_path, *args)
        assert again.returncode == 1
        assert 'rows failed: coco_0.3mp|only_pose|8' in again.stderr


def settings_ab(
    env: dict[str, str], tmp_path: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return script(
        env, 'settings_ab.sh', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(tmp_path / 'results'), *args,
    )  # fmt: skip


def test_the_chosen_rows_reach_every_leg(stand_ins: dict[str, str], tmp_path: Path) -> None:
    done = settings_ab(
        stand_ins, tmp_path, '--abba', '1', '--row', 'coco_0.3mp:only_pose:1', 'v=--env X=1'
    )
    assert done.returncode == 0, done.stdout + done.stderr
    ran = [str(option(call, '--label')) for call in calls(stand_ins, 'loadgen')]
    assert ran == ['warm', 'coco_0.3mp|only_pose|1'] * 4


def test_a_leg_with_a_failed_row_fails_the_pass_after_the_base_is_restored(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    env = {**stand_ins, 'FAKE_BAD': '|only_pose|', 'FAKE_HOW': 'exit'}
    done = settings_ab(env, tmp_path, '--row', 'coco_0.3mp:only_pose:1', 'base', 'v=--env X=1')
    assert done.returncode == 1
    assert 'rows failed in: ab_base ab_v' in done.stderr
    assert len(calls(env, 'docker')) == 3  # both variants, then the base engine again


def test_a_settings_dry_run_prints_the_legs_and_starts_no_engine(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    done = settings_ab(
        stand_ins,
        tmp_path,
        '--dry-run',
        '--abba',
        '1',
        '--row',
        'coco_0.3mp:frame:1',
        'v=--env X=1',
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        'leg ab_v_r1_1a []',
        'row coco_0.3mp|frame|1',
        'leg ab_v_r1_2b [--env X=1]',
        'row coco_0.3mp|frame|1',
        'leg ab_v_r1_3b [--env X=1]',
        'row coco_0.3mp|frame|1',
        'leg ab_v_r1_4a []',
        'row coco_0.3mp|frame|1',
    ]
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()
    both = settings_ab(stand_ins, tmp_path, '--dry-run', 'two-engines', 'coco_0.3mp', 'frame', '4')
    assert both.returncode == 0, both.stderr
    assert 'row coco_0.3mp|frame|4|a_of_two' in both.stdout.splitlines()
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()


@pytest.mark.parametrize('how', ['exit', 'failed'])
def test_a_failed_row_of_the_two_engine_test_exits_not_zero(
    stand_ins: dict[str, str], tmp_path: Path, how: str
) -> None:
    env = {**stand_ins, 'FAKE_BAD': 'b_of_two', 'FAKE_HOW': how}
    done = settings_ab(env, tmp_path, 'two-engines', 'coco_0.3mp', 'frame', '4')
    assert done.returncode == 1
    assert 'rows failed: coco_0.3mp|frame|4|b_of_two' in done.stderr


def test_an_older_good_row_does_not_hide_a_failed_two_engine_run(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    args = ('two-engines', 'coco_0.3mp', 'frame', '4')
    assert settings_ab(stand_ins, tmp_path, *args).returncode == 0
    again = settings_ab({**stand_ins, 'FAKE_BAD': 'a_alone', 'FAKE_HOW': 'exit'}, tmp_path, *args)
    assert again.returncode == 1
    assert 'rows failed: coco_0.3mp|frame|4|a_alone' in again.stderr


def test_chosen_rows_are_refused_for_two_engines(stand_ins: dict[str, str], tmp_path: Path) -> None:
    done = settings_ab(
        stand_ins,
        tmp_path,
        '--row',
        'coco_0.3mp:frame:1',
        'two-engines',
        'coco_0.3mp',
        'frame',
        '1',
    )
    assert done.returncode == 1
    assert 'two-engines takes no --row' in done.stderr
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()


def test_a_failed_video_row_is_named_and_the_pass_exits_not_zero(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    python = tmp_path / 'bin' / 'fake-python'
    # the video client fails for one clip set; the line writer of the script is the real interpreter
    python.write_text(
        '#!/bin/bash\n'
        '[[ $1 == -c ]] && exec ' + sys.executable + ' "$@"\n'
        '[[ $* == */hevc10_1080p_2.json* ]] && exit 1\n'
        'echo \'{"value": 1, "unit": "u", "raw": {}}\'\n'
    )
    python.chmod(0o755)
    done = script(
        {**stand_ins, 'PYTHON': str(python)}, 'video_rows.sh', '--tag', 't',
        '--results', str(tmp_path / 'results'),
    )  # fmt: skip
    assert done.returncode == 1
    assert 'rows failed: hevc10_1080p_2|2|default' in done.stderr
    rows = (tmp_path / 'results' / 'video' / 'video_t.jsonl').read_text()
    assert 'h264_720p24_film_x4|4|default' in rows  # the rows after the failed one still ran


# The load client around a restart: the probe (label ``probe``) is not answered $FAKE_DOWN times, the bulk row
# carries $FAKE_BULK_FAILURES, and ``ready`` refuses the model $FAKE_UNREADY.
FAKE_RESTART_LOADGEN = """#!/bin/bash
# a binary built before the door has no sign-in flags in its help
if [[ $* == *--help* ]]; then [[ -z ${FAKE_SIGNS:-} ]] || echo '--secret-file <SECRET_FILE>'; exit 0; fi
echo "$*" >> "$FAKE_LOG.loadgen"
if [[ $1 == ready ]]; then
  [[ -z ${FAKE_UNREADY:-} || $* != *"$FAKE_UNREADY"* ]]
  exit
fi
out='' label=''
while [[ $# -gt 0 ]]; do
  case $1 in --out) out=$2 ;; --label) label=$2 ;; esac
  shift
done
if [[ $label == probe ]]; then
  echo . >> "$FAKE_LOG.probes"
  (( $(wc -l < "$FAKE_LOG.probes") > ${FAKE_DOWN:-0} )) || exit 1
  exit 0
fi
printf '{"label":"%s","photos":900,"failed":7,"failures_by_status":{%s},"window_end_unix_ms":%s}\\n' \\
  "$label" "${FAKE_BULK_FAILURES:-\\"grpc:UNAVAILABLE\\":7}" "$(($(date +%s%3N) + ${FAKE_BULK_LEFT_MS:-600000}))" >> "$out"
"""


@pytest.fixture
def restart(stand_ins: dict[str, str], tmp_path: Path) -> dict[str, str]:
    (tmp_path / 'bin' / 'op-fe-loadgen').write_text(FAKE_RESTART_LOADGEN)
    (tmp_path / 'results' / 'lists' / 'coco_0.3mp.txt').write_text('a.jpg\nb.jpg\n')
    return stand_ins


def restart_time(
    env: dict[str, str], tmp_path: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return script(
        env, 'restart_time.sh', '--tag', 't', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(tmp_path / 'results'), '--lead-s', '0', *args,
    )  # fmt: skip


def restart_rows(tmp_path: Path) -> list[dict[str, Any]]:
    text = (tmp_path / 'results' / 'rows' / 'restart_t.jsonl').read_text()
    return [json.loads(line) for line in text.splitlines()]


def test_a_killed_engine_is_started_again_and_its_first_answer_timed(
    restart: dict[str, str], tmp_path: Path
) -> None:
    env = {**restart, 'FAKE_DOWN': '2'}
    done = restart_time(env, tmp_path, '--repeats', '1')
    assert done.returncode == 0, done.stdout + done.stderr
    assert [call[0] for call in calls(env, 'lifecycle')][:3] == ['rm', 'kill', 'start']
    assert calls(env, 'lifecycle')[1] == ['kill', '-s', 'KILL', 'op-perfbase-frame-engine']
    (row,) = restart_rows(tmp_path)
    assert (row['tag'], row['repeat']) == ('t', 1)
    assert 0 <= row['last_miss_s'] <= row['first_answer_s']
    assert row['full_residency_s'] == row['first_answer_s']  # nothing on demand
    assert row['bulk'] == {
        'photos': 900,
        'failed': 7,
        'failures_by_status': {'grpc:UNAVAILABLE': 7},
    }
    loadgen = calls(env, 'loadgen')
    bulk = next(call for call in loadgen if str(option(call, '--label')).startswith('bulk'))
    assert option(bulk, '--in-flight') == '32'
    assert '--allow-failures' in bulk
    probe = next(call for call in loadgen if option(call, '--label') == 'probe')
    assert Path(str(option(probe, '--list'))).read_text() == 'a.jpg\n'
    assert option(probe, '--in-flight') == '1'
    assert '--allow-failures' not in probe
    assert float(str(option(probe, '--warmup-s'))) > 0  # the client refuses 0
    assert len([call for call in loadgen if option(call, '--label') == 'probe']) == 3


def test_an_on_demand_model_is_timed_to_its_answer_and_asked_if_ready(
    restart: dict[str, str], tmp_path: Path
) -> None:
    plan = tmp_path / 'results' / 'plans' / 'only_pose.json'
    done = restart_time(restart, tmp_path, '--repeats', '2', '--on-demand', f'pose_model={plan}')
    assert done.returncode == 0, done.stdout + done.stderr
    rows = restart_rows(tmp_path)
    assert [row['repeat'] for row in rows] == [1, 2]
    for row in rows:
        assert row['on_demand_s']['pose_model'] >= row['first_answer_s']
        assert row['full_residency_s'] == row['on_demand_s']['pose_model']
    loadgen = calls(restart, 'loadgen')
    assert any(option(call, '--plan-file') == str(plan) for call in loadgen)
    ready = [call for call in loadgen if call[0] == 'ready']
    assert [option(call, '--model') for call in ready] == ['pose_model', 'pose_model']


@pytest.mark.parametrize(
    ('broken', 'args', 'why'),
    [
        ({'FAKE_DOWN': '1000000'}, ('--first-answer-limit-s', '1'), 'no answer within 1 s'),
        ({'FAKE_BULK_FAILURES': '"client:timeout":2'}, (), 'calls hung'),
        ({'FAKE_BULK_LEFT_MS': '-600000'}, (), 'ended before the first answer'),
        (
            {'FAKE_UNREADY': 'pose_model'},
            ('--on-demand', 'pose_model=PLAN'),
            'pose_model is not ready',
        ),
    ],
)
def test_a_failed_repeat_is_named_and_the_pass_exits_not_zero(
    restart: dict[str, str],
    tmp_path: Path,
    broken: dict[str, str],
    args: tuple[str, ...],
    why: str,
) -> None:
    plan = str(tmp_path / 'results' / 'plans' / 'only_pose.json')
    done = restart_time(
        {**restart, **broken}, tmp_path, '--repeats', '1', *(a.replace('PLAN', plan) for a in args)
    )
    assert done.returncode == 1
    assert 'rows failed: restart_t repeat 1' in done.stderr
    assert why in done.stdout


def test_a_restart_dry_run_prints_the_steps_and_touches_nothing(
    restart: dict[str, str], tmp_path: Path
) -> None:
    done = restart_time(restart, tmp_path, '--dry-run', '--env', 'X=1')
    assert done.returncode == 0, done.stderr
    assert 'engine_up.sh up --gpu 0 --env X=1' in done.stdout
    assert 'docker kill -s KILL op-perfbase-frame-engine' in done.stdout
    assert 'docker start op-perfbase-frame-engine' in done.stdout
    for tool in ('docker', 'loadgen', 'lifecycle'):
        assert not Path(f'{restart["FAKE_LOG"]}.{tool}').exists()


def test_the_restart_test_names_its_card(restart: dict[str, str], tmp_path: Path) -> None:
    env = {key: value for key, value in restart.items() if key != 'BENCH_GPU'}
    done = restart_time(env, tmp_path)
    assert done.returncode == 1
    assert '--gpu' in done.stderr
    assert not Path(f'{restart["FAKE_LOG"]}.docker').exists()


def test_the_bench_engine_has_a_door_and_its_operator_clients(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    ran = script(stand_ins, 'engine_up.sh')
    assert ran.returncode == 0, ran.stderr
    command = Path(f'{stand_ins["FAKE_LOG"]}.docker').read_text()
    assert 'OP_FRAME_ENGINE_CLIENTS_FILE=/run/bench-clients/clients.toml' in command

    folder = tmp_path / 'clients'
    assert folder.stat().st_mode & 0o777 == 0o700
    clients = tomllib.loads((folder / 'clients.toml').read_text())['client']
    assert [c['name'] for c in clients] == ['bench-bulk', 'bench-person', 'bench-app']
    assert (folder / 'clients.toml').stat().st_mode & 0o777 == 0o600
    for client in clients:
        assert client['operator'], 'the load client calls ModelInfer'
        secret = folder / client['name']
        assert len(secret.read_bytes()) >= 32
        assert secret.stat().st_mode & 0o777 == 0o600, 'the engine refuses a secret others can read'
        for source, target in ((secret, client['secret_file']), (folder / 'clients.toml', None)):
            assert f'{source}:{target or "/run/bench-clients/clients.toml"}:ro' in command

    first = (folder / 'bench-bulk').read_text()
    assert script(stand_ins, 'engine_up.sh').returncode == 0
    assert (folder / 'bench-bulk').read_text() == first, 'a second engine shares the secret'


@pytest.mark.parametrize('signs', [True, False])
def test_the_rows_sign_when_the_load_client_can(
    stand_ins: dict[str, str], tmp_path: Path, signs: bool
) -> None:
    env = {**stand_ins, 'FAKE_SIGNS': '1' if signs else ''}
    assert script(env, 'engine_up.sh').returncode == 0
    ran = script(
        env, 'photo_rows.sh', '--tag', 't', '--loadgen', str(tmp_path / 'bin/op-fe-loadgen'),
        '--results', str(tmp_path / 'results'), '--short',
    )  # fmt: skip
    assert ran.returncode == 0, ran.stderr
    for call in calls(env, 'loadgen'):
        assert ('--secret-file' in call) is signs
        if signs:
            assert option(call, '--client') == 'bench-bulk'
            assert option(call, '--secret-file') == str(tmp_path / 'clients' / 'bench-bulk')
            assert option(call, '--queue-class') == 'bulk'
