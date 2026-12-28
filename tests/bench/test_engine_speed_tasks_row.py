"""scripts/bench/engine_speed/tasks_row: the two tensor models called beside a plan, against a real gRPC
engine stand-in (``tests/clients/_engine_server.py``), and the shell script against stand-in tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import pytest
from tritonclient.grpc import model_config_pb2, service_pb2

from clients import _engine_server as fake
from scripts.bench.engine_speed import tasks_row


if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'scripts' / 'bench' / 'engine_speed'
CLS, OBB = 'yolo26_small_cls', 'yolo26_small_obb'
#: name to (input side, output shape), as S4.3 writes the two configs
TASKS = {CLS: (224, [1000]), OBB: (1024, [300, 7])}


class TaskEngine(fake.Engine):
    """The stand-in engine with the two converted models' own ``config.pbtxt``."""

    @override
    def ModelConfig(self, request: Any, context: Any) -> Any:
        side, out = TASKS[request.name]
        config = model_config_pb2.ModelConfig(name=request.name, max_batch_size=16)
        config.input.add(name='images', data_type=model_config_pb2.TYPE_UINT8, dims=[3, side, side])
        config.output.add(name='output0', data_type=model_config_pb2.TYPE_FP32, dims=out)
        return service_pb2.ModelConfigResponse(config=config)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[fake.Running]:
    for name, (side, out) in TASKS.items():
        monkeypatch.setitem(
            fake.TENSOR_MODELS,
            name,
            {
                'name': name,
                'max_batch_size': 16,
                'inputs': [{'name': 'images', 'datatype': 'UINT8', 'shape': [3, side, side]}],
                'outputs': [{'name': 'output0', 'datatype': 'FP32', 'shape': out}],
            },
        )
    running = fake.Running(TaskEngine(dict.fromkeys(TASKS, 'READY')))
    yield running
    running.stop()


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_each_tensor_model_is_called_with_the_shape_its_config_declares(
    engine: fake.Running, tmp_path: Path
) -> None:
    out = tmp_path / 'calls.jsonl'
    args = [
        'calls',
        '--url',
        engine.url,
        '--model',
        CLS,
        '--model',
        OBB,
        '--out',
        str(out),
        '--once',
    ]
    assert tasks_row.main(args) == 0
    shapes = {r.model_name: list(r.inputs[0].shape) for r in engine.engine.infers}
    assert shapes == {CLS: [1, 3, 224, 224], OBB: [1, 3, 1024, 1024]}
    assert {line['model']: line['ok'] for line in read_lines(out)} == {CLS: True, OBB: True}


def test_a_tensor_call_the_engine_refuses_names_the_model(
    engine: fake.Running, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.engine.states[OBB] = 'UNAVAILABLE'
    args = ['calls', '--url', engine.url, '--model', CLS, '--model', OBB]
    assert tasks_row.main([*args, '--out', str(tmp_path / 'c.jsonl'), '--once']) == 1
    seen = capsys.readouterr().err
    assert OBB in seen
    assert CLS not in seen


def test_the_start_list_is_the_models_of_the_plan_and_the_task_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = tmp_path / 'p.json'
    plan.write_text(json.dumps({'detector': {'model': 'det'}, 'pose': {'model': 'pose'}}))
    assert tasks_row.main(['preload', '--plan-file', str(plan), '--model', CLS]) == 0
    assert capsys.readouterr().out.strip() == f'det,pose,{CLS}'


def table_inputs(
    tmp_path: Path, *, failed: int = 0, obb_mib: int = 700, obb_at: int = 1500
) -> list[str]:
    row = {
        'label': 'coco_0.3mp|detect_pose|32', 'photos': 900, 'failed': failed, 'photos_per_s': 450.0,
        'window_start_unix_ms': 1000, 'window_end_unix_ms': 3000,
    }  # fmt: skip
    (tmp_path / 'rows.jsonl').write_text(json.dumps(row) + '\n')
    calls = [
        {'model': CLS, 'end_unix_ms': 1200, 'ms': 4.0, 'ok': True},
        {'model': CLS, 'end_unix_ms': 2200, 'ms': 6.0, 'ok': True},
        {'model': CLS, 'end_unix_ms': 9000, 'ms': 99.0, 'ok': True},  # after the window
        {'model': OBB, 'end_unix_ms': obb_at, 'ms': 20.0, 'ok': True},
    ]
    (tmp_path / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
    gauges = {'det': 100, CLS: 200, OBB: obb_mib}
    (tmp_path / 'metrics.txt').write_text(
        ''.join(
            f'op_frame_engine_model_device_bytes{{model="{m}"}} {v * 1024 * 1024}\n'
            for m, v in gauges.items()
        )
    )
    return [
        'table', '--rows', str(tmp_path / 'rows.jsonl'), '--label', 'coco_0.3mp|detect_pose|32',
        '--calls', str(tmp_path / 'calls.jsonl'), '--metrics', str(tmp_path / 'metrics.txt'),
        '--models', f'det,{CLS},{OBB}', '--task-model', CLS, '--task-model', OBB,
        '--process-mib', '4200', '--out', str(tmp_path / 'out'),
    ]  # fmt: skip


def test_the_table_has_memory_per_model_and_the_calls_inside_the_window(tmp_path: Path) -> None:
    assert tasks_row.main(table_inputs(tmp_path)) == 0
    table = json.loads((tmp_path / 'out' / 'tasks_row.json').read_text())
    assert table['photos_per_s'] == 450.0
    assert table['process_mib'] == 4200
    assert table['device_mib'] == {'det': 100, CLS: 200, OBB: 700}
    assert table['calls'][CLS] == {'calls': 2, 'per_s': 1.0, 'p50_ms': 5.0}
    assert table['calls'][OBB]['calls'] == 1
    assert f'| {OBB} | 700 |' in (tmp_path / 'out' / 'tasks_row.md').read_text()


@pytest.mark.parametrize(
    ('broken', 'why'),
    [
        ({'failed': 3}, 'failed photos'),
        ({'obb_mib': 0}, f'{OBB} holds no card memory'),
        ({'obb_at': 9999}, f'{OBB} had no call inside the window'),
    ],
)
def test_a_row_that_is_no_result_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], broken: dict[str, int], why: str
) -> None:
    assert tasks_row.main(table_inputs(tmp_path, **broken)) == 1
    err = capsys.readouterr().err
    assert 'row failed: coco_0.3mp|detect_pose|32' in err
    assert why in err


FAKE_TOOLS = {
    'docker': """#!/bin/bash
case "$1" in
  run) echo "$*" >> "$FAKE_LOG.docker" ;;
  inspect) echo 'true healthy' ;;
  top) printf 'PID\\n4321\\n' ;;
  *) exit 1 ;;
esac
""",
    'nvidia-smi': "#!/bin/bash\necho '4321, 5000'\n",
    # the metrics of the stand-in engine
    'curl': '#!/bin/bash\ncat "$FAKE_METRICS"\n',
    'op-fe-loadgen': """#!/bin/bash
echo "$*" >> "$FAKE_LOG.loadgen"
out='' label=''
while [[ $# -gt 0 ]]; do
  case $1 in --out) out=$2 ;; --label) label=$2 ;; esac
  shift
done
from=$(date +%s%3N)
# the window stays open until each task model has ended two more calls, so one began and ended in it
count() { grep -c "\\"$1\\"" "$FAKE_CALLS" 2> /dev/null || true; }
a=$(count yolo26_small_cls) b=$(count yolo26_small_obb)
for _ in $(seq 1 600); do
  (( $(count yolo26_small_cls) >= a + 2 && $(count yolo26_small_obb) >= b + 2 )) && break
  sleep 0.1
done
printf '{"label":"%s","photos":900,"failed":0,"photos_per_s":450.0,"window_start_unix_ms":%s,"window_end_unix_ms":%s}\\n' \\
  "$label" "$from" "$(date +%s%3N)" >> "$out"
""",
}  # fmt: skip


@pytest.fixture
def stand_ins(tmp_path: Path, engine: fake.Running) -> dict[str, str]:
    (tmp_path / 'bin').mkdir()
    for name, text in FAKE_TOOLS.items():
        (tmp_path / 'bin' / name).write_text(text)
        (tmp_path / 'bin' / name).chmod(0o755)
    for name in TASKS:
        (tmp_path / 'tasks' / name / '1').mkdir(parents=True)
        (tmp_path / 'tasks' / name / 'config.pbtxt').write_text('name: "x"\n')
    for folder in ('models', 'results/lists', 'results/plans'):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / 'results' / 'lists' / 'coco_0.3mp.txt').write_text('a.jpg\n')
    plan = {'detector': {'model': 'det'}, 'pose': {'model': 'pose'}}
    (tmp_path / 'results' / 'plans' / 'detect_pose.json').write_text(json.dumps(plan))
    (tmp_path / 'metrics.txt').write_text(
        ''.join(
            f'op_frame_engine_model_device_bytes{{model="{m}"}} 1048576\n'
            for m in ('det', 'pose', *TASKS)
        )
    )
    return {
        **os.environ,
        'PATH': f'{tmp_path / "bin"}:{os.environ["PATH"]}',
        'PYTHON': sys.executable,
        'FAKE_LOG': str(tmp_path / 'log'),
        'FAKE_METRICS': str(tmp_path / 'metrics.txt'),
        'FAKE_CALLS': str(tmp_path / 'results' / 'tasks' / 'tasks' / 'calls.jsonl'),
        'BENCH_PORT_BASE': engine.url.rpartition(':')[2],
        'BENCH_TICK_S': '0',
        'BENCH_IMAGE': 'img',
        'BENCH_GPU': '2',
        'BENCH_MODELS': str(tmp_path / 'models'),
        'BENCH_PHOTO_DATA': str(tmp_path),
        'BENCH_VIDEO_DATA': str(tmp_path),
    }


def tasks_script(
    env: dict[str, str], tmp_path: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            'bash', str(KIT / 'tasks_row.sh'), '--loadgen', str(tmp_path / 'bin' / 'op-fe-loadgen'),
            '--tasks', str(tmp_path / 'tasks'), '--results', str(tmp_path / 'results'), *args,
        ],
        env=env, capture_output=True, text=True, check=False, timeout=120,
    )  # fmt: skip


def test_the_row_runs_the_plan_with_the_task_models_called_beside_it(
    stand_ins: dict[str, str], tmp_path: Path, engine: fake.Running
) -> None:
    done = tasks_script(stand_ins, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    run = Path(f'{stand_ins["FAKE_LOG"]}.docker').read_text()
    assert f'OP_FRAME_ENGINE_PRELOAD=det,pose,{CLS},{OBB}' in run
    for name in TASKS:
        assert f'{tmp_path}/tasks/{name}:/models/{name}:ro' in run
    assert 'device=2' in run
    loadgen = Path(f'{stand_ins["FAKE_LOG"]}.loadgen').read_text().split()
    assert loadgen[loadgen.index('--in-flight') + 1] == '32'
    assert loadgen[loadgen.index('--plan-file') + 1].endswith('detect_pose.json')
    table = json.loads((tmp_path / 'results' / 'tasks' / 'tasks' / 'tasks_row.json').read_text())
    assert table['process_mib'] == 5000
    assert all(table['calls'][name]['calls'] >= 1 for name in TASKS)
    # the mount points made under the read-only model folder are removed again
    assert list((tmp_path / 'models').iterdir()) == []


def test_a_refused_tensor_model_fails_the_row_before_the_load(
    stand_ins: dict[str, str], tmp_path: Path, engine: fake.Running
) -> None:
    engine.engine.states[OBB] = 'UNAVAILABLE'
    done = tasks_script(stand_ins, tmp_path)
    assert done.returncode == 1
    assert 'row failed: coco_0.3mp|detect_pose|32' in done.stderr
    assert OBB in done.stderr
    assert not Path(f'{stand_ins["FAKE_LOG"]}.loadgen').exists()


@pytest.mark.parametrize(
    ('change', 'why'),
    [
        (lambda env, tmp: env.pop('BENCH_GPU'), '--gpu'),
        (lambda env, tmp: (tmp / 'tasks' / OBB / 'config.pbtxt').unlink(), 'no config.pbtxt'),
    ],
)
def test_the_row_is_refused_before_anything_starts(
    stand_ins: dict[str, str], tmp_path: Path, change: Any, why: str
) -> None:
    change(stand_ins, tmp_path)
    done = tasks_script(stand_ins, tmp_path)
    assert done.returncode == 1
    assert why in done.stderr
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()


def test_a_tasks_dry_run_prints_the_steps_and_touches_nothing(
    stand_ins: dict[str, str], tmp_path: Path
) -> None:
    done = tasks_script(stand_ins, tmp_path, '--dry-run')
    assert done.returncode == 0, done.stderr
    assert 'engine_up.sh up --gpu 2' in done.stdout
    assert f'OP_FRAME_ENGINE_PRELOAD=det,pose,{CLS},{OBB}' in done.stdout
    assert not Path(f'{stand_ins["FAKE_LOG"]}.docker').exists()
    assert not Path(f'{stand_ins["FAKE_LOG"]}.loadgen').exists()
    assert list((tmp_path / 'models').iterdir()) == []
