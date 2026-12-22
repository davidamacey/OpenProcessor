"""model_vram_table: the table's arithmetic, a recorded refusal, memory kept after an unload; the wrapper's steps."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from scripts.bench import model_vram_table as mvt
from src.clients.engine_control import EngineControlError


ROOT = Path(__file__).resolve().parents[2]
PID = 4242
MIB = 1024 * 1024
# what each model holds on the fake card: weights and working memory, MiB
SIZES = {'det': (20, 300), 'face': (10, 330), 'crop': (600, 200), 'big': (900, 100)}


class FakeEngine:
    """An engine whose process holds 500 MiB with nothing loaded; `keeps` MiB stay after an unload."""

    def __init__(self, capacity: int = 10_000, keeps: dict[str, int] | None = None) -> None:
        self.capacity = capacity
        self.keeps = keeps or {}
        self.kept = 0
        self.loaded: list[str] = []

    def used(self) -> int:
        return 500 + self.kept + sum(sum(SIZES[m]) for m in self.loaded)

    async def index(self) -> list[dict[str, str]]:
        return [{'name': m, 'state': 'READY' if m in self.loaded else 'UNAVAILABLE'} for m in SIZES]

    async def load(self, name: str) -> None:
        if self.used() + sum(SIZES[name]) > self.capacity:
            raise EngineControlError(
                f'engine load {name}: 100 MiB short', status='StatusCode.RESOURCE_EXHAUSTED'
            )
        self.loaded.append(name)

    async def unload(self, name: str) -> None:
        if name in self.loaded:
            self.loaded.remove(name)
            self.kept += self.keeps.get(name, 0)

    def metrics(self, _url: str) -> str:
        lines = [
            f'op_frame_engine_ledger_bytes{{kind="weights"}} {sum(SIZES[m][0] for m in self.loaded) * MIB}',
            f'op_frame_engine_ledger_bytes{{kind="workspace"}} {sum(SIZES[m][1] for m in self.loaded) * MIB}',
        ]
        lines += [
            f'op_frame_engine_model_device_bytes{{model="{m}"}} {sum(SIZES[m]) * MIB}'
            for m in self.loaded
        ]
        return '\n'.join(lines) + '\n'

    def smi(self, _gpu: str | None) -> str:
        return f'{PID}, {self.used()}\n'


def measure(engine: FakeEngine, tmp_path: Path, **kw: Any) -> tuple[int, dict[str, Any]]:
    code = mvt.main(
        [
            *('--pid', str(PID), '--metrics-url', 'http://x/metrics', '--out', str(tmp_path)),
            *('--set', kw.get('library', 'det,face'), '--task-models', kw.get('tasks', 'crop,big')),
        ],
        control=engine,
        read_metrics=engine.metrics,
        read_smi=engine.smi,
        read_card=lambda _gpu: f'12288, {82 + engine.used()}\n',
    )
    path = tmp_path / 'vram_table.json'
    return code, json.loads(path.read_text()) if path.exists() else {}


def test_the_table_has_each_model_the_set_and_the_task_models(tmp_path: Path) -> None:
    code, table = measure(FakeEngine(), tmp_path)
    assert code == 0
    assert table['unnamed_mib'] == 500
    assert table['free_mib'] == 12206
    det = table['models'][0]
    assert det['model'] == 'det'
    assert (det['weights_mib'], det['working_mib'], det['device_mib']) == (20, 300, 320)
    assert (det['loaded_mib'], det['after_mib'], det['kept_mib']) == (820, 500, 0)
    assert det['flagged'] is False
    assert table['set']['mib'] == 500 + 320 + 340
    assert table['set']['fits_rule'] is True  # S + 1024 <= F - 1536
    assert [(t['model'], t['mib']) for t in table['task_models']] == [('crop', 1960), ('big', 2960)]
    assert table['first_refusal'] is None
    text = (tmp_path / 'vram_table.md').read_text()
    assert '| det | 20 | 300 | 320 | 820 | 500 |' in text


def test_the_rule_fails_when_the_set_leaves_less_than_the_margin(tmp_path: Path) -> None:
    engine = FakeEngine()
    code = mvt.main(
        [
            *('--pid', str(PID), '--metrics-url', 'http://x', '--out', str(tmp_path)),
            *('--set', 'det,face', '--task-models', ''),
        ],
        control=engine,
        read_metrics=engine.metrics,
        read_smi=engine.smi,
        read_card=lambda _gpu: f'3700, {engine.used()}\n',
    )
    assert code == 0
    assert json.loads((tmp_path / 'vram_table.json').read_text())['set']['fits_rule'] is False


def test_a_refused_task_model_is_recorded_not_raised(tmp_path: Path) -> None:
    code, table = measure(FakeEngine(capacity=2000), tmp_path, tasks='crop,big')
    assert code == 0
    assert table['first_refusal']['model'] == 'big'
    assert '100 MiB short' in table['first_refusal']['error']
    assert table['first_refusal']['mib_before'] == 1960
    assert [t['model'] for t in table['task_models']] == ['crop']


def test_a_refused_model_of_the_library_set_exits_1(tmp_path: Path) -> None:
    code, table = measure(FakeEngine(capacity=900), tmp_path, tasks='')
    assert code == 1
    assert [r['model'] for r in table['set']['refused']] == ['face']


def test_a_model_that_keeps_memory_after_its_unload_is_flagged(tmp_path: Path) -> None:
    _, table = measure(FakeEngine(keeps={'face': 150}), tmp_path, tasks='')
    by_name = {m['model']: m for m in table['models']}
    assert by_name['face']['kept_mib'] == 150
    assert by_name['face']['flagged'] is True
    assert by_name['det']['flagged'] is False


def test_an_engine_that_cannot_be_asked_is_unusable_input(tmp_path: Path) -> None:
    class Down(FakeEngine):
        async def index(self) -> list[dict[str, str]]:
            raise EngineControlError('engine index: StatusCode.UNAVAILABLE', status='UNAVAILABLE')

    code, table = measure(Down(), tmp_path)
    assert code == 2
    assert table == {}


DOCKER = """#!/bin/bash
echo "$*" >> "$CALLS"
case "$1 $2" in
    "run --rm") cat > /dev/null; echo request ;;
    "inspect -f") echo 192.0.2.1 ;;
    "compose -p")
        case "$*" in
            *" ps -q "*) echo cid ;;
        esac
        ;;
esac
"""


def test_the_wrapper_builds_the_view_starts_the_engine_alone_and_takes_it_down(
    tmp_path: Path,
) -> None:
    """The measurement meets no engine here (exit 2); the stack still goes down."""
    name = 'yolo26_small_trt'
    models = tmp_path / 'repo'
    (models / name).mkdir(parents=True)
    (models / name / 'config.pbtxt').write_bytes(
        (ROOT / 'models' / name / 'config.pbtxt').read_bytes()
    )
    (tmp_path / 'cache/pytorch_models').mkdir(parents=True)
    fake = tmp_path / 'bin'
    fake.mkdir()
    (fake / 'docker').write_text(DOCKER)
    (fake / 'nvidia-smi').write_text('#!/bin/sh\necho "12288, 82"\n')
    for tool in ('docker', 'nvidia-smi'):
        (fake / tool).chmod(0o755)
    calls = tmp_path / 'calls'
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', CALLS=str(calls))
    done = subprocess.run(
        [
            *('bash', str(ROOT / 'scripts/bench/model_vram_table.sh'), '--card', '1'),
            *('--tag', 't1', '--models', str(models), '--cache', str(tmp_path / 'cache')),
            *('--profile', 'small', '--out', str(tmp_path / 'out')),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert done.returncode == 2, done.stderr
    assert (tmp_path / 'repo-small' / name / 'config.pbtxt').exists()
    log = calls.read_text().splitlines()
    up = next(x for x in log if ' up -d ' in x)
    assert up.startswith('compose -p op-vram-1 -f ')
    for part in ('compose.built.yml', 'compose.real-engine.yml', '--no-build', '--wait'):
        assert part in up
    assert up.endswith(' frame-engine')
    assert ' down -v --remove-orphans' in log[-1]
    overlay = (tmp_path / 'out/engine-profile.yml').read_text()
    assert 'OP_FRAME_ENGINE_PRELOAD: ""' in overlay
    assert 'OP_FRAME_ENGINE_INPUT_MIB: "64"' in overlay
