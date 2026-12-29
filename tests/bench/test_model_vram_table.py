"""model_vram_table: the table's arithmetic, a recorded refusal, memory kept after an unload; the wrapper's steps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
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


async def no_wait(_seconds: float) -> None: ...


class TickingEngine(FakeEngine):
    """Its gauges are set by a health tick, as the engine's are: `/metrics` shows the state at the last tick."""

    def __init__(self) -> None:
        super().__init__()
        self.gauges = super().metrics('')

    async def tick(self, _seconds: float) -> None:
        self.gauges = super().metrics('')

    def metrics(self, _url: str) -> str:
        return self.gauges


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
        sleep=kw.get('sleep', no_wait),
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


def test_a_model_is_not_given_the_gauges_of_the_one_before_it(tmp_path: Path) -> None:
    """The gauges lag a load by up to a health tick: read at once, the second model showed the first one's
    figures with a minus sign."""
    engine = TickingEngine()
    _, table = measure(engine, tmp_path, sleep=engine.tick)
    got = {
        m['model']: (m['weights_mib'], m['working_mib'], m['device_mib']) for m in table['models']
    }
    assert got == {n: (w, k, w + k) for n, (w, k) in SIZES.items()}
    assert not any(m['flagged'] for m in table['models'])


def test_an_engine_whose_memory_never_settles_is_unusable_input(tmp_path: Path) -> None:
    engine = FakeEngine()

    async def grow(_seconds: float) -> None:
        engine.kept += 1

    code, table = measure(engine, tmp_path, sleep=grow)
    assert code == 2
    assert table == {}


def test_the_test_repository_gets_every_model_the_table_measures() -> None:
    """A model the builder leaves out is refused by the engine: `the repository has no <model>/config.pbtxt`."""
    done = subprocess.run(
        ['bash', str(ROOT / 'scripts/test/build_test_engines.sh'), '--print-models'],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    table = [*mvt.LIBRARY_SET.split(','), *mvt.TASK_MODELS.split(',')]
    assert sorted(done.stdout.split()) == sorted(table)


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
        sleep=no_wait,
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


def test_a_model_that_fails_to_load_is_a_row_and_the_rest_are_measured(tmp_path: Path) -> None:
    class Broken(FakeEngine):
        async def load(self, name: str) -> None:
            if name == 'crop':
                raise EngineControlError('engine load crop: step 89', status='StatusCode.INTERNAL')
            await super().load(name)

    code, table = measure(Broken(), tmp_path)
    assert code == 0
    assert [m['model'] for m in table['models'] if 'error' in m] == ['crop']
    assert [f['model'] for f in table['task_models_failed']] == ['crop']
    assert [t['model'] for t in table['task_models']] == ['big']
    assert table['first_refusal'] is None
    assert (
        '| crop | failed: engine load crop: step 89 |' in (tmp_path / 'vram_table.md').read_text()
    )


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
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', CALLS=str(calls), PY=sys.executable)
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
    # the missing models go into the repository, before the view is made from it
    weights = next(x for x in log if 'install_weights.py' in x)
    assert f'src={models},dst=/app/models' in weights
    table = [*mvt.LIBRARY_SET.split(','), *mvt.TASK_MODELS.split(',')]
    assert sorted(weights.split('--models-dir /app/models ')[1].split()) == sorted(table)
    assert (tmp_path / 'repo-small/facemesh_v2/config.pbtxt').exists()
    up = next(x for x in log if ' up -d ' in x)
    assert up.startswith('compose -p op-vram-1 -f ')
    for part in ('compose.built.yml', 'compose.real-engine.yml', '--no-build', '--wait'):
        assert part in up
    assert up.endswith(' frame-engine')
    assert ' down -v --remove-orphans' in log[-1]
    overlay = (tmp_path / 'out/engine-profile.yml').read_text()
    assert 'OP_FRAME_ENGINE_PRELOAD: ""' in overlay
    assert 'OP_FRAME_ENGINE_INPUT_MIB: "64"' in overlay
