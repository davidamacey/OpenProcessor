"""The wheel example script run offline against a fake API: every step, in order, by class name.

The fake answers each route the script calls with the shape the contracts name
(``contracts/openapi/curation.json`` and ``core.json``), records the calls, and lets a test break
one answer to see the script stop at the right step.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.examples import wheel_example_live as w


if TYPE_CHECKING:
    from pathlib import Path


MANIFEST_DIR = w.MANIFESTS


class FakeResponse:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code = status
        self._body = body
        self.content = b'' if body is None else b'x'
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


class FakeApi:
    """Routes by (method, path suffix); ``overrides`` replaces one answer."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.overrides: dict[tuple[str, str], Any] = {}
        self.exports: list[dict[str, Any]] = []
        self.eval_class = w.CLASS_NAME
        self.detections = 1
        self.map_50 = 0.4
        self.train_state = 'finished'

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = url.split('://', 1)[1].split('/', 1)[1]
        payload = kwargs.get('json')
        self.calls.append((method, '/' + path, payload))
        for (m, suffix), answer in self.overrides.items():
            if m == method and path.endswith(suffix):
                return answer if isinstance(answer, FakeResponse) else FakeResponse(200, answer)
        return self._route(method, path, payload, kwargs)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self.request('POST', url, **kwargs)

    def _route(self, method: str, path: str, payload: Any, kwargs: dict[str, Any]) -> FakeResponse:
        for matches, status, answer in self._table(payload):
            if matches(path):
                return FakeResponse(status, answer() if callable(answer) else answer)
        raise AssertionError(f'unrouted {method} {path}')

    def _export(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.exports.append(payload)
        return {
            'export_name': f'v{len(self.exports)}',
            'profile_name': payload['profile_name'],
            'class_count': 1,
            'positive_images': 9,
            'split_counts': {'train': 7, 'val': 1, 'test': 1},
        }

    def _comparison(self) -> dict[str, Any]:
        overall = {'map_50': self.map_50, 'map_50_95': 0.2, 'recall': 0.5}
        return {
            'eval_classes': [{'eval_class_id': 0, 'name': self.eval_class, 'n_gt': 5}],
            'models': [{'per_class': [{'eval_class_id': 0}], 'overall': overall}],
        }

    def _table(self, payload: Any) -> list[tuple[Any, int, Any]]:
        def ends(*tails: str) -> Any:
            return lambda path: path.endswith(tails)

        def has(part: str) -> Any:
            return lambda path: part in path

        ready = {'name': 'wheel_example', 'status': 'READY', 'num_classes': 1}
        return [
            (ends('detect'), 200, lambda: {'num_detections': self.detections, 'detections': []}),
            (ends('models/'), 200, {'models': [ready]}),
            (ends('/projects', '/classes', '/region_profiles', '/prompt_packs'), 201, {}),
            (ends('/active'), 200, {'active': {'name': 'wheel_example'}}),
            (ends('/ingest/batch'), 200, {}),
            (ends('/ingest/region_drain'), 200, {'drained': True}),
            (ends('/export/single_class'), 200, lambda: self._export(payload)),
            (ends('/train/preflight'), 200, {'blocked': False, 'summary': 'ok', 'checks': []}),
            (ends('/train/start'), 201, {'job_id': 'job1', 'preflight': {}}),
            (
                has('/train/status/'),
                200,
                lambda: {'state': self.train_state, 'eval': {'map50': 0.3}},
            ),
            (has('/train/promote/job1/jobs/'), 200, {'status': 'done'}),
            (has('/train/promote/job1'), 202, {'promote_id': 'p1'}),
            (
                ends('/bakeoff/eval_datasets'),
                200,
                {'datasets': [{'id': 'export:wheels_heldout/v2'}]},
            ),
            (ends('/bakeoff/run'), 202, {'job_id': 'b1'}),
            (has('/bakeoff/status/'), 200, {'state': 'done', 'failed': [], 'error': None}),
            (has('/bakeoff/results/'), 200, self._comparison),
        ]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _write_set(root: Path, manifests: Path, which: str) -> None:
    spec = w.SETS[which]
    images = root / spec['dir'] / 'images'
    images.mkdir(parents=True)
    base = 1000 if which == 'train' else 900000
    rows = []
    for i in range(spec['count']):
        name = f'{base + i:012d}.jpg'
        data = f'{which}-{i}'.encode()
        (images / name).write_bytes(data)
        rows.append(
            {
                'file_name': name,
                'image_id': base + i,
                'sha256': hashlib.sha256(data).hexdigest(),
            }
        )
    (manifests / spec['manifest']).write_text(json.dumps(rows))


@pytest.fixture
def world(tmp_path: Path) -> tuple[w.Config, w.Runtime, FakeApi, Clock]:
    manifests = tmp_path / 'manifests'
    manifests.mkdir()
    for which in w.SETS:
        _write_set(tmp_path / 'data', manifests, which)
    cfg = w.Config(
        api='http://api',
        project='wheels',
        prefix='/curation',
        data_dir=tmp_path / 'data',
        container_dir='/data/source/coco_car_wheel',
        results=tmp_path / 'out' / 'results.json',
        gpu='0',
        epochs=3,
        drain_timeout=100,
        train_timeout=100,
        job_timeout=100,
        model_name='wheel_example',
        manifests_dir=manifests,
    )
    api, clock = FakeApi(), Clock()
    rt = w.Runtime(session=api, fetch=lambda _cfg: None, sleep=clock.sleep, clock=clock)
    return cfg, rt, api, clock


def test_every_step_runs_in_order_and_the_results_are_written(world: Any) -> None:
    cfg, rt, api, _ = world
    out = w.run(cfg, rt)
    assert out['steps'] == list(w.STEPS)
    written = json.loads(cfg.results.read_text())
    assert written['class_name'] == 'wheel'
    assert written['promote']['model'] == 'wheel_example'
    assert written['compare']['map_50'] > 0
    assert written['infer']['photos_with_wheel'] == 50
    assert set(written['manifests']) == {'train', 'heldout'}
    order = [
        next(i for i, (m, p, _b) in enumerate(api.calls) if marker in p)
        for marker in (
            'ingest/batch',
            'export/single_class',
            'train/preflight',
            'train/start',
            'train/promote/job1',
            'bakeoff/run',
            '/detect',
        )
    ]
    assert order == sorted(order)


def test_the_class_is_wheel_by_name_in_export_and_training(world: Any) -> None:
    cfg, rt, api, _ = world
    w.run(cfg, rt)
    assert [e['region_class_name'] for e in api.exports] == ['wheel', 'wheel']
    start = next(b for m, p, b in api.calls if p.endswith('/train/start'))
    assert start['single_cls'] is True
    assert start['dataset_export'] == {'export_name': 'v1', 'profile_name': 'wheels'}
    assert 'include_classes' not in start  # a class index never crosses the boundary
    infer = next(c for c in api.calls if c[1] == '/detect')
    assert infer[0] == 'POST'


def test_the_heldout_photos_are_labelled_in_their_own_project(world: Any) -> None:
    cfg, rt, api, _ = world
    w.run(cfg, rt)
    batches = [p for m, p, _b in api.calls if p.endswith('/ingest/batch')]
    assert any('/projects/wheels/' in p for p in batches)
    assert any('/projects/wheels-heldout/' in p for p in batches)
    paths = [
        i['path']
        for m, p, b in api.calls
        if p.endswith('/ingest/batch') and '/projects/wheels-heldout/' in p
        for i in b['items']
    ]
    assert paths
    assert all('/heldout/images/' in x for x in paths)


def test_a_changed_class_name_stops_the_compare_step(world: Any) -> None:
    cfg, rt, api, _ = world
    api.eval_class = 'car'
    with pytest.raises(w.WheelError, match=r'step compare: .*\[\'car\'\]'):
        w.run(cfg, rt)
    assert rt.ran[-1] == 'compare'
    assert not cfg.results.exists()


def test_a_manifest_hash_mismatch_stops_the_first_step(world: Any) -> None:
    cfg, rt, _, _ = world
    victim = next((cfg.data_dir / 'train' / 'images').iterdir())
    victim.write_bytes(b'tampered')
    with pytest.raises(w.WheelError, match=r'step fetch: .*sha256 differs'):
        w.run(cfg, rt)
    assert rt.ran == ['fetch']


def test_a_photo_in_both_sets_is_refused(world: Any) -> None:
    cfg, rt, _, _ = world
    rows = json.loads((cfg.manifests_dir / w.SETS['train']['manifest']).read_text())
    held = cfg.manifests_dir / w.SETS['heldout']['manifest']
    held_rows = json.loads(held.read_text())
    held_rows[0] = rows[0]
    held.write_text(json.dumps(held_rows))
    shared = cfg.data_dir / 'heldout' / 'images' / rows[0]['file_name']
    shared.write_bytes((cfg.data_dir / 'train' / 'images' / rows[0]['file_name']).read_bytes())
    with pytest.raises(w.WheelError, match='share 1 photos'):
        w.run(cfg, rt)


def test_zero_metrics_fail_the_run_and_write_no_results(world: Any) -> None:
    cfg, rt, api, _ = world
    api.map_50 = 0.0
    with pytest.raises(w.WheelError, match=r'step results: .*map_50'):
        w.run(cfg, rt)
    assert not cfg.results.exists()


def test_no_wheel_box_on_any_photo_fails_the_run(world: Any) -> None:
    cfg, rt, api, _ = world
    api.detections = 0
    with pytest.raises(w.WheelError, match='no held-out photo got a wheel box'):
        w.run(cfg, rt)


def test_a_failed_training_stops_before_promote(world: Any) -> None:
    cfg, rt, api, _ = world
    api.train_state = 'failed'
    with pytest.raises(w.WheelError, match='step train: training ended failed'):
        w.run(cfg, rt)
    assert 'promote' not in rt.ran


def test_a_never_draining_queue_times_out_instead_of_waiting(world: Any) -> None:
    cfg, rt, api, _ = world
    api.overrides[('GET', '/ingest/region_drain')] = {'drained': False}
    with pytest.raises(w.WheelError, match=r'step teacher: .*did not finish'):
        w.run(cfg, rt)


def test_a_blocked_preflight_stops_before_start(world: Any) -> None:
    cfg, rt, api, _ = world
    api.overrides[('POST', '/train/preflight')] = {'blocked': True, 'summary': 'no gpu'}
    with pytest.raises(w.WheelError, match='preflight blocked'):
        w.run(cfg, rt)
    assert not any(p.endswith('/train/start') for _m, p, _b in api.calls)


def test_the_steps_table_and_the_functions_agree() -> None:
    assert tuple(w.STEP_FUNCTIONS) == w.STEPS


def test_the_committed_manifests_pin_disjoint_sets_with_hashes() -> None:
    sets = {}
    for which, spec in w.SETS.items():
        rows = json.loads((MANIFEST_DIR / spec['manifest']).read_text())
        assert len(rows) == spec['count']
        assert all(len(r['sha256']) == 64 for r in rows)
        sets[which] = {r['image_id'] for r in rows}
    assert not sets['train'] & sets['heldout']
