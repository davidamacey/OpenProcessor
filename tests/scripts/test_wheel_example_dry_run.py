"""The wheel example script run offline against a fake API: every step, in order, by class name.

The fake answers each route the script calls with the shape the contracts name
(``contracts/openapi/curation.json`` and ``core.json``), records the calls, and lets a test break
one answer to see the script stop at the right step.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from scripts.examples import wheel_example_live as w


if TYPE_CHECKING:
    from pathlib import Path


MANIFEST_DIR = w.MANIFESTS
# Outside the `default` project a promoted model is served as `<slug>__<name>` (src/config/projects.py).
SERVED = 'wheels__wheel_example'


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
        self.detect_models: list[str] = []
        self.overrides: dict[tuple[str, str], Any] = {}
        self.exports: list[dict[str, Any]] = []
        self.eval_class = w.CLASS_NAME
        self.detections = 1
        self.map_50 = 0.4
        self.train_state = 'finished'
        # A create is a background job (docs/CURATION.md): the project stays `building` for this many
        # reads of GET /curation/projects/{slug}, and every route under it answers 409 meanwhile.
        self.build_reads = 2
        self.building: dict[str, int] = {}
        # GET .../{kind}/active as the server serves it (ActiveConfigResponse) and its compare-and-set
        # (src/db/repos/config_activations.py): `env` and `off` are "nothing activated".
        self.active: dict[str, dict[str, Any]] = {
            kind: {'active': {'name': 'wheel_example', 'revision': 1}, 'source': 'stored'}
            for kind in ('region_profiles', 'prompt_packs')
        }

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = url.split('://', 1)[1].split('/', 1)[1]
        payload = kwargs.get('json')
        self.calls.append((method, '/' + path, payload))
        if path == 'detect':
            self.detect_models.append(kwargs['params']['model_name'])
        for (m, suffix), answer in self.overrides.items():
            if m == method and path.endswith(suffix):
                return answer if isinstance(answer, FakeResponse) else FakeResponse(200, answer)
        lifecycle = self._lifecycle(method, path, payload) or self._activation(
            method, path, payload
        )
        return lifecycle or self._route(method, path, payload, kwargs)

    def _lifecycle(self, method: str, path: str, payload: Any) -> FakeResponse | None:
        """POST /curation/projects (202, building), GET /curation/projects/{slug} and the 409 of a
        route under a project that is still being created (contracts/openapi/curation.json)."""
        parts = path.split('/')
        if parts[:2] != ['curation', 'projects']:
            return None
        if len(parts) == 2 and method == 'POST':
            slug = payload['slug']
            if slug in self.building:
                return FakeResponse(409, {'detail': {'error': 'slug_taken', 'project': slug}})
            self.building[slug] = self.build_reads
            return FakeResponse(
                202, {'project': {'slug': slug, 'status': 'building'}, 'job_id': 'c1'}
            )
        slug = parts[2]
        left = self.building.get(slug, 0)
        if len(parts) == 3 and method == 'GET':
            self.building[slug] = max(left - 1, 0)
            return FakeResponse(200, {'slug': slug, 'status': 'building' if left else 'active'})
        if left:
            message = f"project '{slug}' is still being created"
            return FakeResponse(
                409, {'detail': {'error': 'project_building', 'message': message, 'project': slug}}
            )
        return None

    def _activation(self, method: str, path: str, payload: Any) -> FakeResponse | None:
        parts = path.split('/')
        if method == 'GET' and parts[-1] == 'active' and parts[-2] in self.active:
            return FakeResponse(200, self.active[parts[-2]])
        if (
            method == 'POST'
            and parts[-1] == 'activate'
            and len(parts) > 3
            and parts[-3] in self.active
        ):
            kind, name = parts[-3], parts[-2]
            current = self.active[kind]
            held = current['active'] if current['source'] == 'stored' else None
            ref = None if held is None else {'name': held['name'], 'revision': held['revision']}
            sent = (payload or {}).get('expected_active')
            expected = (
                None if sent is None else {'name': sent['name'], 'revision': sent['revision']}
            )
            if expected == ref or (ref is None and (expected or {}).get('name') is None):
                self.active[kind] = {'active': {'name': name, 'revision': 1}, 'source': 'stored'}
                return FakeResponse(200, self.active[kind])
            return FakeResponse(409, {'detail': {'error': 'active_conflict', 'current': held}})
        return None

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

        ready = {'name': SERVED, 'status': 'READY', 'num_classes': 1}
        return [
            (ends('detect'), 200, lambda: {'num_detections': self.detections, 'detections': []}),
            (ends('models/'), 200, {'models': [ready]}),
            (ends('/classes', '/region_profiles', '/prompt_packs'), 201, {}),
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
            (has('/train/promote/job1/jobs/'), 200, {'status': 'done', 'served_name': SERVED}),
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
    assert written['promote']['model'] == SERVED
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


def test_compare_and_infer_call_the_model_by_the_name_the_promote_job_served(world: Any) -> None:
    cfg, rt, api, _ = world
    w.run(cfg, rt)
    promote = next(b for m, p, b in api.calls if m == 'POST' and p.endswith('/train/promote/job1'))
    assert promote['served_name'] == 'wheel_example'  # the request names it without the project
    bakeoff = next(b for _m, p, b in api.calls if p.endswith('/bakeoff/run'))
    assert [(m['name'], m['served_model']) for m in bakeoff['models']] == [(SERVED, SERVED)]
    assert set(api.detect_models) == {SERVED}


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


@pytest.mark.parametrize(
    ('current', 'sent'),
    [
        # never activated: `active` names the deployment default, the store holds nothing (RR11: a 409)
        ({'active': {'name': 'default_pack', 'revision': None}, 'source': 'env'}, None),
        ({'active': {'name': None, 'revision': None}, 'source': 'off'}, None),
        (
            {
                'active': {'name': 'other', 'revision': 4, 'display_name': 'Other'},
                'source': 'stored',
            },
            {'name': 'other', 'revision': 4},
        ),
    ],
)
def test_the_teacher_activates_against_what_the_store_holds(
    world: Any, current: dict[str, Any], sent: dict[str, Any] | None
) -> None:
    cfg, rt, api, _ = world
    api.active['prompt_packs'] = current
    w.run(cfg, rt)
    activations = [
        b
        for m, p, b in api.calls
        if m == 'POST' and p.endswith('/prompt_packs/wheel_example/activate')
    ]
    assert activations[0] == {'expected_active': sent}
    assert api.active['prompt_packs']['active']['name'] == 'wheel_example'


def test_a_project_is_used_only_once_its_create_has_finished(world: Any) -> None:
    cfg, rt, api, _ = world
    api.build_reads = 3
    w.run(cfg, rt)
    for slug in ('wheels', 'wheels-heldout'):
        reads = [
            i
            for i, (m, p, _b) in enumerate(api.calls)
            if m == 'GET' and p == f'/curation/projects/{slug}'
        ]
        first_use = next(
            i
            for i, (_m, p, _b) in enumerate(api.calls)
            if p.startswith(f'/curation/projects/{slug}/')
        )
        assert len(reads) == 4  # three while building, then active
        assert reads[-1] < first_use


def test_a_project_whose_create_failed_stops_the_teacher(world: Any) -> None:
    cfg, rt, api, _ = world
    api.overrides[('GET', '/projects/wheels')] = {
        'slug': 'wheels',
        'status': 'failed',
        'error': {'code': 'create_failed', 'message': 'disk full'},
    }
    with pytest.raises(w.WheelError, match=r'step teacher: project wheels failed: .*disk full'):
        w.run(cfg, rt)


def test_a_create_that_never_finishes_times_out(world: Any) -> None:
    cfg, rt, api, _ = world
    api.build_reads = 10_000
    with pytest.raises(w.WheelError, match=r'step teacher: .*project wheels.*did not finish'):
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


def test_a_busy_answer_is_asked_again_after_its_retry_after() -> None:
    """An ingest answers 503 with ``Retry-After`` while a model loads: nothing was stored, so the
    same request is sent again instead of ending the run (rr18)."""
    asked: list[str] = []

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked.append(self.path)
            self.rfile.read(int(self.headers['Content-Length']))
            body = b'{"ok": true}'
            self.send_response(503 if len(asked) < 3 else 200)
            self.send_header('Retry-After', '0')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            return None

    server = HTTPServer(('127.0.0.1', 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        runtime = w.Runtime(session=w.api_session(), fetch=lambda *_a: None)
        url = f'http://127.0.0.1:{server.server_port}/ingest/batch'
        assert runtime.call('POST', url, json={}) == {'ok': True}
    finally:
        server.shutdown()
        server.server_close()
    assert len(asked) == 3
