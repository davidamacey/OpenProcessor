"""The two acceptance phases for work that arrives while the models are not there, against a fake HTTP server:
16 photos uploaded right after training, and a dataset import started while the encoders are reloaded."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.release.test_acceptance_import_phases import _extra_project_routes
from tests.release.test_acceptance_run import SLUG, P, _happy_routes, by_name, run


AFTER = f'/curation/projects/{SLUG}-after'
RELOAD = f'/curation/projects/{SLUG}-reload'
ENCODERS = ('pe_image_encoder', 'pe_crop_encoder')


# ----------------------------------------------------------------------------
# 16 photos right after training
# ----------------------------------------------------------------------------


def _photos(tmp_path: Path, n: int = 16) -> Path:
    folder = tmp_path / 'photos'
    folder.mkdir()
    for i in range(n):
        (folder / f'p{i:02d}.jpg').write_bytes(b'jpeg %d' % i)
    return folder


def _stored(i: int, **over: object) -> dict:
    return {
        'status': 'success', 'image_id': f'img{i}', 'image_path': f'p{i:02d}.jpg',
        'n_crops': 2, 'n_embedded': 2, 'n_embed_failed': 0, **over,
    }  # fmt: skip


def _upload_answer(*bad: dict) -> dict:
    results = [_stored(i) for i in range(16 - len(bad))] + [_stored(15, **b) for b in bad]
    return {
        'status': 'partial' if bad else 'success',
        'summary': {'successful': 16 - len(bad), 'failed': 0, 'detector_failures': 0},
        'results': results,
    }


def _after_routes(upload: object, *, listed: int = 16) -> dict:
    routes = _happy_routes()
    _extra_project_routes(routes, f'{SLUG}-after')
    routes[('POST', f'{P}/train/preflight')] = (
        200,
        {'blocked': False, 'summary': 'ok', 'checks': []},
    )
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': 'j'})
    routes[('GET', f'{P}/train/status/j')] = (200, {'state': 'finished'})
    routes[('POST', f'{AFTER}/ingest/upload')] = (
        upload if isinstance(upload, tuple) else (200, upload)
    )
    routes[('GET', f'{AFTER}/ingest/status')] = (200, {'total': listed})
    routes[('GET', f'{AFTER}/crops')] = (200, {'items': [], 'total': 0, 'total_unknown': False})
    return routes


def _after_train(fake, tmp_path: Path, routes: dict, *, photos: int = 16, env: dict | None = None):
    f = fake(routes)
    proc, data = run(
        f, tmp_path, '--only', 'train,ingest_after_train',
        '--images-dir', str(_photos(tmp_path, photos)), extra_env=env,
    )  # fmt: skip
    return f, proc, by_name(data)['ingest_after_train']


def test_sixteen_photos_right_after_training_are_all_stored(fake, tmp_path):
    f, proc, phase = _after_train(fake, tmp_path, _after_routes(_upload_answer()))
    assert phase['status'] == 'pass', (phase, proc.stdout, proc.stderr)
    assert proc.returncode == 0
    [body] = [b for m, path, b in f.raw if path == f'{AFTER}/ingest/upload']
    assert body.count('name="images"') == 16
    order = [path for _, path in f.requests]
    assert order.index(f'{P}/train/status/j') < order.index(f'{AFTER}/ingest/upload')
    assert any('longest request' in line for line in phase['evidence'])


def test_the_phase_runs_right_after_train(fake, tmp_path):
    proc, _data = run(fake(), tmp_path, '--list')
    names = proc.stdout.split()
    assert names[names.index('train') + 1] == 'ingest_after_train', names
    assert names.index('log_noise') < names.index('import_during_reload'), names


@pytest.mark.parametrize(
    'bad',
    [
        {'status': 'failed', 'image_id': '', 'error_kind': 'engine_unavailable'},
        {'n_embedded': 1, 'n_embed_failed': 1},
        {'status': 'duplicate'},
    ],
    ids=['not-stored', 'a-vector-lost', 'taken-for-a-copy'],
)
def test_a_photo_not_stored_whole_fails(fake, tmp_path, bad):
    _f, _proc, phase = _after_train(fake, tmp_path, _after_routes(_upload_answer(bad)))
    assert phase['status'] == 'fail', phase
    assert any('15 of 16 photos' in line for line in phase['evidence']), phase


def test_a_project_that_lists_fewer_photos_than_it_stored_fails(fake, tmp_path):
    _f, _proc, phase = _after_train(fake, tmp_path, _after_routes(_upload_answer(), listed=15))
    assert phase['status'] == 'fail', phase
    assert any('lists 15' in line for line in phase['evidence']), phase


def test_a_slow_upload_fails(fake, tmp_path):
    def slow(_payload: str):
        time.sleep(1.2)
        return 200, _upload_answer()

    _f, _proc, phase = _after_train(
        fake, tmp_path, _after_routes((200, slow)), env={'ACC_REQUEST_MAX_S': '1'}
    )
    assert phase['status'] == 'fail', phase
    assert any('the bound is 1 s' in line for line in phase['evidence']), phase


def test_every_request_is_timed_not_only_the_one_that_stored_the_photos(fake, tmp_path):
    asked: list[int] = []

    def busy_then_fast(_payload: str):
        asked.append(1)
        if len(asked) == 1:
            time.sleep(1.2)
            return 503, {'code': 'engine_unavailable'}, {'Retry-After': '0'}
        return 200, _upload_answer()

    _f, _proc, phase = _after_train(
        fake, tmp_path, _after_routes((200, busy_then_fast)), env={'ACC_REQUEST_MAX_S': '1'}
    )
    assert phase['status'] == 'fail', phase
    assert len(asked) == 2
    assert any('the bound is 1 s' in line for line in phase['evidence']), phase


def test_fewer_than_sixteen_photos_fails(fake, tmp_path):
    _f, _proc, phase = _after_train(fake, tmp_path, _after_routes(_upload_answer()), photos=15)
    assert phase['status'] == 'fail', phase


def test_without_a_training_run_the_phase_skips(fake, tmp_path):
    f = fake(_after_routes(_upload_answer()))
    _proc, data = run(f, tmp_path, '--only', 'ingest_after_train')
    assert by_name(data)['ingest_after_train']['status'] == 'skip'
    assert f.count('POST', f'{AFTER}/ingest/upload') == 0


# ----------------------------------------------------------------------------
# an import while the encoders are reloaded
# ----------------------------------------------------------------------------


class Stack:
    """The two encoders and one import job: the job is running until both are loaded again."""

    def __init__(self, **wrong: Any) -> None:
        self.ready = dict.fromkeys(ENCODERS, True)
        self.wrong = wrong

    def routes(self) -> dict:
        routes = _happy_routes()
        _extra_project_routes(routes, f'{SLUG}-reload')
        routes[('GET', f'{P}/export/datasets')] = (
            200,
            {'datasets': [{'kind': 'yolo', 'export_name': 'v1'}], 'count': 1},
        )
        routes[('GET', '/models/catalog')] = (
            200,
            {'models': [{'name': n, 'on': True, 'built': True} for n in ENCODERS]},
        )
        for name in ENCODERS:
            routes[('POST', f'/models/{name}/unload')] = (200, self._switch(name, False))
            routes[('POST', f'/models/{name}/load')] = (200, self._switch(name, True))
            routes[('GET', f'/models/{name}/status')] = (200, self._status(name))
        base = f'{RELOAD}/datasets'
        routes[('POST', f'{base}/preview')] = (
            200,
            {'blocking': False, 'import_key': 'k1', 'classes': [{'dataset_class': 'a'}], 'totals': {'images': 4, 'boxes': 9}},
        )  # fmt: skip
        routes[('POST', f'{base}/imports')] = (202, self._start())
        routes[('GET', f'{base}/imports/imp1')] = (200, self._import())
        routes[('GET', f'{RELOAD}/jobs/job1')] = (
            200,
            {'status': 'completed', 'attempt': 1, 'retry_count': self.wrong.get('retry_count', 0)},
        )
        routes[('GET', f'/curation/projects/{SLUG}-reload/stats')] = (
            200,
            {'counts': {'images': self.wrong.get('counted', 4), 'items': 9}},
        )
        routes[('GET', f'{RELOAD}/crops')] = (200, self._crops())
        return routes

    def _switch(self, name: str, on: bool):
        def answer(_payload: str):
            stuck = not on and self.wrong.get('unload_keeps_it')
            self.ready[name] = True if stuck else on
            return 200, {'success': True}

        return answer

    def _status(self, name: str):
        def answer(_payload: str):
            return 200, {'frame_engine_status': 'READY' if self.ready[name] else 'UNAVAILABLE'}

        return answer

    def _start(self):
        def answer(_payload: str):
            if self.wrong.get('start_refused'):
                return 409, {'detail': {'error': 'import_busy'}}
            return 202, {'import_id': 'imp1', 'job_id': 'job1', 'status': 'queued'}

        return answer

    def _import(self):
        def answer(_payload: str):
            done = all(self.ready.values()) or self.wrong.get('done_at_once')
            report = {
                'images_created': 4, 'images_reused': 0, 'images_failed': 0, 'images_skipped': 0,
                'items_created': 9, **self.wrong.get('report', {}),
            }  # fmt: skip
            status = self.wrong.get('end', 'completed') if done else 'running'
            return 200, {'import_id': 'imp1', 'job_id': 'job1', 'status': status, 'report': report}

        return answer

    def _crops(self):
        def answer(_payload: str, query: dict):
            total = self.wrong.get(f'crops_{query["embedding_state"][0]}', 0)
            return 200, {'items': [], 'total': total, 'total_unknown': False}

        return answer


def _reload(fake, tmp_path: Path, stack: Stack):
    f = fake(stack.routes())
    proc, data = run(f, tmp_path, '--only', 'import_during_reload')
    return f, proc, by_name(data)['import_during_reload']


def _said(phase: dict) -> str:
    return '\n'.join(phase['evidence'])


def test_an_import_started_between_unload_and_load_finishes_whole(fake, tmp_path):
    f, proc, phase = _reload(fake, tmp_path, Stack())
    assert phase['status'] == 'pass', (phase, proc.stdout, proc.stderr)
    assert proc.returncode == 0
    order = [path for method, path in f.requests if method == 'POST']
    start = order.index(f'{RELOAD}/datasets/imports')
    for name in ENCODERS:
        assert order.index(f'/models/{name}/unload') < start < order.index(f'/models/{name}/load')
        assert any(p == f'/models/{name}/unload?force=true' for _, p, _ in f.raw)


@pytest.mark.parametrize(
    ('wrong', 'says'),
    [
        ({'report': {'images_failed': 1, 'images_created': 3}}, 'lost photos'),
        ({'report': {'images_skipped': 1, 'images_created': 3}}, 'lost photos'),
        ({'report': {'images_created': 3}}, 'lost photos'),
        ({'counted': 3}, 'counts 3 photos'),
        ({'crops_failed': 2}, '2 items'),
        ({'crops_deferred': 1}, '1 items'),
        ({'retry_count': 1}, 'used up an attempt'),
        ({'end': 'completed_with_errors'}, 'completed_with_errors'),
        ({'done_at_once': True}, 'nothing was proven'),
        ({'unload_keeps_it': True}, 'still READY'),
    ],
    ids=[
        'a-photo-failed', 'a-photo-skipped', 'a-photo-missing', 'the-project-holds-fewer',
        'vectors-failed', 'vectors-deferred', 'an-attempt-spent', 'ended-with-errors',
        'over-before-the-load', 'never-unloaded',
    ],
)  # fmt: skip
def test_what_an_import_during_a_reload_must_not_do(fake, tmp_path, wrong, says):
    stack = Stack(**wrong)
    _f, _proc, phase = _reload(fake, tmp_path, stack)
    assert phase['status'] == 'fail', phase
    assert says in _said(phase), phase
    assert all(stack.ready.values()), 'the phase left an encoder unloaded'


def test_a_refused_import_still_loads_the_encoders_again(fake, tmp_path):
    stack = Stack(start_refused=True)
    f, _proc, phase = _reload(fake, tmp_path, stack)
    assert phase['status'] == 'fail', phase
    assert all(f.count('POST', f'/models/{n}/load') == 1 for n in ENCODERS)
    assert all(stack.ready.values())


def test_without_an_export_the_reload_phase_skips_and_unloads_nothing(fake, tmp_path):
    routes = Stack().routes()
    routes[('GET', f'{P}/export/datasets')] = (200, {'datasets': [], 'count': 0})
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'import_during_reload')
    assert by_name(data)['import_during_reload']['status'] == 'skip'
    assert not [p for _, p in f.requests if p.endswith('/unload')]


def test_the_routes_the_phases_use_are_routes_the_product_has():
    contract = json.loads(
        (Path(__file__).parents[2] / 'contracts/openapi/curation.json').read_text()
    )['paths']
    for path in (
        '/curation/projects/{project}/datasets/imports/{import_id}',
        '/curation/projects/{project}/jobs/{job_id}',
        '/curation/projects/{project}/crops',
    ):
        assert path in contract
    crops = contract['/curation/projects/{project}/crops']['get']['parameters']
    assert 'embedding_state' in {p['name'] for p in crops}
