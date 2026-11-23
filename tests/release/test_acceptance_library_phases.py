"""acceptance_run.sh --with-library against the fake HTTP server: the library_ingest and
send_to_project phases, and the option's effect on ingest and cleanup."""

from __future__ import annotations

import json
import subprocess
from typing import Any, cast

import pytest

from tests.release.test_acceptance_run import SCRIPT, P, _happy_routes, by_name, run


LIB = 'acc-test-lib'
L = f'/curation/projects/{LIB}'
N = 3  # photos the walk uploads


@pytest.fixture
def images(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    for i in range(N):
        (d / f'p{i}.jpg').write_bytes(b'x')
    return d


def _library_routes(
    *,
    job_counts: dict | None = None,
    finish: bool = True,
    job_status: str = 'completed',
    buckets_total: int = N,
) -> dict:
    routes = _happy_routes()
    life = {'created': False, 'deleted': False, 'sent': False, 'uploaded': False}
    dry = {'n_photos': N, 'n_items': 5, 'classes': [{'class_name': 'car', 'count': 5}]}
    result = job_counts or {
        'n_photos_copied': N,
        'n_items_copied': 5,
        'n_classes_copied': 1,
        'n_left_out_by_rules': 0,
    }

    def create(payload: str):
        body = json.loads(payload)
        if body['slug'] == LIB:
            assert body['kind'] == 'library', body
            life['created'] = True
            return 202, {'project': {'slug': LIB, 'status': 'building'}, 'job_id': 'jl'}
        return base_create(payload)

    base_create = cast('Any', routes[('POST', '/curation/projects')][1])

    def get_lib(_payload: str):
        if not life['created'] or life['deleted']:
            return 404, {'detail': 'nf'}
        return 200, {'slug': LIB, 'status': 'active', 'error': None}

    def delete_lib(_payload: str):
        life['deleted'] = True
        return 200, {'deleted': True}

    def send(payload: str):
        body = json.loads(payload)
        assert body['target'] == {'slug': 'acc-test'}, body
        assert body['selection'] == {'filter': {}}, body
        if body['dry_run']:
            return 200, {'dry_run': True, **dry, 'n_left_out_by_rules': 0, 'job_id': None}
        life['sent'] = True
        return 200, {'dry_run': False, **dry, 'n_left_out_by_rules': 0, 'job_id': 'send1'}

    def job(_payload: str):
        if not finish:
            return 200, {'id': 'send1', 'status': 'running', 'result': None}
        return 200, {'id': 'send1', 'status': job_status, 'result': result, 'error_code': 'boom'}

    def upload(_payload: str):
        life['uploaded'] = True
        return 200, {'ingested': N}

    def lib_status(_payload: str):
        return 200, {'total': N if life['uploaded'] else 0}

    def train_status(_payload: str):
        return 200, {'total': N if life['sent'] else 0}

    routes[('POST', '/curation/projects')] = (200, create)
    routes[('GET', L)] = (200, get_lib)
    routes[('DELETE', L)] = (200, delete_lib)
    routes[('POST', f'{L}/ingest/upload')] = (200, upload)
    routes[('GET', f'{L}/ingest/status')] = (200, lib_status)
    routes[('GET', f'{L}/library/timeline/buckets')] = (
        200,
        {
            'buckets': [
                {'key': '2019-06', 'count': 2},
                {'key': 'undated', 'count': 1},
            ],
            'undated_count': 1,
            'total': buckets_total,
        },
    )
    routes[('POST', f'{L}/library/send_to_project')] = (200, send)
    routes[('GET', f'{L}/jobs/send1')] = (200, job)
    routes[('GET', f'{P}/ingest/status')] = (200, train_status)
    return routes


_PHASES = 'project_create,library_ingest,send_to_project,ingest,teardown'


def test_with_library_both_phases_pass_and_ingest_is_skipped(fake, tmp_path, images):
    f = fake(_library_routes())
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)
    for name in ('library_ingest', 'send_to_project'):
        assert ph[name]['status'] == 'pass', ph[name]
        assert ph[name]['required'] is True
    assert ph['ingest']['status'] == 'skip'
    assert 'through the library' in ph['ingest']['message']
    assert f.count('POST', f'{P}/ingest/upload') == 0
    assert f.count('POST', f'{L}/ingest/upload') == 1
    evidence = json.dumps(ph['send_to_project']['evidence'])
    assert f'{N} photos, 5 items, 1 classes' in evidence
    assert f.count('DELETE', L) == 1, 'the library is deleted with the run'


def test_job_counts_that_differ_from_the_dry_run_fail_the_run(fake, tmp_path, images):
    counts = {'n_photos_copied': N - 1, 'n_items_copied': 5, 'n_classes_copied': 1}
    f = fake(_library_routes(job_counts=counts))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    ph = by_name(data)['send_to_project']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert f'copied {N - 1} photos' in ph['message']


def test_a_failed_job_fails_the_phase(fake, tmp_path, images):
    f = fake(_library_routes(job_status='failed'))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 1
    assert 'ended failed' in by_name(data)['send_to_project']['message']


def test_a_job_that_never_finishes_fails_at_the_timeout(fake, tmp_path, images):
    f = fake(_library_routes(finish=False))
    proc, data = run(
        f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images),
        '--phase-timeout', '2',
    )  # fmt: skip
    ph = by_name(data)['send_to_project']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert 'not finished within 2s' in ph['message']


def test_timeline_counts_that_do_not_add_up_fail_library_ingest(fake, tmp_path, images):
    f = fake(_library_routes(buckets_total=N + 1))
    proc, data = run(
        f, tmp_path, '--with-library', '--only', 'project_create,library_ingest',
        '--images-dir', str(images), '--phase-timeout', '1',
    )  # fmt: skip
    ph = by_name(data)['library_ingest']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert 'timeline buckets' in ph['message']
    assert f.count('DELETE', L) == 1, 'the library is deleted after a failure'


def test_without_the_option_both_phases_skip_and_ingest_runs(fake, tmp_path, images):
    f = fake(_library_routes())
    uploaded = {'v': False}

    def upload(_payload: str):
        uploaded['v'] = True
        return 200, {'ingested': N}

    f.routes[('POST', f'{P}/ingest/upload')] = (200, upload)
    f.routes[('GET', f'{P}/ingest/status')] = (200, lambda _p: (200, {'total': N * uploaded['v']}))
    proc, data = run(f, tmp_path, '--only', _PHASES, '--images-dir', str(images))
    ph = by_name(data)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ('library_ingest', 'send_to_project'):
        assert ph[name]['status'] == 'skip'
        assert '--with-library' in ph[name]['message']
        assert ph[name]['required'] is True  # --only makes every named phase required
    assert ph['ingest']['status'] == 'pass'
    assert f.count('POST', f'{L}/send_to_project') == 0
    assert f.count('POST', '/curation/projects') == 1


def test_the_library_phases_sit_between_project_create_and_ingest():
    names = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert names.index('project_create') < names.index('library_ingest')
    assert names.index('library_ingest') + 1 == names.index('send_to_project')
    assert names.index('send_to_project') + 1 == names.index('ingest')
