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
SENT = 'acc-test-sent'
S = f'/curation/projects/{SENT}'
IDS = [f'img{i}' for i in range(3)]  # the library's photos; part 1 takes the first half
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
    sent_status: str = 'active',
    sent_total: int | None = None,
    part2_status: str = 'completed',
    sent_classes: tuple[str, ...] = ('car',),
    rule_covers: int | None = None,
    send_honors_rule: bool = True,
) -> dict:
    """`rule_covers`: photos a block rule on the class covers (None: the library has no rule route
    use); `send_honors_rule`: False is a send that ignores the rule (left out 0, sends all)."""
    routes = _happy_routes()
    life = {
        'created': False,
        'deleted': False,
        'sent': False,
        'uploaded': False,
        'sent_new': False,
        'deleted_sent': False,
        'rule': False,
        'polls': 0,
    }
    out = (rule_covers or 0) if send_honors_rule else 0
    sent_n = N - out
    dry = {'n_photos': sent_n, 'n_items': 5, 'classes': [{'class_name': 'car', 'count': 5}]}
    result = job_counts or {
        'n_photos_copied': sent_n,
        'n_items_copied': 5,
        'n_classes_copied': 1,
        'n_left_out_by_rules': out,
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
        ids = body['selection'].get('image_ids')
        if ids is not None:  # the parts of the send to a new project
            part = {'new': 'p1', 'slug': 'p2'}['new' if 'new' in body['target'] else 'slug']
            left = out if part == 'p2' else 0  # the rule's photos sit in the second part
            n = len(ids) - left
            answer = {
                'dry_run': body['dry_run'],
                'n_photos': n,
                'n_items': n,
                'classes': dry['classes'],
            }
            if body['dry_run']:
                return 200, {**answer, 'n_left_out_by_rules': left, 'job_id': None}
            life['sent_new'] = True
            return 200, {**answer, 'n_left_out_by_rules': left, 'job_id': part}
        assert body['target'] == {'slug': 'acc-test'}, body
        assert body['selection'] == {'filter': {}}, body
        if body['dry_run']:
            return 200, {'dry_run': True, **dry, 'n_left_out_by_rules': out, 'job_id': None}
        life['sent'] = True
        return 200, {'dry_run': False, **dry, 'n_left_out_by_rules': out, 'job_id': 'send1'}

    def job(_payload: str):
        if not finish:
            return 200, {'id': 'send1', 'status': 'running', 'result': None}
        return 200, {'id': 'send1', 'status': job_status, 'result': result, 'error_code': 'boom'}

    def part_job(part: str, status: str):
        def job_view(_payload: str):
            n = 1 if part == 'p1' else 2 - out
            return 200, {'id': part, 'status': status, 'result': {'n_photos_copied': n},
                         'error_code': 'boom', 'error_message': 'x'}  # fmt: skip

        return job_view

    def get_sent(_payload: str):
        if not life['sent_new'] or life['deleted_sent']:
            return 404, {'detail': 'nf'}
        return 200, {'slug': SENT, 'status': sent_status}

    def delete_sent(_payload: str):
        life['deleted_sent'] = True
        return 200, {'deleted': True}

    def upload(_payload: str):
        life['uploaded'] = True
        return 200, {'ingested': N}

    def lib_status(_payload: str):
        return 200, {'total': N if life['uploaded'] else 0}

    def train_status(_payload: str):
        return 200, {'total': sent_n if life['sent'] else 0}

    def create_rule(payload: str):
        body = json.loads(payload)
        assert body == {
            'subject_kind': 'class',
            'subject': {'class_name': 'car'},
            'level': 'block',
        }, body
        life['rule'] = True
        return 200, {'rule': {'rule_id': 'r1', 'n_excluded': None}, 'sweep_job_id': None}

    def list_rules(_payload: str):
        life['polls'] += 1
        n = rule_covers if life['polls'] > 1 else None  # the count is unknown at first
        return 200, {'rules': [{'rule_id': 'r1', 'n_excluded': n}], 'options': {}}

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
    if rule_covers is not None:
        routes[('POST', f'{L}/library/exclusions')] = (200, create_rule)
        routes[('GET', f'{L}/library/exclusions')] = (200, list_rules)

    def bucket_photos(_payload: str, query: dict):
        ids = IDS[:2] if query['bucket'] == ['2019-06'] else IDS[2:]
        return 200, {'photos': [{'image_id': i} for i in ids], 'next_cursor': None, 'total': N}

    routes[('GET', f'{L}/library/timeline/photos')] = (200, bucket_photos)
    routes[('GET', f'{L}/jobs/p1')] = (200, part_job('p1', 'completed'))
    routes[('GET', f'{L}/jobs/p2')] = (200, part_job('p2', part2_status))
    routes[('GET', S)] = (200, get_sent)
    routes[('DELETE', S)] = (200, delete_sent)
    routes[('GET', f'{S}/ingest/status')] = (
        200,
        {'total': sent_n if sent_total is None else sent_total},
    )
    routes[('GET', f'{S}/classes')] = (
        200,
        {'classes': [{'class_name': c} for c in sent_classes]},
    )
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
    assert f.count('DELETE', S) == 1, 'the project the parts built is deleted with the run'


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
    assert f.count('POST', f'{L}/library/send_to_project') == 0
    assert f.count('POST', '/curation/projects') == 1


def test_the_library_phases_sit_between_project_create_and_ingest():
    names = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert names.index('project_create') < names.index('library_ingest')
    assert names.index('library_ingest') + 1 == names.index('exclusion_rule')
    assert names.index('exclusion_rule') + 1 == names.index('send_to_project')
    assert names.index('send_to_project') + 1 == names.index('ingest')


_RULE_PHASES = 'project_create,library_ingest,exclusion_rule,send_to_project,ingest,teardown'


def _run_rule(f, tmp_path, images, *extra):
    return run(
        f, tmp_path, '--with-library', '--exclude-class', 'car', '--only', _RULE_PHASES,
        '--images-dir', str(images), *extra,
    )  # fmt: skip


def test_a_rule_covering_some_photos_leaves_them_out_of_the_send(fake, tmp_path, images):
    f = fake(_library_routes(rule_covers=1))
    proc, data = _run_rule(f, tmp_path, images)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)
    assert ph['exclusion_rule']['status'] == 'pass', ph['exclusion_rule']
    assert ph['exclusion_rule']['required'] is True
    assert ph['send_to_project']['status'] == 'pass', ph['send_to_project']
    evidence = json.dumps(ph['exclusion_rule']['evidence'] + ph['send_to_project']['evidence'])
    assert 'rule covers 1 of 3 photos' in evidence
    assert f'training project acc-test holds {N - 1} sent photos' in evidence
    assert 'left out by rules 1' in evidence
    assert f.count('POST', f'{L}/library/exclusions') == 1


def test_a_send_that_ignores_the_rule_fails_the_run(fake, tmp_path, images):
    f = fake(_library_routes(rule_covers=1, send_honors_rule=False))
    proc, data = _run_rule(f, tmp_path, images)
    ph = by_name(data)['send_to_project']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert 'left out by rules 0' in ph['message']


@pytest.mark.parametrize('covers', [0, N])
def test_a_rule_that_covers_no_photo_or_every_photo_fails(fake, tmp_path, images, covers):
    f = fake(_library_routes(rule_covers=covers))
    proc, data = _run_rule(f, tmp_path, images)
    ph = by_name(data)['exclusion_rule']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert f'covers {covers} of {N} photos' in ph['message']


def test_without_the_option_the_rule_phase_skips_and_the_send_expects_no_left_out(
    fake, tmp_path, images
):
    f = fake(_library_routes())
    proc, data = run(
        f, tmp_path, '--with-library', '--only', _RULE_PHASES, '--images-dir', str(images)
    )
    ph = by_name(data)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert ph['exclusion_rule']['status'] == 'skip'
    assert '--exclude-class' in ph['exclusion_rule']['message']
    assert ph['send_to_project']['status'] == 'pass'
    assert f.count('POST', f'{L}/library/exclusions') == 0


def test_a_send_that_leaves_photos_out_without_a_rule_fails(fake, tmp_path, images):
    f = fake(_library_routes(rule_covers=1))
    proc, data = run(
        f, tmp_path, '--with-library', '--only', _RULE_PHASES, '--images-dir', str(images)
    )
    assert proc.returncode == 1
    assert 'left out by rules 1' in by_name(data)['send_to_project']['message']


def test_exclude_class_needs_with_library():
    proc = subprocess.run(
        ['bash', str(SCRIPT), '--exclude-class', 'car', '--only', 'health'],
        capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    assert proc.returncode == 2
    assert '--with-library' in proc.stderr


def _posts(f) -> list[dict]:
    return [
        json.loads(r[2])
        for r in f.raw
        if r[:2] == ('POST', f'{L}/library/send_to_project') and r[2]
    ]


def test_the_library_goes_to_a_new_project_in_two_parts_back_to_back(fake, tmp_path, images):
    f = fake(_library_routes())
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)['send_to_project']
    assert ph['status'] == 'pass', ph
    real = [b for b in _posts(f) if b['selection'].get('image_ids') and not b['dry_run']]
    assert [len(b['selection']['image_ids']) for b in real] == [1, 2]
    assert 'new' in real[0]['target']
    assert real[1]['target'] == {'slug': SENT}
    assert real[0]['target']['new']['slug'] == SENT
    calls = [(r[0], r[1]) for r in f.raw]
    first_poll = calls.index(('GET', f'{L}/jobs/p1'))
    posted = [
        i for i, r in enumerate(f.raw) if r[0] == 'POST' and r[1] == f'{L}/library/send_to_project'
    ]
    assert posted[-1] < first_poll, 'both parts are posted before the first job is polled'
    evidence = json.dumps(ph['evidence'])
    assert f'new project {SENT} active with {N} photos' in evidence
    assert 'classes merged by name: car' in evidence


def test_a_new_project_that_is_not_active_after_the_parts_fails(fake, tmp_path, images):
    f = fake(_library_routes(sent_status='building'))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    ph = by_name(data)['send_to_project']
    assert proc.returncode == 1
    assert 'not active' in ph['message']
    assert f.count('DELETE', S) == 1


def test_a_photo_count_that_is_not_each_photo_once_fails(fake, tmp_path, images):
    f = fake(_library_routes(sent_total=N + 1))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 1
    assert 'each photo once' in by_name(data)['send_to_project']['message']


def test_a_part_job_that_fails_fails_the_phase(fake, tmp_path, images):
    f = fake(_library_routes(part2_status='failed'))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 1
    assert 'part job p2 ended failed' in by_name(data)['send_to_project']['message']


def test_classes_that_repeat_by_name_fail_the_phase(fake, tmp_path, images):
    f = fake(_library_routes(sent_classes=('car', 'car')))
    proc, data = run(f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images))
    assert proc.returncode == 1
    assert 'repeat by name: car' in by_name(data)['send_to_project']['message']


def _empty_library_routes() -> dict:
    # a library whose status, month counts and total all agree on 0 photos
    routes = _library_routes()
    routes[('GET', f'{L}/ingest/status')] = (200, {'total': 0})
    routes[('GET', f'{L}/library/timeline/buckets')] = (
        200,
        {'buckets': [], 'undated_count': 0, 'total': 0},
    )
    return routes


def test_an_images_dir_without_photos_fails_library_ingest(fake, tmp_path):
    # the p4b walk reported PASS for a library that stored 0 photos: the `fail` of the image
    # list ran inside a process substitution and never reached the phase
    empty = tmp_path / 'empty'
    empty.mkdir()
    f = fake(_empty_library_routes())
    proc, data = run(
        f, tmp_path, '--with-library', '--only', 'project_create,library_ingest',
        '--images-dir', str(empty), '--phase-timeout', '1',
    )  # fmt: skip
    ph = by_name(data)['library_ingest']
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert ph['status'] == 'fail', ph
    assert 'no images in' in json.dumps(ph['evidence'])
    assert f.count('POST', f'{L}/ingest/upload') == 0


def test_a_fail_inside_a_command_substitution_marks_the_phase_failed(tmp_path):
    # `exit` in $(...) leaves only the subshell; the marker is what the phase runner reads
    ev = tmp_path / 'ev.x'
    script = (
        f'WORKDIR={tmp_path}; source {SCRIPT.parent}/acceptance_lib.sh; EV_FILE={ev}; '
        'x="$(fail boom)"; echo "continued rc=$?"'
    )
    proc = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, timeout=30, check=False
    )
    assert 'continued' in proc.stdout, proc.stderr
    assert (tmp_path / 'ev.x.failed').exists()
    assert 'FAIL: boom' in ev.read_text()


def test_a_symlinked_photo_is_uploaded(fake, tmp_path):
    # a folder of links to a big set is how an operator makes a small subset
    real = tmp_path / 'real'
    real.mkdir()
    links = tmp_path / 'links'
    links.mkdir()
    for i in range(N):
        (real / f'p{i}.jpg').write_bytes(b'x')
        (links / f'p{i}.jpg').symlink_to(real / f'p{i}.jpg')
    f = fake(_library_routes())
    proc, data = run(
        f, tmp_path, '--with-library', '--only', 'project_create,library_ingest',
        '--images-dir', str(links),
    )  # fmt: skip
    assert by_name(data)['library_ingest']['status'] == 'pass', proc.stdout
    assert f.count('POST', f'{L}/ingest/upload') == 1
    assert 'uploaded 3 images' in json.dumps(by_name(data)['library_ingest']['evidence'])


def test_teardown_waits_for_every_extra_project_to_go(fake, tmp_path, images):
    routes = _library_routes()
    routes[('DELETE', L)] = (202, {'project': {'slug': LIB, 'status': 'deleting'}, 'job_id': 'pd'})
    f = fake(routes)  # the library keeps resolving: its delete job never finishes
    _proc, data = run(
        f, tmp_path, '--with-library', '--only', _PHASES, '--images-dir', str(images),
        extra_env={'ACC_GONE_S': '1'},
    )  # fmt: skip
    ph = by_name(data)['teardown']
    assert ph['status'] == 'fail', ph
    assert f'project {LIB} still resolves after 1s' in ph['message'], ph
