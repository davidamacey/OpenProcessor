"""Offline tests of the chapter 4 gate scripts (scripts/validation/ch4_*): fakes stand in for the
stack's API and its psql, so what is proved is the scripts' own logic. The runs against a real stack
are the gate's (pending gate run)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts' / 'validation'
IMAGE = '11111111-1111-4111-8111-111111111111'
IMAGE_2 = '22222222-2222-4222-8222-222222222222'
PERSON = '33333333-3333-4333-8333-333333333333'


@pytest.fixture(autouse=True)
def _person_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripts under test send the person's key (`OP_API_KEY`); their fake APIs ignore it."""
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'c3' * 32)


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py')
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


load = _load('ch4_load_library')
erase = _load('ch4_erasure_live')
live_api = sys.modules['ch4_live_api']


# ---- ch4_load_library


class FakeApi:
    """Answers by method and path prefix; records every call and every event wait."""

    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, str, Any, Any]] = []
        self.event_waits: list[tuple[str, float]] = []

    def _answer(self, method: str, path: str, body: Any = None, headers: Any = None) -> Any:
        self.calls.append((method, path, body, headers))
        for (m, prefix), value in self.routes.items():
            if m == method and path.startswith(prefix):
                if isinstance(value, list):  # a sequence of answers, the last one repeats
                    return value.pop(0) if len(value) > 1 else value[0]
                return value
        raise live_api.ApiError(404, method, path, 'not served')

    def get(self, path: str) -> Any:
        return self._answer('GET', path)

    def post(self, path: str, body: Any = None, headers: Any = None) -> Any:
        return self._answer('POST', path, body, headers)

    def status_of(self, path: str) -> int:
        try:
            self._answer('GET', path)
        except live_api.ApiError as exc:
            return exc.status
        return 200

    def wait_event(self, path: str, wait_s: float) -> bool:
        self.event_waits.append((path, wait_s))
        return True


PREFIX = '/curation/projects/lib'
PROGRESS = {'discovered': 4, 'failed': 0, 'ingested': 4, 'processed': 4}
PEOPLE_STATUS = {'faces_total': 9, 'faces_unassigned': 2, 'last_run_at': '2026-11-24T10:00:00Z'}


def run_routes(statuses: list[dict[str, Any]], **extra: Any) -> dict[tuple[str, str], Any]:
    return {
        ('GET', '/curation/projects?'): {
            'projects': [{'slug': 'lib', 'prefix': PREFIX, 'status': 'active', 'kind': 'library'}]
        },
        ('GET', f'{PREFIX}/ingest/sources'): {'items': []},
        ('POST', f'{PREFIX}/ingest/sources/s1/run'): {'run_id': 'r1'},
        ('POST', f'{PREFIX}/ingest/sources'): {
            'source_id': 's1',
            'name': 'coco',
            'folder': '/d/coco',
        },
        ('GET', f'{PREFIX}/ingest/bulk/r1/failures'): extra.get(
            'failures', {'items': [], 'total': 0, 'next_cursor': None, 'limit': 500}
        ),
        ('GET', f'{PREFIX}/ingest/bulk/r1'): statuses,
        ('GET', f'{PREFIX}/jobs?kind=library_metadata_scan'): extra.get('scans', {'items': []}),
        ('GET', f'{PREFIX}/jobs?kind=library_people_group'): extra.get('groups', {'items': []}),
        ('GET', f'{PREFIX}/library/people/grouping/status'): extra.get('people', PEOPLE_STATUS),
        ('GET', f'{PREFIX}/library'): {'videos_total': 3, 'tracks_total': 1},
    }


def args_of(**kw: Any):
    base = {
        'project': 'lib',
        'folder': '/d/coco',
        'create': None,
        'name': None,
        'extensions': None,
        'timeout': 60.0,
    }
    return type('Args', (), {**base, **kw})()


def test_a_run_waits_on_the_events_until_the_run_ends_then_reports_counts():
    api = FakeApi(
        run_routes(
            [
                {'status': 'running', 'progress': PROGRESS},
                {'status': 'running', 'progress': PROGRESS},
                {'status': 'completed', 'progress': PROGRESS},
            ]
        )
    )
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert report['status'] == 'completed'
    assert report['progress']['ingested'] == 4
    assert report['failures'] == []
    assert report['timed_out'] is False
    assert [p for p, _ in api.event_waits] == [f'{PREFIX}/events'] * 2
    assert api.calls[2][2] == {'name': 'coco', 'backend': 'folder', 'folder': '/d/coco'}


def _scan(status: str, job_id: str = 'm1') -> dict[str, Any]:
    return {'id': job_id, 'status': status, 'result': {'videos': 3, 'gpx_files': 1}}


def test_a_library_run_waits_for_the_metadata_scan_it_started_and_reports_its_counts():
    done = {'status': 'completed', 'progress': PROGRESS}
    old = {'items': [_scan('completed', 'm0')]}
    api = FakeApi(
        run_routes(
            [done],
            scans=[
                old,
                {'items': [_scan('running'), _scan('completed', 'm0')]},
                {'items': [_scan('completed')]},
            ],
        )
    )
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert report['metadata_scan'] == {
        'job_id': 'm1',
        'status': 'completed',
        'result': {'videos': 3, 'gpx_files': 1},
        'timed_out': False,
    }
    assert report['library'] == {'videos_total': 3, 'tracks_total': 1}


def test_a_run_that_started_no_metadata_scan_reports_none():
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}]))
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert report['metadata_scan'] is None
    assert 'library' not in report


def test_a_metadata_scan_that_does_not_end_in_time_exits_3():
    scans = [{'items': []}, {'items': [_scan('running')]}]
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}], scans=scans))
    ticks = iter([0.0, 0.0, 1.0, 100.0, 200.0, 300.0, 400.0, 500.0])
    report, code = load.run_folder(api, args_of(timeout=10.0), clock=lambda: next(ticks))
    assert code == 3
    assert report['metadata_scan']['timed_out'] is True


def test_a_failed_metadata_scan_exits_1():
    scans = [{'items': []}, {'items': [_scan('failed')]}]
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}], scans=scans))
    report, code = load.run_folder(api, args_of())
    assert code == 1
    assert report['metadata_scan']['status'] == 'failed'


def _group(status: str, job_id: str = 'g1') -> dict[str, Any]:
    return {'id': job_id, 'status': status, 'result': {'faces': 9, 'persons': 2}}


def test_a_library_run_waits_for_the_people_grouping_it_started_and_reports_the_people_status():
    done = {'status': 'completed', 'progress': PROGRESS}
    groups = [
        {'items': [_group('completed', 'g0')]},
        {'items': [_group('running'), _group('completed', 'g0')]},
        {'items': [_group('completed'), _group('completed', 'g0')]},
    ]
    api = FakeApi(run_routes([done], groups=groups))
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert report['people'] == {
        'job_id': 'g1',
        'status': 'completed',
        'result': {'faces': 9, 'persons': 2},
        'timed_out': False,
    }
    assert report['people_status'] == PEOPLE_STATUS


def test_a_library_run_that_started_no_grouping_still_reports_the_people_status():
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}]))
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert report['people'] is None
    assert report['people_status'] == PEOPLE_STATUS


def test_a_people_grouping_that_does_not_end_in_time_exits_3():
    groups = [{'items': []}, {'items': [_group('running')]}]
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}], groups=groups))
    ticks = iter([0.0, 0.0, 1.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
    report, code = load.run_folder(api, args_of(timeout=10.0), clock=lambda: next(ticks))
    assert code == 3
    assert report['people']['timed_out'] is True


def test_a_failed_people_grouping_exits_1():
    groups = [{'items': []}, {'items': [_group('failed')]}]
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}], groups=groups))
    report, code = load.run_folder(api, args_of())
    assert code == 1
    assert report['people']['status'] == 'failed'


def test_a_workspace_run_reads_no_people_routes():
    api = FakeApi(run_routes([{'status': 'completed', 'progress': PROGRESS}]))
    api.routes[('GET', '/curation/projects?')] = {
        'projects': [{'slug': 'lib', 'prefix': PREFIX, 'status': 'active', 'kind': 'workspace'}]
    }
    report, code = load.run_folder(api, args_of())
    assert code == 0
    assert 'people' not in report
    assert not [c for c in api.calls if 'people' in c[1] or 'group' in c[1]]


def test_a_run_with_failures_lists_each_file_and_its_served_reason_and_exits_1():
    failed = {**PROGRESS, 'failed': 1}
    page = {
        'items': [{'path': '/d/coco/a.jpg', 'error': 'unreadable', 'error_kind': 'decode'}],
        'total': 1,
        'next_cursor': None,
        'limit': 500,
    }
    api = FakeApi(
        run_routes([{'status': 'completed_with_errors', 'progress': failed}], failures=page)
    )
    report, code = load.run_folder(api, args_of())
    assert code == 1
    assert report['failures'] == page['items']
    assert report['failures_total'] == 1


def test_a_run_that_does_not_end_in_time_is_reported_as_timed_out_with_code_3():
    api = FakeApi(run_routes([{'status': 'running', 'progress': PROGRESS}]))
    ticks = iter([0.0, 5.0, 11.0, 20.0, 30.0, 40.0])
    run, timed_out = load.wait_for_run(api, PREFIX, 'r1', 10.0, clock=lambda: next(ticks))
    assert timed_out
    assert run['status'] == 'running'
    assert all(wait <= 10.0 for _, wait in api.event_waits)


def test_a_missing_project_is_an_error_unless_the_run_may_create_it():
    routes = run_routes([{'status': 'completed', 'progress': PROGRESS}])
    routes[('GET', '/curation/projects?')] = {'projects': []}
    with pytest.raises(live_api.ApiError, match='no project'):
        load.run_folder(FakeApi(routes), args_of())
    row = {'slug': 'lib', 'prefix': PREFIX, 'status': 'active'}
    routes[('GET', '/curation/projects?')] = [{'projects': []}, {'projects': [row]}]
    routes[('POST', '/curation/projects')] = {
        'project': {'slug': 'lib', 'prefix': PREFIX, 'status': 'building'}
    }
    api = FakeApi(routes)
    _report, code = load.run_folder(api, args_of(create='library'))
    assert code == 0
    create = next(c for c in api.calls if c[0] == 'POST' and c[1] == '/curation/projects')
    assert create[2]['kind'] == 'library'
    assert create[3]['Idempotency-Key']


def _project_rows(*statuses: str) -> dict[tuple[str, str], Any]:
    rows = [
        {'projects': [{'slug': 'lib', 'prefix': PREFIX, 'status': status}]} for status in statuses
    ]
    return {('GET', '/curation/projects?'): rows}


def test_a_project_that_is_still_building_is_waited_for_until_it_is_active():
    api = FakeApi(_project_rows('building', 'building', 'active'))
    naps: list[float] = []
    row = load.wait_active(api, 'lib', 60.0, sleep=naps.append)
    assert row['status'] == 'active'
    assert naps == [load.ACTIVE_POLL_S] * 2


def test_the_wait_for_active_is_bounded_and_a_failed_project_is_refused_at_once():
    ticks = iter(range(0, 1000, 100))
    with pytest.raises(live_api.ApiError, match="'building'"):
        load.wait_active(
            FakeApi(_project_rows('building')),
            'lib',
            250.0,
            clock=lambda: next(ticks),
            sleep=lambda _s: None,
        )
    naps: list[float] = []
    with pytest.raises(live_api.ApiError, match="'failed'"):
        load.wait_active(FakeApi(_project_rows('failed')), 'lib', 60.0, sleep=naps.append)
    assert naps == []


def test_a_run_into_a_project_that_was_just_created_waits_for_it_to_be_active(monkeypatch):
    routes = run_routes([{'status': 'completed', 'progress': PROGRESS}])
    routes[('POST', '/curation/projects')] = {
        'project': {'slug': 'lib', 'prefix': PREFIX, 'status': 'building'}
    }
    building = {'slug': 'lib', 'prefix': PREFIX, 'status': 'building'}
    active = {**building, 'status': 'active'}
    routes[('GET', '/curation/projects?')] = [
        {'projects': []},
        {'projects': [building]},
        {'projects': [active]},
    ]
    api = FakeApi(routes)
    monkeypatch.setattr(load.time, 'sleep', lambda _s: None)  # the poll pause only
    _report, code = load.run_folder(api, args_of(create='library'))
    assert code == 0
    first_source_call = next(i for i, c in enumerate(api.calls) if 'ingest/sources' in c[1])
    last_project_read = max(
        i for i, c in enumerate(api.calls) if c[1].startswith('/curation/projects?')
    )
    assert last_project_read < first_source_call


def test_every_create_sends_a_fresh_idempotency_key_so_a_deleted_slug_can_be_made_again():
    keys = []
    for _ in range(2):
        api = FakeApi({('POST', '/curation/projects'): {'project': {'slug': 'x'}}})
        load.create_project(api, 'x', 'workspace', None)
        keys.append(api.calls[0][3]['Idempotency-Key'])
    assert keys[0] != keys[1]
    assert all(8 <= len(k) <= 200 for k in keys)


def test_the_create_command_prints_a_project_that_exists_and_does_not_post_again():
    row = {'slug': 'x', 'prefix': PREFIX, 'status': 'active'}
    api = FakeApi({('GET', '/curation/projects?'): {'projects': [row]}})
    assert load.ensure_project(api, 'x', 'library', None) == row
    assert [c for c in api.calls if c[0] == 'POST'] == []
    missing = FakeApi(
        {
            ('GET', '/curation/projects?'): {'projects': []},
            ('POST', '/curation/projects'): {'project': {'slug': 'x'}},
        }
    )
    assert load.ensure_project(missing, 'x', 'library', None) == {'slug': 'x'}


def test_a_source_name_taken_by_another_folder_is_refused_and_the_same_folder_is_reused():
    existing = {'items': [{'name': 'coco', 'folder': '/d/other', 'source_id': 's0'}]}
    api = FakeApi({('GET', f'{PREFIX}/ingest/sources'): existing})
    with pytest.raises(live_api.ApiError, match='another folder'):
        load.ensure_source(api, PREFIX, 'coco', '/d/coco', None)
    same = FakeApi(
        {
            ('GET', f'{PREFIX}/ingest/sources'): {
                'items': [{**existing['items'][0], 'folder': '/d/coco'}]
            }
        }
    )
    assert load.ensure_source(same, PREFIX, 'coco', '/d/coco', None)['source_id'] == 's0'
    assert [c for c in same.calls if c[0] == 'POST'] == []


def test_send_takes_the_first_photos_of_the_timeline_page_by_page_and_dry_runs_on_request():
    pages = [
        {'photos': [{'image_id': f'i{n}'} for n in range(3)], 'next_cursor': 'c1'},
        {'photos': [{'image_id': f'i{n}'} for n in range(3, 6)], 'next_cursor': None},
    ]
    api = FakeApi(
        {
            ('GET', '/curation/projects?'): {
                'projects': [{'slug': 'lib', 'prefix': PREFIX, 'status': 'active'}]
            },
            ('GET', f'{PREFIX}/library/timeline/buckets'): {
                'buckets': [{'key': '2026-07', 'count': 6}]
            },
            ('GET', f'{PREFIX}/library/timeline/photos'): pages,
            ('POST', f'{PREFIX}/library/send_to_project'): {'n_photos': 5, 'dry_run': True},
        }
    )
    args = type('A', (), {'project': 'lib', 'target': 'train', 'count': 5, 'dry_run': True})()
    report, code = load.send_photos(api, args)
    assert code == 0
    assert report['selected'] == 5
    sent = api.calls[-1][2]
    assert sent == {
        'selection': {'image_ids': ['i0', 'i1', 'i2', 'i3', 'i4']},
        'target': {'slug': 'train'},
        'dry_run': True,
    }


def test_send_refuses_a_count_the_wire_cannot_take():
    args = type('A', (), {'project': 'lib', 'target': 't', 'count': 5001, 'dry_run': False})()
    with pytest.raises(live_api.ApiError, match='--count'):
        load.send_photos(FakeApi({}), args)


@pytest.mark.parametrize('script', ['ch4_load_library.py', 'ch4_erasure_live.py'])
def test_the_scripts_have_a_help_that_names_what_they_do(script):
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), '--help'],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0
    assert 'Exit codes' in done.stdout


def test_an_api_error_is_a_usage_error_with_code_2(capsys):
    assert load.main(['--api', 'http://127.0.0.1:9', 'create', 'x', '--kind', 'library']) == 2
    assert 'ch4_load_library' in capsys.readouterr().err


# ---- ch4_erasure_live


class FakePsql:
    """Answers a query by the first rule whose text it contains; every query is recorded."""

    def __init__(self, rules: list[tuple[str, Any]]) -> None:
        self.rules = rules
        self.queries: list[str] = []
        self.calls = 0  # psql processes the tool would start

    def batch(self, statements: list[str]) -> list[list[list[str]]]:
        self.calls += 1
        return [
            [] if sql.startswith(('CREATE TEMP', 'INSERT INTO', 'ANALYZE')) else self._answer(sql)
            for sql in statements
        ]

    def rows(self, sql: str) -> list[list[str]]:
        self.calls += 1
        return self._answer(sql)

    def _answer(self, sql: str) -> list[list[str]]:
        self.queries.append(sql)
        for needle, answer in self.rules:
            if needle in sql:
                return answer(sql) if callable(answer) else answer
        raise AssertionError(f'unexpected query: {sql[:120]}')


def snapshot_of(**over: Any) -> dict[str, Any]:
    snap = {
        'project': 'lib',
        'prefix': PREFIX,
        'mode': 'trash',
        'person': None,
        'subject': {
            'photo_key': [10, 11],
            'item_key': [20],
            'face_key': [30],
            'box_key': [],
            'entity_key': [],
            'image_id': [IMAGE, IMAGE_2],
        },
        'before': {'public.photos.photo_key': 2, 'public.items.item_key': 1},
        'vector_before': {'vec.v1_i_pe.subject_key': 1},
        'vector_samples': [{'table': 'vec.v1_i_pe', 'kind': 'item_key', 'vectors': ['[0.1,0.2]']}],
        'served_kept': {
            'n_photos': 1,
            'projects': [{'project': 'train', 'n_photos': 1}],
            'sentence': 's',
        },
        'copies': [
            {'photo_key': 50, 'project': 'train', 'protected': True},
            {'photo_key': 51, 'project': 'other', 'protected': False},
        ],
    }
    snap.update(over)
    return snap


def clean_psql(**over: Any) -> FakePsql:
    rules = {
        'information_schema.columns': [
            ['public', 'photos', 'photo_key', 'bigint'],
            ['public', 'items', 'item_key', 'bigint'],
            ['public', 'photos', 'image_id', 'uuid'],
            ['public', 'odd', 'photo_key', 'numeric'],
        ],
        'information_schema.tables WHERE table_schema': [['v1_i_pe']],
        'SELECT count(*)': [['0']],
        'embedding <=>': [['99'], ['98']],
        'FROM photos WHERE photo_key': [['50']],
    }
    rules.update(over)
    return FakePsql(list(rules.items()))


class StatusApi:
    def __init__(self, status: int = 404) -> None:
        self.status = status

    def status_of(self, _path: str) -> int:
        return self.status


def failed_names(checks: list[dict[str, Any]]) -> list[str]:
    return [c['name'] for c in checks if not c['ok']]


def test_a_clean_erase_passes_every_check_and_the_kept_copy_is_the_one_the_dry_run_named():
    checks = erase.run_checks(clean_psql(), StatusApi(), snapshot_of(), set(), None)
    assert failed_names(checks) == []
    assert len(checks) == 7


SCOPED_COLUMNS = [
    ['public', 'photos', 'photo_key', 'bigint'],
    ['public', 'photos', 'image_id', 'uuid'],
    ['public', 'photos', 'project_id', 'uuid'],
    ['public', 'photo_provenance', 'origin_image_id', 'uuid'],
    ['public', 'photo_provenance', 'origin_project_slug', 'text'],
    ['public', 'photo_provenance', 'project_id', 'uuid'],
]


def scoped_psql(by_project: list[list[str]], by_origin: list[list[str]]) -> FakePsql:
    return clean_psql(
        **{
            'information_schema.columns': SCOPED_COLUMNS,
            'JOIN public.projects': by_project,
            'coalesce(': by_origin,
        }
    )


def test_the_same_file_in_another_library_and_a_copy_of_another_origin_are_not_leftovers():
    psql = scoped_psql([['people', '13'], ['train', '14']], [['people', '14']])
    checks = erase.run_checks(psql, StatusApi(), snapshot_of(), set(), None)
    assert failed_names(checks) == []
    info = next(c for c in checks if c['name'].startswith('other projects keep'))
    assert info['detail'] == {
        'public.photos.image_id': {'people': 13, 'train': 14},
        'public.photo_provenance.origin_image_id': {'people': 14},
    }


def test_a_row_of_the_erased_project_or_a_copy_that_still_names_it_as_origin_is_a_leftover():
    psql = scoped_psql([['lib', '2'], ['people', '13']], [['lib', '1'], ['people', '14']])
    checks = erase.run_checks(psql, StatusApi(), snapshot_of(), set(), None)
    bad = next(c for c in checks if c['name'] == 'no table names the erased keys')
    assert not bad['ok']
    assert bad['detail'] == {
        'public.photos.image_id': 2,
        'public.photo_provenance.origin_image_id': 1,
    }


def test_the_snapshot_counts_only_the_erased_projects_own_rows_and_names_the_others():
    psql = scoped_psql([['lib', '2'], ['people', '13']], [['people', '14']])
    own, elsewhere = erase.split_hits(psql, erase.discover(psql), snapshot_of()['subject'], 'lib')
    assert own['public.photos.image_id'] == 2
    assert own['public.photo_provenance.origin_image_id'] == 0
    assert elsewhere == {
        'public.photos.image_id': {'people': 13},
        'public.photo_provenance.origin_image_id': {'people': 14},
    }


def test_a_table_the_catalogue_does_not_know_that_still_names_a_key_is_found():
    psql = clean_psql(**{'SELECT count(*)': [['3']]})
    checks = erase.run_checks(psql, StatusApi(), snapshot_of(), set(), None)
    bad = next(c for c in checks if c['name'] == 'no table names the erased keys')
    assert not bad['ok']
    assert bad['detail']['public.items.item_key'] == 3


def test_a_named_leftover_is_allowed_and_only_that_one():
    psql = clean_psql(**{'SELECT count(*)': [['3']]})
    allow = {'public.photos.photo_key', 'public.items.item_key', 'public.photos.image_id'}
    names = failed_names(erase.run_checks(psql, StatusApi(), snapshot_of(), allow, None))
    assert names == ['no vector table holds a row']  # the vector tables are not on the allow list


def test_a_vector_neighbour_that_is_an_erased_key_fails_the_vector_query():
    snap = snapshot_of()
    snap['subject']['item_key'] = [20, 99]
    psql = clean_psql()
    names = failed_names(erase.run_checks(psql, StatusApi(), snap, set(), None))
    assert names == ['the vector queries find no erased key']


def test_a_served_route_that_still_answers_fails_the_api_check():
    names = failed_names(erase.run_checks(clean_psql(), StatusApi(200), snapshot_of(), set(), None))
    assert names == ['the served routes answer 404 for the erased']


def test_the_person_route_is_asked_too_for_a_forget():
    seen: list[str] = []

    class Api:
        def status_of(self, path: str) -> int:
            seen.append(path)
            return 404

    snap = snapshot_of(mode='person', person=PERSON)
    erase._api_checks(Api(), snap)
    assert f'{PREFIX}/library/people/{PERSON}' in seen


def test_a_kept_copy_that_is_gone_or_a_copy_no_model_saw_that_stayed_fails_the_kept_check():
    gone = clean_psql(**{'FROM photos WHERE photo_key': []})
    assert 'the copies kept for models are what the dry run said' in failed_names(
        erase.run_checks(gone, StatusApi(), snapshot_of(), set(), None)
    )
    stayed = clean_psql(**{'FROM photos WHERE photo_key': [['50'], ['51']]})
    names = failed_names(erase.run_checks(stayed, StatusApi(), snapshot_of(), set(), None))
    assert names == ['the copies kept for models are what the dry run said']


def test_a_dry_run_that_names_other_projects_than_the_ones_that_stayed_fails():
    snap = snapshot_of()
    snap['served_kept']['projects'] = [{'project': 'elsewhere', 'n_photos': 1}]
    names = failed_names(erase.run_checks(clean_psql(), StatusApi(), snap, set(), None))
    assert names == ['the copies kept for models are what the dry run said']


def test_a_snapshot_with_no_rows_is_a_failed_check_not_a_pass():
    snap = snapshot_of(before={})
    names = failed_names(erase.run_checks(clean_psql(), StatusApi(), snap, set(), None))
    assert names == ['the snapshot had rows to erase']


def test_a_file_in_the_store_that_carries_an_image_id_is_found(tmp_path):
    (tmp_path / 'derived' / IMAGE).mkdir(parents=True)
    (tmp_path / 'derived' / IMAGE / 'thumb.jpg').write_text('x')
    (tmp_path / 'derived' / 'other.jpg').write_text('x')
    found = erase.files_naming(tmp_path, [IMAGE])
    assert sorted(Path(p).name for p in found) == [IMAGE, 'thumb.jpg']
    assert erase.files_naming(tmp_path, [IMAGE_2]) == []
    with pytest.raises(erase.AccessError, match='narrow'):
        erase.files_naming(tmp_path, [IMAGE], limit=1)


def test_text_columns_get_a_literal_for_uuid_and_integer_text():
    assert erase.literal([IMAGE_2], 'text') == f"ARRAY['{IMAGE_2}']::text[]"
    assert erase.literal([7], 'text') == "ARRAY['7']::text[]"
    assert erase.literal([], 'text') == 'ARRAY[]::text[]'


def test_literals_refuse_what_is_not_a_key_so_nothing_is_injected():
    assert erase.literal([1, 2], 'bigint') == 'ARRAY[1,2]::bigint[]'
    assert erase.literal([], 'uuid') == 'ARRAY[]::uuid[]'
    with pytest.raises(ValueError, match='invalid literal'):
        erase.literal(['1); DROP TABLE photos; --'], 'bigint')
    with pytest.raises(erase.AccessError):
        erase.literal(["x' OR '1'='1"], 'uuid')
    with pytest.raises(erase.AccessError):
        erase.literal(["x' OR '1'='1"], 'text')
    with pytest.raises(erase.AccessError, match='no literal'):
        erase.literal([1], 'jsonb')
    with pytest.raises(erase.AccessError):
        erase._slug("lib'; --")
    with pytest.raises(erase.AccessError):
        erase._ident('photos; DROP')


def test_the_discovery_maps_each_column_to_its_key_kind_and_skips_types_it_cannot_compare():
    hits = erase.discover(clean_psql())
    assert {(h['table'], h['column'], h['kind'], h['cast']) for h in hits} == {
        ('public.photos', 'photo_key', 'photo_key', 'bigint'),
        ('public.items', 'item_key', 'item_key', 'bigint'),
        ('public.photos', 'image_id', 'image_id', 'uuid'),
    }


@pytest.mark.parametrize('n_keys', [7_000, 20_000])
def test_the_number_of_psql_runs_does_not_grow_with_the_number_of_keys(n_keys):
    subject = {
        **snapshot_of()['subject'],
        'photo_key': list(range(n_keys)),
        'item_key': list(range(n_keys)),
        'image_id': [f'{i:08x}-0000-0000-0000-000000000000' for i in range(n_keys)],
    }
    psql = clean_psql(**{'SELECT subject_key, embedding': [['20', '[0.1]']]})
    hits = erase.discover(psql)
    tables = [
        {'table': 'vec.v1_i_pe', 'column': 'subject_key', 'kind': 'item_key', 'cast': 'bigint'}
    ]
    before = psql.calls
    erase.split_hits(psql, hits, subject, 'lib')
    erase.count_hits(psql, tables, subject)
    erase.vector_samples(psql, [{'table': 'vec.v1_i_pe', 'kind': 'item_key'}], subject)
    assert psql.calls - before <= 3


def test_the_keys_are_sent_once_and_each_table_is_read_with_a_set_query():
    psql = clean_psql()
    erase.split_hits(psql, erase.discover(psql), snapshot_of()['subject'], 'lib')
    counts = [q for q in psql.queries if q.startswith('SELECT count(*)')]
    assert counts
    assert all('ARRAY[' not in q and 'IN (SELECT k FROM s_' in q for q in counts)


def test_a_batch_returns_the_rows_of_each_statement_from_one_process(monkeypatch):
    runs: list[str] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        runs.append(kwargs['input'])
        return subprocess.CompletedProcess(argv, 0, stdout='\n__END__\n1\t2\n__END__\n', stderr='')

    monkeypatch.setattr(erase.subprocess, 'run', run)
    assert erase.Psql(['psql']).batch(['CREATE TEMP TABLE t (k int)', 'SELECT 1, 2']) == [
        [],
        [['1', '2']],
    ]
    assert len(runs) == 1


def test_a_batch_that_lost_a_statement_is_an_access_error(monkeypatch):
    def run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout='__END__\n', stderr='')

    monkeypatch.setattr(erase.subprocess, 'run', run)
    with pytest.raises(erase.AccessError):
        erase.Psql(['psql']).batch(['SELECT 1', 'SELECT 2'])


def test_the_snapshot_names_the_time_of_each_phase(monkeypatch, capsys):
    psql = FakePsql(
        [
            ('FROM photo_state ps', [['10', IMAGE]]),
            ('FROM items', [['20']]),
            ('FROM faces', []),
            ('FROM region_boxes', []),
            ('information_schema.columns', [['public', 'items', 'item_key', 'bigint']]),
            ('information_schema.tables', []),
            ('SELECT count(*)', [['1']]),
            ('FROM photo_provenance', []),
        ]
    )

    class Api:
        def get(self, _path: str) -> dict[str, Any]:
            return {'projects': [{'slug': 'lib', 'prefix': PREFIX}]}

        def post(self, _path: str, _body: dict[str, Any]) -> dict[str, Any]:
            return {'kept_for_models': {'n_photos': 0, 'projects': [], 'sentence': ''}}

    args = erase.parse_args(
        ['snapshot', '--psql', 'p', '--api', 'u', '--project', 'lib', '--trash']
    )
    snap = erase.take_snapshot(psql, Api(), args)
    phases = ['collect', 'discover', 'split', 'vectors', 'samples', 'served', 'copies']
    assert list(snap['timings_s']) == phases
    assert all(f'ch4_erasure_live: {name} ' in capsys.readouterr().err for name in phases[:1])


def test_the_subject_of_a_trash_is_read_with_its_items_faces_and_boxes():
    psql = FakePsql(
        [
            ('FROM photo_state ps', [['10', IMAGE], ['11', IMAGE_2]]),
            ('FROM items', [['20']]),
            ('FROM faces', [['30']]),
            ('FROM region_boxes', [['40']]),
        ]
    )
    subject = erase.collect_subject(psql, 'lib', True, None)
    assert subject['photo_key'] == [10, 11]
    assert subject['image_id'] == [IMAGE, IMAGE_2]
    assert (subject['item_key'], subject['face_key'], subject['box_key']) == ([20], [30], [40])


def test_the_subject_of_a_forget_is_the_entity_and_its_assigned_or_confirmed_faces_not_the_photos():
    psql = FakePsql([('FROM entities', [['7']]), ('FROM face_state', [['30'], ['31']])])
    subject = erase.collect_subject(psql, 'lib', False, PERSON)
    assert subject['entity_key'] == [7]
    assert subject['face_key'] == [30, 31]
    assert subject['photo_key'] == []
    assert "person_state IN ('assigned','confirmed')" in psql.queries[1]


def test_a_forget_without_a_person_id_is_refused():
    with pytest.raises(erase.AccessError, match='uuid'):
        erase.collect_subject(FakePsql([]), 'lib', False, 'not-a-uuid')


def test_psql_reports_a_failed_command_as_an_access_error(tmp_path):
    fail = tmp_path / 'psql'
    fail.write_text('#!/bin/bash\necho boom >&2\nexit 3\n')
    fail.chmod(0o755)
    with pytest.raises(erase.AccessError, match='boom'):
        erase.Psql([str(fail)]).rows('SELECT 1')
    ok = tmp_path / 'ok'
    ok.write_text('#!/bin/bash\nprintf "1\\tx\\n2\\ty\\n"\n')
    ok.chmod(0o755)
    assert erase.Psql([str(ok)]).rows('SELECT 1') == [['1', 'x'], ['2', 'y']]


def test_main_writes_the_report_and_exits_1_when_a_check_fails(tmp_path, monkeypatch, capsys):
    snap = tmp_path / 'snap.json'
    snap.write_text(json.dumps(snapshot_of()))
    monkeypatch.setattr(erase, 'LiveApi', lambda _url, **_kw: StatusApi(200))
    monkeypatch.setattr(erase, 'Psql', lambda _cmd: clean_psql())
    out = tmp_path / 'report.json'
    code = erase.main(
        [
            'check',
            '--psql',
            'psql',
            '--api',
            'http://x',
            '--allow-insecure-http',
            '--snapshot',
            str(snap),
            '--out',
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert code == 1
    assert report['ok'] is False
    assert any(not c['ok'] for c in report['checks'])
    assert (
        erase.main(['check', '--psql', 'p', '--api', 'u', '--snapshot', str(tmp_path / 'none')])
        == 2
    )


def test_a_long_query_goes_to_psql_on_stdin_not_in_the_argument_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot of a big trash names thousands of ids; on the command line that passes the
    kernel's argument limit (E2BIG, `Argument list too long`), so the query travels on stdin."""
    seen: dict[str, Any] = {}

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen['argv'], seen['input'] = argv, kwargs.get('input')
        return subprocess.CompletedProcess(argv, 0, stdout='1\t2\n', stderr='')

    monkeypatch.setattr(erase.subprocess, 'run', run)
    sql = 'SELECT 1, 2 WHERE 1 = ANY(' + erase.literal(list(range(200_000)), 'bigint') + ')'
    assert erase.Psql(['psql']).rows(sql) == [['1', '2']]
    assert sql not in seen['argv']
    assert seen['input'] == sql
