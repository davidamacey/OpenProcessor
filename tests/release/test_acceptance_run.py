"""acceptance_run.sh against a fake HTTP server: runner, report, flags, cleanup trap."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qs, urlsplit

import pytest


if TYPE_CHECKING:
    from collections.abc import Callable


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(
    os.environ.get('ACC_SCRIPT_UNDER_TEST')
    or REPO_ROOT / 'scripts' / 'release' / 'acceptance_run.sh'
)
SLUG = 'acc-test'
KEY = 'op_abcdefgh_' + 'a1' * 32
P = f'/curation/projects/{SLUG}'

GOOD_DOCS = '<html><script src="/docs-assets/swagger-ui-bundle.js"></script></html>'

LABELLED_SERIES = 'labelled project="acc-test"'  # uk-ok: the release script's wording


def _building_then_active(polls: int) -> str:
    return 'building' if polls < 2 else 'active'


def _happy_routes(
    project_status: Callable[[int], str] = _building_then_active, project_error: object = None
) -> dict[tuple[str, str], tuple[int, object]]:
    # The project lives like the real one: absent, then the status `project_status(n)` serves on
    # the n-th poll after the 202 create, then absent again once deleted.
    life = {'created': False, 'polls': 0, 'deleted': False}

    def create(_payload: str):
        life['created'] = True
        return 202, {'project': {'slug': SLUG, 'status': 'building'}, 'job_id': 'j1'}

    def get_project(_payload: str):
        if not life['created'] or life['deleted']:
            return 404, {'detail': 'nf'}
        life['polls'] += 1
        return 200, {'slug': SLUG, 'status': project_status(life['polls']), 'error': project_error}

    def delete_project(_payload: str):
        life['deleted'] = True
        return 200, {'deleted': True}

    return {
        ('GET', '/ready'): (
            200,
            {
                'status': 'ready',
                'version': '9.9.9',
                'services': {
                    'frame_engine': {'ok': True},
                    'models': {'ok': True, 'detail': '6 READY'},
                },
            },
        ),
        ('GET', '/live'): (200, {'status': 'alive'}),
        ('GET', '/'): (200, {'service': 'openprocessor'}),
        ('GET', '/curation/health'): (200, {'status': 'ok'}),
        ('GET', '/curation/projects/default/settings'): (
            200,
            {'resource_links': [{'name': 'API docs', 'kind': 'docs', 'url': '/docs'}]},
        ),
        ('GET', '/docs'): (200, GOOD_DOCS),
        ('GET', '/redoc'): (
            200,
            '<html><script src="/docs-assets/redoc.standalone.js"></script></html>',
        ),
        ('GET', '/openapi.json'): (200, {'openapi': '3.1.0', 'paths': {'/ready': {}}}),
        ('GET', '/docs-assets/swagger-ui-bundle.js'): (200, 'x'),
        ('GET', '/docs-assets/redoc.standalone.js'): (200, 'x'),
        ('GET', '/curation/projects'): (200, {'total': 1, 'projects': []}),
        ('POST', '/curation/projects'): (200, create),
        ('GET', P): (200, get_project),
        ('DELETE', P): (200, delete_project),
    }


def _endpoints(*items: tuple[str, str, str]) -> dict:
    return {
        'endpoints': [{'name': n, 'source': src, 'status': st} for n, src, st in items],
        'config_revision': 1,
    }


def _vlm_routes(endpoints: dict) -> dict[tuple[str, str], tuple[int, object]]:
    routes = _happy_routes()
    routes[('GET', '/curation/vlm/endpoints')] = (200, endpoints)
    routes[('GET', f'{P}/vlm/endpoints/active')] = (
        200,
        {'active': {'name': None, 'revision': None}, 'source': 'off'},
    )
    routes[('GET', f'{P}/crops')] = (200, {'total': 1, 'crops': [{'crop_id': 'c0'}]})
    routes[('POST', f'{P}/vlm/label_batch')] = (202, {'job_id': 'lb1', 'status': 'queued'})
    routes[('GET', f'{P}/jobs/lb1')] = (
        200,
        {'id': 'lb1', 'status': 'completed', 'result': {'predicted': 1}},
    )
    return routes


def _activated(f: Fake) -> list[str]:
    return [
        r[1].split('/vlm/endpoints/')[1].split('/')[0]
        for r in f.raw
        if r[0] == 'POST' and r[1].endswith('/activate')
    ]


def test_vlm_label_activates_the_named_endpoint(fake, tmp_path):
    routes = _vlm_routes(_endpoints(('env', 'env', 'ready'), ('fake', 'stored', 'ready')))
    routes[('POST', f'{P}/vlm/endpoints/fake/activate')] = (200, {'active': {'name': 'fake'}})
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'vlm_label', '--vlm-endpoint', 'fake')
    assert by_name(data)['vlm_label']['status'] == 'pass', data
    assert _activated(f) == ['fake']


def test_vlm_label_without_option_uses_the_only_endpoint_the_stack_has(fake, tmp_path):
    routes = _vlm_routes(_endpoints(('fake', 'stored', 'ready')))
    routes[('POST', f'{P}/vlm/endpoints/fake/activate')] = (200, {'active': {'name': 'fake'}})
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'vlm_label')
    assert by_name(data)['vlm_label']['status'] == 'pass', data
    assert _activated(f) == ['fake']


def test_vlm_label_without_option_prefers_env_when_present(fake, tmp_path):
    routes = _vlm_routes(_endpoints(('fake', 'stored', 'ready'), ('env', 'env', 'ready')))
    routes[('POST', f'{P}/vlm/endpoints/env/activate')] = (200, {'active': {'name': 'env'}})
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'vlm_label')
    assert by_name(data)['vlm_label']['status'] == 'pass', data
    assert _activated(f) == ['env']


def test_vlm_label_fails_naming_the_option_when_the_stack_has_no_endpoint(fake, tmp_path):
    f = fake(_vlm_routes(_endpoints()))
    _proc, data = run(f, tmp_path, '--only', 'vlm_label')
    ph = by_name(data)['vlm_label']
    assert ph['status'] == 'fail'
    assert '--vlm-endpoint' in ph['message']
    assert _activated(f) == []


def test_vlm_label_probes_an_untested_endpoint_before_activating(fake, tmp_path):
    routes = _vlm_routes(_endpoints(('fake', 'stored', 'unprobed')))
    routes[('POST', '/curation/vlm/endpoints/fake/probe')] = (200, {'ok': True})
    routes[('POST', f'{P}/vlm/endpoints/fake/activate')] = (200, {'active': {'name': 'fake'}})
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'vlm_label')
    assert by_name(data)['vlm_label']['status'] == 'pass', data
    calls = [(r[0], r[1]) for r in f.raw]
    assert calls.index(('POST', '/curation/vlm/endpoints/fake/probe')) < calls.index(
        ('POST', f'{P}/vlm/endpoints/fake/activate')
    )


class Fake:
    def __init__(self, routes: dict[tuple[str, str], tuple[int, object]]) -> None:
        self.routes = routes
        self.requests: list[tuple[str, str]] = []
        self.raw: list[tuple[str, str, str]] = []  # method, path?query, body
        self.auth: list[str | None] = []  # the Authorization header of every request
        self.query: dict[str, list[str]] = {}  # the query of the request being answered
        fake = self

        class H(BaseHTTPRequestHandler):
            def _do(self) -> None:
                n = int(self.headers.get('Content-Length') or 0)
                payload = self.rfile.read(n).decode(errors='replace') if n else ''
                path = self.path.split('?')[0]
                fake.requests.append((self.command, path))
                fake.raw.append((self.command, self.path, payload))
                fake.auth.append(self.headers.get('Authorization'))
                fake.query = parse_qs(urlsplit(self.path).query)
                code, body = fake.routes.get((self.command, path), (404, {'detail': 'nf'}))
                extra: dict[str, str] = {}
                if callable(body):  # (payload), (payload, query) or (payload, query, headers)
                    args = (payload, fake.query, self.headers)
                    answer = body(*args[: cast('Any', body).__code__.co_argcount])
                    code, body = answer[:2]
                    extra = answer[2] if len(answer) == 3 else {}
                raw = body if isinstance(body, str) else json.dumps(body)
                self.send_response(code)
                for name, value in extra.items():
                    self.send_header(name, value)
                self.send_header('Content-Length', str(len(raw.encode())))
                self.end_headers()
                self.wfile.write(raw.encode())

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _do  # noqa: N815  # http.server dispatches on these exact method names

            def log_message(self, *a: object) -> None:
                pass

        self.srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.url = f'http://127.0.0.1:{self.srv.server_address[1]}'
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def count(self, method: str, path: str) -> int:
        return sum(1 for r in self.requests if r == (method, path))


def fresh_workdir(tmp_path: Path) -> Path:
    """``work`` for the first run of a test, ``work-1``, ``work-2`` ... for the next: the script refuses a directory
    that holds the state of an earlier run."""
    workdir, n = tmp_path / 'work', 0
    while (workdir / 'state').is_dir() and any((workdir / 'state').iterdir()):
        n += 1
        workdir = tmp_path / f'work-{n}'
    return workdir


def run(
    fake: Fake,
    tmp_path: Path,
    *args: str,
    path_prefix: str = '',
    extra_env: dict[str, str | None] | None = None,
    workdir: Path | None = None,
) -> tuple[subprocess.CompletedProcess, dict]:
    report = tmp_path / 'r.json'
    merged = {'PATH': f'{path_prefix}/usr/bin:/bin:/usr/local/bin', 'ACC_POLL_S': '0.05', 'HOME': str(tmp_path), 'OP_API_KEY': KEY, **(extra_env or {})}  # fmt: skip
    env = {
        k: v for k, v in merged.items() if v is not None
    }  # extra_env {name: None} removes a variable
    proc = subprocess.run(
        [
            'bash', str(SCRIPT), '--base-url', fake.url, '--project', SLUG,
            '--report', str(report), '--workdir', str(workdir or fresh_workdir(tmp_path)), *args,
        ],
        capture_output=True, text=True, timeout=120, check=False,
        env=env,
    )  # fmt: skip
    data = json.loads(report.read_text()) if report.exists() else {}
    return proc, data


def by_name(data: dict) -> dict[str, dict]:
    return {p['name']: p for p in data['phases']}


def test_report_shape_and_happy_path(fake, tmp_path):
    f = fake()
    proc, data = run(
        f, tmp_path, '--only', 'health,resource_links,docs_selfhosted,project_create,teardown'
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert {
        'schema_version',
        'base_url',
        'project',
        'started_at',
        'finished_at',
        'summary',
        'phases',
    } <= set(data)
    ph = by_name(data)
    for name in ('health', 'resource_links', 'docs_selfhosted', 'project_create', 'teardown'):
        assert ph[name]['status'] == 'pass', ph[name]
        assert isinstance(ph[name]['seconds'], (int, float))
        assert ph[name]['evidence'], name
    assert ph['ingest']['status'] == 'skip'
    assert data['summary']['required_failed'] == 0
    assert f.count('DELETE', P) == 1
    assert 'PASS' in proc.stdout


def test_project_create_waits_for_the_202_build_to_finish(fake, tmp_path):
    f = fake()
    proc, data = run(f, tmp_path, '--only', 'project_create')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)['project_create']
    assert ph['status'] == 'pass', ph
    assert 'active' in json.dumps(ph['evidence'])
    # the precheck, one `building` poll and the `active` poll
    assert f.count('GET', P) >= 3, f.requests


def test_project_create_fails_when_the_build_fails(fake, tmp_path):
    error = {'code': 'index_create', 'message': 'no shards'}
    routes = _happy_routes(project_status=lambda _n: 'failed', project_error=error)
    proc, data = run(fake(routes), tmp_path, '--only', 'project_create')
    assert proc.returncode == 1
    ph = by_name(data)['project_create']
    assert ph['status'] == 'fail'
    assert 'no shards' in json.dumps(ph['evidence'])


def test_project_create_stops_waiting_at_the_phase_timeout(fake, tmp_path):
    routes = _happy_routes(project_status=lambda _n: 'building')
    proc, data = run(fake(routes), tmp_path, '--only', 'project_create', '--phase-timeout', '1')
    assert proc.returncode == 1
    assert 'not active within 1s' in json.dumps(by_name(data)['project_create']['evidence'])


def _near_dup_routes(*, final_stale: bool) -> tuple[dict, list[str]]:
    routes = _happy_routes()
    posted: list[str] = []
    image_done = {'v': False, 'job_completed': False}

    def run_level(payload: str):
        level = json.loads(payload)['level']
        if level == 'item' and not image_done['v']:  # the item run needs a finished image run
            return 409, {'detail': {'error': 'no_image_run'}}
        if level == 'item' and not image_done['job_completed']:  # the image job holds the lease
            return 409, {'detail': {'error': 'job_busy'}}
        posted.append(level)
        return 202, {'job_id': f'j-{level}', 'kind': 'near_dup'}

    def image_job(_payload: str):
        image_done['job_completed'] = True
        return 200, {'status': 'completed'}

    def status(_payload: str):
        image_done['v'] = 'image' in posted  # the image run finishes before the next poll
        stale = ['pending'] if final_stale and len(posted) == 2 else []
        levels = [
            {'level': 'image', 'current_run': {'id': 'r-image'} if 'image' in posted else None,
             'stale_reasons': stale if 'image' in posted else ['no_run']},
            {'level': 'item', 'current_run': {'id': 'r-item'} if 'item' in posted else {'id': 'r0'},
             'stale_reasons': stale},
        ]  # fmt: skip
        return 200, {'profile': None, 'levels': levels}

    routes[('POST', f'{P}/near_duplicates/runs')] = (202, run_level)
    routes[('GET', f'{P}/near_duplicates/status')] = (200, status)
    routes[('GET', f'{P}/jobs/j-image')] = (200, image_job)
    return routes, posted


def test_near_dup_runs_both_levels_and_waits_until_fresh(fake, tmp_path):
    routes, posted = _near_dup_routes(final_stale=False)
    proc, data = run(fake(routes), tmp_path, '--only', 'near_dup')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert posted == ['image', 'item']
    assert 'r-image' in json.dumps(by_name(data)['near_dup']['evidence'])


def _busy_first(routes: dict, *, beat_job: str | None) -> list[int]:
    """The first run POST of the phase answers 409 job_busy (naming ``beat_job``); the rest go on."""
    inner = routes[('POST', f'{P}/near_duplicates/runs')][1]
    calls: list[int] = []

    def run_level(payload: str):
        calls.append(1)
        if len(calls) == 1:
            detail = {'error': 'job_busy', 'active_job_id': beat_job}
            return 409, {'detail': detail}
        return inner(payload)

    routes[('POST', f'{P}/near_duplicates/runs')] = (202, run_level)
    return calls


def test_near_dup_waits_for_the_busy_job_then_queues_again(fake, tmp_path):
    routes, posted = _near_dup_routes(final_stale=False)
    calls = _busy_first(routes, beat_job='j-beat')
    routes[('GET', f'{P}/jobs/j-beat')] = (200, {'status': 'completed'})
    proc, data = run(fake(routes), tmp_path, '--only', 'near_dup')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert posted == ['image', 'item']
    assert len(calls) == 3
    assert 'j-beat' in json.dumps(by_name(data)['near_dup']['evidence'])


def test_near_dup_job_busy_without_a_job_fails(fake, tmp_path):
    routes, posted = _near_dup_routes(final_stale=False)
    _busy_first(routes, beat_job=None)
    proc, data = run(fake(routes), tmp_path, '--only', 'near_dup')
    assert proc.returncode == 1
    assert posted == []
    assert 'names no job' in json.dumps(by_name(data)['near_dup']['evidence'])


def test_near_dup_fails_when_groups_stay_stale(fake, tmp_path):
    routes, _ = _near_dup_routes(final_stale=True)
    proc, data = run(fake(routes), tmp_path, '--only', 'near_dup', '--phase-timeout', '1')
    assert proc.returncode == 1
    assert 'still stale' in json.dumps(by_name(data)['near_dup']['evidence'])


def _metrics_run(fake, tmp_path, *, total: int, project_label: str, args: tuple[str, ...] = ()):
    routes = _happy_routes()
    routes[('GET', '/api-metrics')] = (200, _metrics_text(project_label))
    routes[('GET', '/curation/projects')] = (200, {'total': total, 'projects': []})
    f = fake(routes)
    return run(f, tmp_path, '--only', 'metrics', '--api-metrics-url', f'{f.url}/api-metrics', *args)


def test_metrics_demands_the_project_label_within_the_label_cap(fake, tmp_path):
    proc, data = _metrics_run(fake, tmp_path, total=50, project_label='other')
    assert proc.returncode == 1
    assert any(LABELLED_SERIES in e for e in by_name(data)['metrics']['evidence'])


def test_metrics_accepts_other_above_the_label_cap_and_says_so(fake, tmp_path):
    proc, data = _metrics_run(fake, tmp_path, total=51, project_label='other')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '51 projects exceed the 50' in json.dumps(by_name(data)['metrics']['evidence'])


def test_metrics_label_cap_is_an_option(fake, tmp_path):
    proc, _ = _metrics_run(
        fake,
        tmp_path,
        total=51,
        project_label='acc-test',
        args=('--metrics-max-project-labels', '100'),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_failed_required_phase_exits_nonzero(fake, tmp_path):
    routes = _happy_routes()
    routes[('GET', '/ready')] = (500, {'detail': 'boom'})
    proc, data = run(fake(routes), tmp_path, '--only', 'health,docs_selfhosted')
    assert proc.returncode == 1
    ph = by_name(data)
    assert ph['health']['status'] == 'fail'
    assert '500' in json.dumps(ph['health']['evidence'])
    assert ph['docs_selfhosted']['status'] == 'pass'
    assert data['summary']['required_failed'] == 1


def _optional_loop_only(fake, tmp_path, *args: str):
    # `loop` is optional, and `--only` would make it required, so every other phase is skipped instead.
    # Its loop list has no `loops` array, so the phase fails.
    routes = _happy_routes()
    routes[('GET', f'{P}/vlm/endpoints/active')] = (200, {'active': {'name': 'vlm-a'}})
    routes[('GET', f'{P}/assist/loops')] = (200, {'loops': 'not-a-list'})
    phases = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    skipped = ','.join(name for name in phases if name != 'loop')
    return run(fake(routes), tmp_path, '--skip', skipped, *args)


def test_a_failed_optional_phase_leaves_the_exit_status_zero(fake, tmp_path):
    proc, data = _optional_loop_only(fake, tmp_path)
    assert by_name(data)['loop']['status'] == 'fail'
    assert data['summary']['required_failed'] == 0
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_strict_makes_a_failed_optional_phase_fail_the_run(fake, tmp_path):
    proc, data = _optional_loop_only(fake, tmp_path, '--strict')
    assert by_name(data)['loop']['status'] == 'fail'
    assert data['summary']['required_failed'] == 1
    assert proc.returncode == 1, proc.stdout + proc.stderr


def test_skip_flag_marks_phase_skipped(fake, tmp_path):
    proc, data = run(
        fake(), tmp_path, '--only', 'health,resource_links', '--skip', 'resource_links'
    )
    assert proc.returncode == 0, proc.stdout
    ph = by_name(data)
    assert ph['health']['status'] == 'pass'
    assert ph['resource_links']['status'] == 'skip'


def test_external_url_in_docs_fails(fake, tmp_path):
    routes = _happy_routes()
    routes[('GET', '/docs')] = (200, '<script src="https://cdn.jsdelivr.net/x.js"></script>')
    proc, data = run(fake(routes), tmp_path, '--only', 'docs_selfhosted')
    assert proc.returncode == 1
    assert 'cdn.jsdelivr.net' in json.dumps(by_name(data)['docs_selfhosted'])


def test_cleanup_trap_deletes_project_after_failure(fake, tmp_path):
    f = fake()  # ingest route is absent -> 404 -> phase fails; teardown not selected
    proc, data = run(f, tmp_path, '--only', 'project_create,ingest')
    assert proc.returncode == 1
    assert by_name(data)['ingest']['status'] == 'fail'
    assert f.count('DELETE', P) == 1, f.requests


def test_keep_data_leaves_the_project_for_whoever_reads_it_next(fake, tmp_path):
    """A seed of an install the browser tests read next: the phases run, nothing is deleted."""
    f = fake()
    proc, data = run(f, tmp_path, '--keep-data', '--only', 'health,project_create')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert by_name(data)['project_create']['status'] == 'pass'
    assert f.count('DELETE', P) == 0, f.requests
    assert data['cleanup_complete'] is False


@pytest.mark.parametrize('phases', [(), ('--only', 'project_create,teardown')])
def test_keep_data_is_refused_with_a_phase_that_deletes(fake, tmp_path, phases):
    f = fake()
    proc, _data = run(f, tmp_path, '--keep-data', *phases)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert '--keep-data' in proc.stderr
    assert f.requests == []


def test_cleanup_trap_runs_on_sigterm(fake, tmp_path):
    import signal
    import time

    f = fake()
    f.routes[('POST', f'{P}/ingest/upload')] = (200, {'ingested': 1})
    f.routes[('GET', f'{P}/ingest/status')] = (200, {'total': 0})  # never drains: runner hangs
    imgs = tmp_path / 'imgs'
    imgs.mkdir()
    (imgs / 'a.jpg').write_bytes(b'\xff\xd8\xff\xd9')
    proc = subprocess.Popen(
        ['bash', str(SCRIPT), '--base-url', f.url, '--project', SLUG,
         '--report', str(tmp_path / 'r.json'), '--workdir', str(tmp_path / 'w'),
         '--only', 'project_create,ingest', '--images-dir', str(imgs)],
        env={'PATH': '/usr/bin:/bin', 'ACC_POLL_S': '0.2', 'HOME': str(tmp_path), 'OP_API_KEY': KEY},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    deadline = time.time() + 20
    while time.time() < deadline and f.count('GET', f'{P}/ingest/status') < 2:
        time.sleep(0.1)
    assert f.count('GET', f'{P}/ingest/status') >= 2, f.requests
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode != 0
    assert f.count('DELETE', P) == 1, f.requests


def test_a_workdir_that_holds_state_of_an_earlier_run_is_refused(fake, tmp_path):
    f = fake()
    first, _ = run(f, tmp_path, '--only', 'health')
    assert first.returncode == 0, first.stdout + first.stderr
    assert (tmp_path / 'work' / 'state').is_dir()
    requests_before = len(f.requests)
    second, _ = run(f, tmp_path, '--only', 'health', workdir=tmp_path / 'work')
    assert second.returncode == 2, second.stdout + second.stderr
    assert 'already holds state of an earlier run' in second.stderr
    assert 'cleaned' in second.stderr  # why: its teardown would skip this run's deletes
    assert len(f.requests) == requests_before  # refused before any call


def test_an_empty_or_new_workdir_is_accepted(fake, tmp_path):
    (tmp_path / 'work' / 'state').mkdir(parents=True)
    proc, _ = run(fake(), tmp_path, '--only', 'health')
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_installer_phases_skip_without_install_dir(fake, tmp_path):
    proc, data = run(fake(), tmp_path, '--only', 'installer_rerun,installer_repair')
    assert proc.returncode == 0, proc.stdout
    ph = by_name(data)
    assert ph['installer_rerun']['status'] == 'skip'
    assert 'install-dir' in ph['installer_rerun']['message']


def test_installer_phases_pass_the_installer_args_through(fake, tmp_path):
    # a stack installed from a local bundle must re-run from that bundle: without the
    # arguments the installer downloads the published release over it
    inst = tmp_path / 'inst'
    inst.mkdir()
    argv_log = tmp_path / 'argv.log'
    cli = inst / 'openprocessor'
    cli.write_text(f'#!/bin/bash\necho "$@" >> {argv_log}\n')
    cli.chmod(0o755)
    proc, data = run(
        fake(), tmp_path, '--only', 'installer_rerun,installer_repair',
        '--install-dir', str(inst),
        '--installer-args', '--release-dir /b --version v1.2.3 --image-tag t',
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert by_name(data)['installer_rerun']['status'] == 'pass', data
    lines = argv_log.read_text().splitlines()
    assert lines == [
        'start',
        'upgrade --yes --release-dir /b --version v1.2.3 --image-tag t',
        'repair --yes --release-dir /b --version v1.2.3 --image-tag t',
    ]


def test_no_installer_phases_keeps_the_install_dir_but_never_runs_the_installer(fake, tmp_path):
    inst = tmp_path / 'inst'
    inst.mkdir()
    argv_log = tmp_path / 'argv.log'
    cli = inst / 'openprocessor'
    cli.write_text(f'#!/bin/bash\necho "$@" >> {argv_log}\n')
    cli.chmod(0o755)
    proc, data = run(
        fake(), tmp_path, '--only', 'installer_rerun,installer_repair,installer_upgrade',
        '--install-dir', str(inst), '--no-installer-phases',
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)
    assert {ph[n]['status'] for n in ('installer_rerun', 'installer_repair')} == {'skip'}
    assert not argv_log.exists()


def _fake_stack(tmp_path: Path) -> tuple[Path, Path, Path]:
    """An install dir whose CLI starts the evaluator, and a docker that reports it."""
    inst = tmp_path / 'inst'
    inst.mkdir()
    up = tmp_path / 'evaluator_up'
    cli_log = tmp_path / 'cli.log'
    docker_log = tmp_path / 'docker.log'
    cli = inst / 'openprocessor'
    cli.write_text(f'#!/bin/bash\necho "$@" >> {cli_log}\ntouch {up}\n')
    cli.chmod(0o755)
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text(
        f'#!/bin/bash\necho "$@" >> {docker_log}\n'
        f'case "$1" in ps) [[ -f {up} ]] && echo evaluator1 ;; stop) rm -f {up} ;; esac\n'
    )
    docker.chmod(0o755)
    return inst, bindir, cli_log


def _bakeoff_routes() -> dict:
    routes = _happy_routes()
    routes[('POST', f'{P}/train/preflight')] = (200, {'blocked': False, 'checks': []})
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': 'j'})
    routes[('GET', f'{P}/train/status/j')] = (200, {'state': 'finished'})
    routes[('GET', f'{P}/bakeoff/trained_models')] = (200, {'models': [{'run_id': 'j'}]})
    routes[('POST', f'{P}/bakeoff/run')] = (202, {'job_id': 'b1'})
    routes[('GET', f'{P}/bakeoff/status/b1')] = (200, {'state': 'done'})
    return routes


def test_bakeoff_starts_the_evaluator_and_stops_it_afterwards(fake, tmp_path):
    inst, bindir, cli_log = _fake_stack(tmp_path)
    proc, data = run(
        fake(_bakeoff_routes()), tmp_path, '--only', 'train,bakeoff,teardown',
        '--install-dir', str(inst), '--project-name', 'pn', path_prefix=f'{bindir}:',
    )  # fmt: skip
    assert by_name(data)['bakeoff']['status'] == 'pass', proc.stdout + proc.stderr
    assert cli_log.read_text().splitlines() == ['curation up curation-evaluator']
    assert not (tmp_path / 'evaluator_up').exists(), 'the evaluator this run started is stopped'


def test_bakeoff_skips_without_a_way_to_start_the_evaluator(fake, tmp_path):
    _inst, bindir, _log = _fake_stack(tmp_path)
    proc, data = run(
        fake(_bakeoff_routes()), tmp_path, '--only', 'train,bakeoff,teardown',
        '--project-name', 'pn', path_prefix=f'{bindir}:',
    )  # fmt: skip
    assert by_name(data)['bakeoff']['status'] == 'skip', proc.stdout
    assert 'curation-evaluator' in by_name(data)['bakeoff']['message']


def test_cleanup_cancels_running_jobs_so_project_busy_does_not_block_teardown(fake, tmp_path):
    routes = _happy_routes()
    deletes = {'real': 0}
    deleted = cast('Callable[[str], tuple[int, object]]', routes[('DELETE', P)][1])

    def delete(payload, query):
        if query.get('dry_run'):
            return 200, {'running_jobs': [{'kind': 'train', 'id': 'tr1'}]}
        deletes['real'] += 1
        return (409, {'code': 'project_busy'}) if deletes['real'] == 1 else deleted(payload)

    routes[('DELETE', P)] = (200, delete)
    routes[('POST', f'{P}/train/cancel/tr1')] = (200, {})
    f = fake(routes)
    proc, _data = run(f, tmp_path, '--only', 'project_create,ingest')
    assert proc.returncode == 1  # ingest has no route; cleanup is what is under test
    assert f.count('POST', f'{P}/train/cancel/tr1') == 1, f.requests
    assert deletes['real'] == 2
    assert 'WARNING: cleanup' not in proc.stderr, proc.stderr


def _async_delete_routes(resolving_polls: int | None):
    # DELETE answers 202 and the project keeps resolving (`deleting`) for `resolving_polls`
    # GETs, then 404; None means it never goes away.
    routes = _happy_routes()
    state = {'deleted': False, 'gets': 0}
    get_project = cast('Callable[[str], tuple[int, object]]', routes[('GET', P)][1])

    def get(payload):
        if not state['deleted']:
            return get_project(payload)
        state['gets'] += 1
        if resolving_polls is not None and state['gets'] > resolving_polls:
            return 404, {'detail': 'nf'}
        return 200, {'slug': SLUG, 'status': 'deleting'}

    def delete(_payload: str):
        state['deleted'] = True
        return 202, {'project': {'slug': SLUG, 'status': 'deleting'}, 'job_id': 'pd1'}

    routes[('GET', P)] = (200, get)
    routes[('DELETE', P)] = (202, delete)
    return routes


def test_teardown_waits_for_the_async_delete_to_reach_404(fake, tmp_path):
    f = fake(_async_delete_routes(resolving_polls=3))
    proc, data = run(f, tmp_path, '--only', 'project_create,teardown')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert by_name(data)['teardown']['status'] == 'pass', by_name(data)['teardown']


def test_teardown_fails_with_the_last_state_when_the_project_never_goes(fake, tmp_path):
    f = fake(_async_delete_routes(resolving_polls=None))
    proc, data = run(
        f, tmp_path, '--only', 'project_create,teardown', extra_env={'ACC_GONE_S': '1'}
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    ph = by_name(data)['teardown']
    assert ph['status'] == 'fail', ph
    assert 'still resolves after 1s (last HTTP 200)' in ph['message'], ph


def test_teardown_gives_up_at_once_when_the_api_is_down(fake, tmp_path):
    """RR11: the stack went down mid-run and every delete of the teardown, then of the exit trap, polled its whole
    bound against it (90 min, then the tier's timeout). No answer at all is a down stack, said as such."""
    import time

    f = fake()
    serve_project = cast('Any', f.routes[('GET', P)][1])

    def project_then_down(payload: str):
        code, body = serve_project(payload)
        if code == 200 and body['status'] == 'active':
            f.srv.shutdown()
            f.srv.server_close()  # connection refused from now on, as a stopped container's port
        return code, body

    f.routes[('GET', P)] = (200, project_then_down)
    started = time.monotonic()
    proc, data = run(
        f, tmp_path, '--only', 'project_create,teardown', '--phase-timeout', '30',
        extra_env={'ACC_API_DOWN_S': '1'},
    )  # fmt: skip
    assert time.monotonic() - started < 20, proc.stderr
    assert proc.returncode == 1, proc.stdout + proc.stderr
    ph = by_name(data)['teardown']
    assert ph['status'] == 'fail', ph
    assert 'gave no answer for 1s' in ph['message'], ph
    assert 'the stack is down' in ph['message'], ph


def test_an_existence_check_that_gets_no_answer_says_so_not_exists(fake, tmp_path):
    """RR11: a down API read as "project already exists (HTTP 000)"."""
    f = fake()
    f.srv.shutdown()
    f.srv.server_close()
    _proc, data = run(f, tmp_path, '--only', 'project_create')
    ph = by_name(data)['project_create']
    assert ph['status'] == 'fail', ph
    assert 'already exists' not in ph['message'], ph
    assert f"cannot check whether project '{SLUG}' exists: the API at" in ph['message'], ph


def test_every_call_carries_the_key_and_the_key_is_not_left_on_disk(fake, tmp_path):
    f = fake()
    proc, _ = run(f, tmp_path, '--only', 'health,project_create,teardown')
    assert proc.returncode == 0, proc.stderr
    assert f.auth
    assert set(f.auth) == {f'Bearer {KEY}'}
    assert KEY not in proc.stdout + proc.stderr
    assert not any(KEY in p.read_text(errors='ignore') for p in tmp_path.rglob('*') if p.is_file())


def test_a_run_without_a_key_is_refused_naming_both_ways(fake, tmp_path):
    f = fake()
    proc, _ = run(f, tmp_path, '--only', 'health', extra_env={'OP_API_KEY': ''})
    assert proc.returncode == 2
    assert '--api-key' in proc.stderr
    assert 'OP_API_KEY' in proc.stderr
    assert f.auth == []


def test_the_key_is_not_sent_over_plain_http_to_another_machine(tmp_path):
    proc = subprocess.run(
        ['bash', str(SCRIPT), '--base-url', 'http://192.168.1.20:4603', '--only', 'health'],
        capture_output=True, text=True, timeout=30, check=False, env={'PATH': '/usr/bin:/bin', 'OP_API_KEY': KEY},
    )  # fmt: skip
    assert proc.returncode == 2
    assert '--allow-insecure-http' in proc.stderr
    assert KEY not in proc.stderr


def test_list_prints_every_phase():
    out = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout
    for name in (
        'health',
        'resource_links',
        'docs_selfhosted',
        'project_create',
        'ingest',
        'detect_embed',
        'cluster',
        'vlm_label',
        'confirm_labels',
        'near_dup',
        'holdout',
        'label_ops',
        'loop',
        'export',
        'train',
        'bakeoff',
        'promote',
        'infer',
        'model_delete',
        'metrics',
        'log_noise',
        'dataset_import',
        'combine',
        'vlm_switch',
        'vlm_live',
        'installer_rerun',
        'installer_repair',
        'installer_upgrade',
        'installer_uninstall',
        'teardown',
    ):
        assert name in out.split(), name


def _metrics_text(project: str) -> str:
    return f'op_ingest_images_total{{project="{project}",outcome="ok"}} 3\nop_queue_depth{{queue="segment"}} 0\n'


def test_train_promote_infer_delete_chain_forces_after_gate_failure(fake, tmp_path):
    routes = _happy_routes()
    job = 'job1'
    name = 'acc_acc_test'
    routes[('POST', f'{P}/train/preflight')] = (
        200,
        {'blocked': False, 'summary': 'ok', 'checks': []},
    )
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': job, 'preflight': {}})
    routes[('GET', f'{P}/train/status/{job}')] = (
        200,
        {'state': 'finished', 'eval': {'map50': 0.1}},
    )

    def promote(payload: str):
        if json.loads(payload).get('force'):
            return 202, {'promote_id': 'p1', 'status': 'queued'}
        return 422, {'detail': {'error': 'gate_failed'}}

    routes[('POST', f'{P}/train/promote/{job}')] = (200, promote)
    routes[('GET', f'{P}/train/promote/{job}/jobs/p1')] = (200, {'status': 'done'})
    routes[('POST', '/detect')] = (200, {'detections': []})
    routes[('DELETE', f'{P}/models/{name}')] = (200, {'unloaded': True})
    routes[('GET', '/api-metrics')] = (200, _metrics_text('acc-test'))
    f = fake(routes)
    proc, data = run(
        f,
        tmp_path,
        '--only',
        'train,promote,infer,model_delete,metrics,teardown',
        '--api-metrics-url',
        f'{f.url}/api-metrics',
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ph = by_name(data)
    assert all(
        ph[n]['status'] == 'pass' for n in ('train', 'promote', 'infer', 'model_delete', 'metrics')
    ), ph
    assert 'force=true' in json.dumps(ph['promote']['evidence'])
    assert f.count('POST', f'{P}/train/promote/{job}') == 2
    # deleted by the model_delete phase, so cleanup does not delete it again
    assert f.count('DELETE', f'{P}/models/{name}') == 1


# --- shapes observed against a live dev stack (v0.4.1) -----------------------


def _write_images(tmp_path: Path, n: int) -> Path:
    imgs = tmp_path / 'imgs'
    imgs.mkdir()
    for i in range(n):
        (imgs / f'{i:03d}.jpg').write_bytes(b'\xff\xd8\xff\xd9')
    return imgs


def _embed_run(fake, tmp_path, answer):
    routes = _happy_routes()
    routes[('POST', '/detect')] = (200, {'detections': []})
    routes[('POST', '/embed/image')] = (200, answer)
    routes[('GET', f'{P}/crops')] = (200, {'total': 3, 'crops': [], 'n_unembedded': None})
    imgs = _write_images(tmp_path, 60)
    proc, data = run(
        fake(routes), tmp_path, '--only', 'detect_embed', '--images-dir', str(imgs),
        '--image-count', '60',
    )  # fmt: skip
    return proc, by_name(data)['detect_embed']['status']


def test_detect_embed_survives_many_images(fake, tmp_path):
    # `collect_images | head -1` died of SIGPIPE once there were enough images
    proc, status = _embed_run(
        fake, tmp_path, {'embedding': [0.0] * 1024, 'encoder': 'pe_core_l14_336_v1'}
    )
    assert status == 'pass', proc.stdout


def test_detect_embed_takes_the_width_of_the_served_encoder(fake, tmp_path):
    proc, status = _embed_run(
        fake, tmp_path, {'embedding': [0.0] * 512, 'encoder': 'mobileclip2_s2_v2'}
    )
    assert status == 'pass', proc.stdout


def test_detect_embed_fails_when_the_width_is_not_the_encoders(fake, tmp_path):
    proc, status = _embed_run(
        fake, tmp_path, {'embedding': [0.0] * 512, 'encoder': 'pe_core_l14_336_v1'}
    )
    assert status == 'fail', proc.stdout


def test_detect_embed_fails_on_an_encoder_the_catalogue_lacks(fake, tmp_path):
    proc, status = _embed_run(fake, tmp_path, {'embedding': [0.0] * 512, 'encoder': 'clip_v9'})
    assert status == 'fail', proc.stdout


def test_cluster_seeds_classes_for_real(fake, tmp_path):
    # seed_from_detector is a dry run unless dry_run=false is sent
    routes = _happy_routes()
    routes[('POST', f'{P}/classes/seed_from_detector')] = (200, {'created': [{'class_id': 0}]})
    routes[('POST', f'{P}/clusters/runs')] = (202, {'job_id': 'cr1'})
    routes[('GET', f'{P}/jobs/cr1')] = (200, {'id': 'cr1', 'status': 'completed'})
    routes[('GET', f'{P}/clusters/partitions')] = (
        200,
        {
            'partitions': [
                {'id': 'p1', 'status': 'ready', 'serving': True, 'n_clusters': 0, 'n_items': 0}
            ]
        },
    )
    routes[('GET', f'{P}/clusters')] = (
        200,
        {'items': [], 'total': 0, 'truncated': False, 'sort_options': [{'id': 'size_desc'}]},
    )
    f = fake(routes)
    proc, data = run(f, tmp_path, '--only', 'cluster')
    assert by_name(data)['cluster']['status'] == 'pass', proc.stdout
    seed = [r for r in f.raw if r[1].endswith('/classes/seed_from_detector')]
    assert json.loads(seed[0][2]) == {'dry_run': False}


def test_teardown_accepts_async_202_delete_and_waits_for_404(fake, tmp_path):
    # live DELETE /projects/{slug} answers 202 (status "deleting"), then 404
    routes = _happy_routes()
    state = {'gets': 0, 'deleted': False, 'prechecked': False}

    def delete(_payload: str):
        state['deleted'] = True
        return 202, {'project': {'slug': SLUG, 'status': 'deleting'}}

    def get(_payload: str):
        if not state['prechecked']:
            state['prechecked'] = True
            return 404, {'detail': 'nf'}  # project_create precheck
        if not state['deleted']:
            return 200, {'status': 'active'}  # project_create waits for active
        state['gets'] += 1
        return (200, {'project': {'status': 'deleting'}}) if state['gets'] < 3 else (404, {})

    routes[('DELETE', P)] = (200, delete)
    routes[('GET', P)] = (200, get)
    proc, data = run(fake(routes), tmp_path, '--only', 'project_create,teardown')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert by_name(data)['teardown']['status'] == 'pass'
    assert data['cleanup_complete'] is True


def test_confirm_one_class_then_train_single_class_subset(fake, tmp_path):
    # the trainer blocks any class under 20 validated crops, so train a 1-class subset
    routes = _happy_routes()
    crops = [{'crop_id': f'c{i}'} for i in range(60)]
    routes[('GET', f'{P}/crops')] = (200, {'total': 40, 'crops': crops})
    routes[('GET', f'{P}/classes')] = (200, {'classes': [{'class_id': 7, 'class_name': 'x'}]})
    for c in crops:
        routes[('PUT', f'{P}/crops/{c["crop_id"]}/label')] = (200, {'class_id': 7})
    routes[('POST', f'{P}/train/preflight')] = (200, {'blocked': False, 'checks': []})
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': 'j'})
    routes[('GET', f'{P}/train/status/j')] = (200, {'state': 'finished'})
    routes[('POST', f'{P}/vlm/label_batch')] = (202, {'job_id': 'lb1', 'status': 'queued'})
    routes[('GET', f'{P}/jobs/lb1')] = (
        200,
        {'id': 'lb1', 'status': 'completed', 'result': {'predicted': 1}},
    )
    routes[('GET', f'{P}/vlm/endpoints/active')] = (
        200,
        {'active': {'name': None, 'revision': None}, 'source': 'off'},
    )
    routes[('POST', f'{P}/vlm/endpoints/env/activate')] = (200, {'active': {'name': 'env'}})
    routes[('GET', '/curation/vlm/endpoints')] = (200, _endpoints(('env', 'env', 'ready')))
    f = fake(routes)
    proc, data = run(
        f, tmp_path, '--only', 'vlm_label,confirm_labels,train', '--confirm-crops', '40'
    )  # fmt: skip
    # a project calls no VLM until it activates one: the phase opts in first
    calls = [(r[0], r[1]) for r in f.raw]
    activate = ('POST', f'{P}/vlm/endpoints/env/activate')
    assert activate in calls
    assert calls.index(activate) < calls.index(('POST', f'{P}/vlm/label_batch'))
    body = json.loads(next(r for r in f.raw if r[1].endswith('/env/activate'))[2])
    assert body['expected_active'] == {'name': None, 'revision': None}
    ph = by_name(data)
    assert ph['confirm_labels']['status'] == 'pass', proc.stdout
    assert ph['train']['status'] == 'pass', proc.stdout
    puts = [r for r in f.raw if r[0] == 'PUT']
    assert len(puts) == 40
    spec = json.loads(next(r for r in f.raw if r[1].endswith('/train/start'))[2])
    assert spec['include_classes'] == [7]
    assert spec['single_cls'] is True


def test_confirm_labels_whole_photos_smallest_first(fake, tmp_path):
    # The probe's test mAP counts every unlabelled object in a test photo as a false positive, so
    # the walk labels whole photos: every crop of each chosen photo, smallest photos first, until
    # --confirm-crops; small photos leave enough photos for train, val and test.
    routes = _vlm_routes(_endpoints(('env', 'env', 'ready')))
    routes[('POST', f'{P}/vlm/endpoints/env/activate')] = (200, {'active': {'name': 'env'}})
    sizes = [
        9,
        1,
        7,
        2,
        12,
        3,
        5,
        1,
        8,
        2,
        6,
        3,
        4,
        2,
        10,
        3,
        1,
        4,
        2,
        5,
    ] * 3  # 267 crops, 60 photos
    crops = [
        {'crop_id': f'c{p}_{k}', 'image_id': f'p{p:02d}'}
        for p, n in enumerate(sizes)
        for k in range(n)
    ]
    crops.sort(key=lambda c: c['crop_id'][::-1])  # a photo's crops are spread over the pages
    page = 100

    def listing(_payload, query):
        start = int(query.get('cursor', ['0'])[0])
        assert int(query['limit'][0]) <= 500
        nxt = start + page
        return 200, {
            'total': len(crops),
            'crops': crops[start:nxt],
            'next_cursor': str(nxt) if nxt < len(crops) else None,
        }

    routes[('GET', f'{P}/crops')] = (200, listing)
    routes[('GET', f'{P}/classes')] = (200, {'classes': [{'class_id': 7, 'class_name': 'x'}]})
    for c in crops:
        routes[('PUT', f'{P}/crops/{c["crop_id"]}/label')] = (200, {'class_id': 7})
    f = fake(routes)
    proc, data = run(f, tmp_path, '--only', 'vlm_label,confirm_labels', '--confirm-crops', '40')
    assert by_name(data)['confirm_labels']['status'] == 'pass', proc.stdout
    confirmed = {r[1].split('/crops/')[1].split('/')[0] for r in f.raw if r[0] == 'PUT'}
    by_photo: dict[str, set[str]] = {}
    for c in crops:
        by_photo.setdefault(c['image_id'], set()).add(c['crop_id'])
    chosen = {p for p, ids in by_photo.items() if ids & confirmed}
    assert all(by_photo[p] <= confirmed for p in chosen), 'a chosen photo is only partly labeled'
    assert 40 <= len(confirmed) < 40 + max(sizes)
    assert max(len(by_photo[p]) for p in chosen) <= min(
        len(ids) for p, ids in by_photo.items() if p not in chosen
    ), 'a larger photo was chosen before a smaller one'
    # the export splits by photo; 20 photos fill train, val and the 5-photo test holdout
    assert len(chosen) >= 20, sorted(chosen)
    assert any('whole photos' in e for e in by_name(data)['confirm_labels']['evidence'])


def test_promote_uses_the_namespaced_served_name(fake, tmp_path):
    # live API serves the model as <project>__<requested name>
    routes = _happy_routes()
    served = f'{SLUG}__acc_acc_test'
    routes[('POST', f'{P}/train/preflight')] = (200, {'blocked': False, 'checks': []})
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': 'j'})
    routes[('GET', f'{P}/train/status/j')] = (200, {'state': 'finished'})
    routes[('POST', f'{P}/train/promote/j')] = (
        202,
        {'promote_id': 'p1', 'served_name': served, 'status': 'building'},
    )
    routes[('GET', f'{P}/train/promote/j/jobs/p1')] = (
        200,
        {'promote_id': 'p1', 'served_name': served, 'status': 'done'},
    )
    routes[('POST', '/detect')] = (200, {'detections': []})
    routes[('DELETE', f'{P}/models/{served}')] = (200, {})
    f = fake(routes)
    proc, _data = run(f, tmp_path, '--only', 'train,promote,infer,model_delete,teardown')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(r[1] == f'/detect?model_name={served}' for r in f.raw), f.raw
    assert f.count('DELETE', f'{P}/models/{served}') == 1


def test_bakeoff_posts_run_and_dataset_refs(fake, tmp_path):
    routes = _happy_routes()
    routes[('POST', f'{P}/train/preflight')] = (200, {'blocked': False, 'checks': []})
    routes[('POST', f'{P}/train/start')] = (201, {'job_id': 'j'})
    routes[('GET', f'{P}/train/status/j')] = (200, {'state': 'finished'})
    routes[('GET', f'{P}/bakeoff/trained_models')] = (200, {'models': [{'run_id': 'j'}]})
    routes[('POST', f'{P}/bakeoff/run')] = (202, {'job_id': 'b1'})
    routes[('GET', f'{P}/bakeoff/status/b1')] = (200, {'state': 'done'})
    f = fake(routes)
    inst, bindir, _log = _fake_stack(tmp_path)
    proc, data = run(
        f, tmp_path, '--only', 'train,bakeoff,teardown', '--install-dir', str(inst),
        '--project-name', 'pn', path_prefix=f'{bindir}:',
    )  # fmt: skip
    assert by_name(data)['bakeoff']['status'] == 'pass', proc.stdout
    body = json.loads(next(r for r in f.raw if r[1].endswith('/bakeoff/run'))[2])
    assert body == {'models': [{'source': 'run', 'run_id': 'j'}], 'datasets': [{'id': 'run:j'}]}


def _folder_routes(*, failed: int = 0, final: str = 'completed', finish: bool = True, n: int = 3):
    """Fake bulk route: the ingest total grows by n once the run was started."""
    state = {'started': False}
    routes = _happy_routes()

    def start(_payload: str) -> tuple[int, object]:
        state['started'] = True
        return 202, {'run_id': 'r1', 'status': 'queued'}

    def status(_payload: str) -> tuple[int, object]:
        return 200, {'total': n if state['started'] else 0}

    def run_status(_payload: str) -> tuple[int, object]:
        return 200, {
            'run_id': 'r1',
            'status': final if finish else 'running',
            'progress': {'ingested': n, 'duplicates': 1, 'failed': failed},
        }

    routes[('POST', f'{P}/ingest/bulk')] = (202, start)
    routes[('GET', f'{P}/ingest/status')] = (200, status)
    routes[('GET', f'{P}/ingest/bulk/r1')] = (200, run_status)
    return routes


def test_ingest_folder_runs_one_bulk_run_and_reports_counts(fake, tmp_path):
    f = fake(_folder_routes())
    proc, data = run(f, tmp_path, '--only', 'ingest_folder', '--source-dir', '/data/source/x')
    ph = by_name(data)['ingest_folder']
    assert proc.returncode == 0, proc.stdout
    assert ph['status'] == 'pass', ph
    assert ph['required'] is True
    assert f.count('POST', f'{P}/ingest/bulk') == 1
    start = next(r for r in f.raw if r[:2] == ('POST', f'{P}/ingest/bulk'))
    assert json.loads(start[2])['folder'] == '/data/source/x'
    evidence = json.dumps(ph['evidence'])
    assert 'ingested=3' in evidence
    assert 'duplicates=1' in evidence
    assert (tmp_path / 'work' / 'state' / 'folder_ingested').read_text() == '3'


def test_ingest_folder_fails_when_a_photo_failed(fake, tmp_path):
    f = fake(_folder_routes(failed=1, final='completed_with_errors'))
    proc, data = run(f, tmp_path, '--source-dir', '/data/source/x', '--only', 'ingest_folder')
    ph = by_name(data)['ingest_folder']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert '1 failed photos' in ph['message']


def test_ingest_folder_without_source_dir_is_skipped(fake, tmp_path):
    proc, data = run(fake(), tmp_path, '--only', 'health,ingest_folder')
    ph = by_name(data)['ingest_folder']
    assert proc.returncode == 0, proc.stdout
    assert ph['status'] == 'skip'
    assert '--source-dir' in ph['message']


def test_ingest_folder_fails_at_the_timeout_when_the_run_never_finishes(fake, tmp_path):
    f = fake(_folder_routes(finish=False))
    proc, data = run(
        f, tmp_path, '--only', 'ingest_folder', '--source-dir', '/d', '--phase-timeout', '2'
    )
    ph = by_name(data)['ingest_folder']
    assert proc.returncode == 1
    assert ph['status'] == 'fail'
    assert 'not finished within 2s' in ph['message']


def _upgrade_install(tmp_path: Path) -> Path:
    """An install dir with a recorded version and a CLI that refuses the v9.9.9 upgrade as the product does."""
    inst = tmp_path / 'inst'
    (inst / '.install').mkdir(parents=True)
    (inst / '.install' / 'state.json').write_text('{\n  "version": "v1.2.3",\n  "x": 1\n}\n')
    cli = inst / 'openprocessor'
    cli.write_text(
        '#!/bin/bash\n'
        'if [[ " $* " == *" v9.9.9 "* ]]; then\n'
        '  echo "this version cannot upgrade in place; export your datasets and import them"\n'
        '  exit 1\n'
        'fi\n'
    )
    cli.chmod(0o755)
    return inst


def _backup_routes(taken_at: str | None) -> dict:
    points = [] if taken_at is None else [{'run_id': 'r1', 'taken_at': taken_at}]
    return {
        ('GET', '/ready'): (200, {'status': 'healthy'}),
        ('GET', '/curation/auth/status'): (200, {'setup_required': False}),
        ('GET', '/curation/projects'): (200, {'total': 1, 'projects': []}),
        ('GET', '/curation/backup'): (200, {'targets': [{'target_id': 't1'}]}),
        ('GET', '/curation/backup/targets/t1/restore_points'): (200, {'points': points}),
    }


def _upgrade(fake, tmp_path, taken_at):
    inst = _upgrade_install(tmp_path)
    return run(
        fake(_backup_routes(taken_at)), tmp_path, '--only', 'installer_upgrade',
        '--install-dir', str(inst), '--upgrade-version', 'v1.2.3',
    )  # fmt: skip


def test_the_upgrade_phase_passes_when_a_restore_point_is_newer_than_its_start(fake, tmp_path):
    _proc, data = _upgrade(fake, tmp_path, '2999-01-01T00:00:00.123456Z')
    ph = by_name(data)['installer_upgrade']
    assert ph['status'] == 'pass', ph


def test_the_upgrade_phase_fails_when_the_newest_restore_point_is_older_than_its_start(
    fake, tmp_path
):
    _proc, data = _upgrade(fake, tmp_path, '2020-01-01T00:00:00Z')
    ph = by_name(data)['installer_upgrade']
    assert ph['status'] == 'fail', ph
    assert 'restore point' in ph['message']


def test_the_upgrade_phase_fails_when_there_is_no_restore_point_at_all(fake, tmp_path):
    _proc, data = _upgrade(fake, tmp_path, None)
    ph = by_name(data)['installer_upgrade']
    assert ph['status'] == 'fail', ph
    assert 'restore point' in ph['message']


# --------------------------------------------------------------------------- vlm_live (issue #498)

LIVE_ID = 'qwen3-vl-4b'  # a row of examples/vlm/catalog.tsv


def _live_install(tmp_path: Path) -> tuple[Path, Path]:
    inst = tmp_path / 'inst'
    inst.mkdir()
    argv_log = tmp_path / 'cli.log'
    cli = inst / 'openprocessor'
    cli.write_text(f'#!/bin/bash\necho "$@" >> {argv_log}\n')
    cli.chmod(0o755)
    return inst, argv_log


def _live_world(
    *, overwrites_human: bool = False, spent: int = 28, loop_states: tuple[str, ...] = ('running',)
) -> dict:
    """A project with one person-labelled crop, ten machine crops, a VLM and a loop that ends."""
    crops = {
        f'c{i}': {'crop_id': f'c{i}', 'class_id': 0, 'label_validated': False,
                  'class_source': 'detector', 'test_holdout': False}
        for i in range(10)
    }  # fmt: skip
    crops['h'] = {'crop_id': 'h', 'class_id': 1, 'label_validated': True,
                  'class_source': 'human', 'test_holdout': False}  # fmt: skip
    seen = {'loop_polls': 0}
    routes = _vlm_routes(_endpoints(('env', 'env', 'ready')))
    routes[('POST', '/curation/vlm/endpoints/env/probe')] = (200, {'ok': True})
    routes[('POST', f'{P}/vlm/endpoints/env/activate')] = (200, {'active': {'name': 'env'}})

    def listing(_p, q):
        if q.get('ids'):
            want = q['ids'][0].split(',')
            found = [crops[i] for i in want if i in crops]
        elif q.get('label_validated') == ['true']:
            found = [c for c in crops.values() if c['label_validated']]
        elif q.get('label_validated') == ['false']:
            found = [c for c in crops.values() if not c['label_validated']]
        else:
            found = list(crops.values())
        return 200, {'total': len(found), 'crops': found[: int(q.get('limit', ['500'])[0])]}

    def label_batch(payload: str):
        for cid in json.loads(payload)['crop_ids']:
            if overwrites_human or not crops[cid]['label_validated']:
                crops[cid].update(class_id=2, class_source='vlm')
        return 202, {'job_id': 'lb1', 'status': 'queued'}

    def loop_state(_p):
        seen['loop_polls'] += 1
        i = seen['loop_polls']
        status = loop_states[i - 1] if i <= len(loop_states) else 'completed'
        done = status == 'completed'
        return 200, {
            'loop_id': 'L1', 'status': status,
            'stop_reason': 'budget_crops' if done else None,
            'budget': {'vlm': {'max_crops': 30, 'crops_spent': spent}},
        }  # fmt: skip

    routes[('GET', f'{P}/crops')] = (200, listing)
    routes[('POST', f'{P}/vlm/label_batch')] = (202, label_batch)
    routes[('POST', f'{P}/assist/loops')] = (200, {'loop_id': 'L1', 'status': 'queued'})
    routes[('GET', f'{P}/assist/loops/L1')] = (200, loop_state)
    routes[('POST', f'{P}/assist/loops/L1/cancel')] = (
        200,
        {'loop_id': 'L1', 'status': 'cancelled'},
    )
    return routes


def _live(fake, tmp_path, routes, *extra):
    inst, argv_log = _live_install(tmp_path)
    f = fake(routes)
    proc, data = run(
        f, tmp_path, '--only', 'vlm_live', '--install-dir', str(inst), '--vlm-live', LIVE_ID,
        '--vlm-crops', '6', *extra,
    )  # fmt: skip
    return f, proc, data, argv_log


def test_vlm_live_is_a_phase_after_vlm_switch_and_optional_without_its_flag():
    out = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out.index('vlm_switch') + 1 == out.index('vlm_live')


def test_vlm_live_skips_without_its_flag_and_never_fails_a_default_run(fake, tmp_path):
    proc, data = run(fake(), tmp_path, '--only', 'vlm_live')
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'skip'
    assert '--vlm-live' in ph['message']
    assert proc.returncode == 0


def test_vlm_live_needs_an_install_dir(fake, tmp_path):
    proc, _data = run(fake(), tmp_path, '--only', 'vlm_live', '--vlm-live', LIVE_ID)
    assert proc.returncode == 2
    assert '--install-dir' in proc.stderr


def test_vlm_live_refuses_an_id_the_catalog_does_not_list(fake, tmp_path):
    inst, argv_log = _live_install(tmp_path)
    _proc, data = run(
        fake(_live_world()), tmp_path, '--only', 'vlm_live',
        '--install-dir', str(inst), '--vlm-live', 'no-such-model',
    )  # fmt: skip
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'fail'
    assert 'no-such-model' in ph['message']
    assert not argv_log.exists()  # nothing was switched


def test_vlm_live_switches_labels_and_follows_a_real_loop_to_its_end(fake, tmp_path):
    f, proc, data, argv_log = _live(fake, tmp_path, _live_world())
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'pass', ph
    assert proc.returncode == 0
    assert argv_log.read_text().splitlines()[0] == f'vlm use {LIVE_ID} --yes'
    body = json.loads(next(r[2] for r in f.raw if (r[0], r[1]) == ('POST', f'{P}/assist/loops')))
    assert body['dry_run'] is False
    assert body['budget']['max_vlm_crops'] == 30
    assert body['on_budget'] == 'complete'
    batch = json.loads(next(r[2] for r in f.raw if r[1].endswith('/vlm/label_batch')))
    assert 'h' in batch['crop_ids']  # the person's crop is offered to the VLM on purpose
    ev = json.dumps(ph['evidence'])
    assert 'budget_crops' in ev
    assert 'queued' in ev
    assert 'completed' in ev
    assert 'lock' in ev


def test_vlm_live_fails_when_the_vlm_overwrites_a_person_labelled_crop(fake, tmp_path):
    _f, _proc, data, _log = _live(fake, tmp_path, _live_world(overwrites_human=True))
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'fail'
    assert 'lock rule' in ph['message']


def test_vlm_live_fails_when_the_loop_spends_past_its_budget(fake, tmp_path):
    _f, _proc, data, _log = _live(fake, tmp_path, _live_world(spent=45))
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'fail'
    assert 'budget' in ph['message']


def test_vlm_live_fails_on_a_loop_that_ends_failed(fake, tmp_path):
    _f, _proc, data, _log = _live(fake, tmp_path, _live_world(loop_states=('running', 'failed')))
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'fail'
    assert 'failed' in ph['message']


def test_vlm_live_cancels_a_loop_that_never_ends(fake, tmp_path):
    routes = _live_world(loop_states=('running',) * 1000)
    f, _proc, data, _log = _live(fake, tmp_path, routes, '--phase-timeout', '1')
    ph = by_name(data)['vlm_live']
    assert ph['status'] == 'fail'
    assert 'not finished' in ph['message']
    assert ('POST', f'{P}/assist/loops/L1/cancel') in f.requests


def test_a_failed_upgrade_seed_ends_the_run_at_once_with_its_message(fake, tmp_path):
    """An upgrade of an install the seed did not finish proves nothing: it would run for hours on a wrong start."""
    inst = _upgrade_install(tmp_path)  # it records v1.2.3, so the seed of a v0.7.0 upgrade fails
    proc, data = run(
        fake(), tmp_path, '--only', 'upgrade_seed,upgrade_layout,health', '--upgrade-from', 'v0.7.0',
        '--project-name', 'p', '--install-dir', str(inst),
    )  # fmt: skip
    ph = by_name(data)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert ph['upgrade_seed']['status'] == 'fail', ph['upgrade_seed']
    for later in ('upgrade_layout', 'health'):
        assert ph[later]['status'] == 'skip', ph[later]
        assert ph[later]['message'].startswith('not run: upgrade_seed failed: ')
        assert 'v1.2.3' in ph[later]['message']
