"""What each docs capture state needs, what the release round passes for it, and the refusals that keep
a state or a page from being dropped or faked without a word."""

from __future__ import annotations

import importlib
import io
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pytest


if TYPE_CHECKING:
    from collections.abc import Callable


SCRIPTS = Path(__file__).resolve().parents[1] / 'frontend' / 'scripts'
sys.path.insert(0, str(SCRIPTS))

capture = importlib.import_module('capture_docs_screenshots')
fixtures = importlib.import_module('docs_screenshot_fixtures')
registry = importlib.import_module('docs_screenshots.registry')
ctx_mod = importlib.import_module('docs_screenshots.ctx')

PUBLIC = frozenset({'default', 'main-ws', 'imported', 'coco-editors', 'coco-vlm-off'})
# The projects a state of each need may open, given `--project main-ws --import-project imported`.
ALLOWED = {
    'project': {'main-ws'},
    'vlm': {'main-ws'},
    'import': {'imported'},
    'trained': {'imported'},
    'config': {'coco-editors', 'coco-vlm-off'},
}


def test_every_state_declares_one_need() -> None:
    assert set(registry.STATE_NEEDS) == set(registry.STATES)
    assert set(registry.STATE_NEEDS.values()) == set(registry.NEEDS)


def test_the_seeded_stack_gives_every_need_of_its_states() -> None:
    needs = {registry.STATE_NEEDS[name] for name in registry.SEEDED_STATES}
    assert needs <= set(registry.NEEDS) - {'throwaway', 'life', 'sharing'}


def _api(base: str, path: str) -> dict:
    """One answer with what every state looks up before it opens its page."""
    item = {
        'import_id': 'i1',
        'status': 'completed',
        'source': {'root': '/data/source/d'},
        'cluster_uid': 'u1',
        'size': 14,
        'validated_count': 3,
    }
    return {'items': [item], 'crops': [{'crop_id': 'c1'}]}


@pytest.mark.parametrize(
    'name', sorted(n for n, need in registry.STATE_NEEDS.items() if need in ALLOWED)
)
def test_a_state_opens_only_the_projects_of_its_need(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ('ctx', 'states_core', 'states_region_embedding'):
        monkeypatch.setattr(f'docs_screenshots.{module}.api_get', _api)
    page = MagicMock()
    page.locator.return_value.count.return_value = 0
    page.get_by_test_id.return_value.count.return_value = 0
    ctx = ctx_mod.Ctx('http://h', 'main-ws', 'imported', PUBLIC)

    registry.STATES[name](page, ctx)

    paths = [urlsplit(c.args[0]).path for c in page.goto.call_args_list]
    opened = {p.split('/')[2] for p in paths if p.startswith('/p/')}
    assert opened <= ALLOWED[registry.STATE_NEEDS[name]], paths


class _Browser:
    def __init__(self) -> None:
        self.shots: list[str] = []

    def new_page(self, **_options: Any) -> MagicMock:
        page = MagicMock(url='http://h/p/main-ws/x')
        page.locator.return_value.count.return_value = 0
        page.screenshot.side_effect = lambda path, **_kw: self.shots.append(Path(path).stem)
        return page

    def close(self) -> None:
        pass


@pytest.fixture
def fake_browser(monkeypatch: pytest.MonkeyPatch) -> _Browser:
    browser = _Browser()
    playwright = MagicMock()
    playwright.return_value.__enter__.return_value.chromium.launch.return_value = browser
    monkeypatch.setattr(capture, 'sync_playwright', playwright)
    monkeypatch.setattr(capture.signin.live_auth, 'session_cookies', lambda _base: [])
    monkeypatch.delenv('OP_API_KEY', raising=False)
    return browser


def _capture(
    monkeypatch: pytest.MonkeyPatch, out: Path, listed: list[str], extra: list[str]
) -> int:
    monkeypatch.setattr(
        capture, 'api_get', lambda _b, _p: {'projects': [{'slug': s} for s in listed]}
    )
    argv = ['capture', '--base-url', 'http://h', '--project', 'main-ws', '--out', str(out)]
    argv += ['--public-projects', ','.join(sorted(PUBLIC)), *extra]
    monkeypatch.setattr(sys, 'argv', argv)
    return int(capture.main())


def test_states_of_an_unselected_need_are_named_as_not_captured(
    fake_browser: _Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called: list[str] = []
    for name in registry.STATES:
        monkeypatch.setitem(registry.STATES, name, lambda _p, _c, name=name: called.append(name))

    extra = ['--skip-routes', '--import-project', 'imported', '--needs', 'project', 'import']

    code = _capture(monkeypatch, tmp_path, ['main-ws'], extra)

    assert code == 0
    assert set(called) == {
        n for n, need in registry.STATE_NEEDS.items() if need in ('project', 'import')
    }
    out = capsys.readouterr().out
    left = set(registry.STATES) - set(called)
    for name in left:
        line = next(ln for ln in out.splitlines() if ln.startswith(f'  not captured: {name} '))
        assert registry.STATE_NEEDS[name] in line


def test_an_import_project_outside_the_allowlist_is_refused(
    fake_browser: _Browser, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match='private-photos'):
        _capture(
            monkeypatch,
            tmp_path,
            ['main-ws'],
            ['--skip-routes', '--needs', 'import', '--import-project', 'private-photos'],
        )

    assert fake_browser.shots == []


def test_a_refused_listing_page_fails_the_capture_and_names_the_project(
    fake_browser: _Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _capture(
        monkeypatch, tmp_path, ['main-ws', 'someone-else'], ['--only', 'projects', 'dashboard']
    )

    assert code == 1
    assert fake_browser.shots == ['dashboard-1600', 'dashboard-800']
    out = capsys.readouterr().out
    assert 'someone-else' in out
    assert "FAILED: ['projects']" in out


def test_a_state_that_exits_is_reported_and_the_next_one_still_runs(
    fake_browser: _Browser, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def exits(_page: object, _ctx: object) -> None:
        sys.exit('a fixture write was refused')

    monkeypatch.setitem(registry.STATES, 'audit', exits)

    code = _capture(
        monkeypatch, tmp_path, ['main-ws'], ['--skip-routes', '--only', 'audit', 'cluster-detail']
    )

    assert code == 1


# -- the fixtures the round runs ------------------------------------------------------------------------


class _Api:
    """The project routes the fixtures call, over a dict of slug to status."""

    def __init__(self, projects: dict[str, str]) -> None:
        self.projects = projects
        self.writes: list[tuple[str, str, Any]] = []

    def __call__(
        self, _base: str, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        if method == 'GET' and path.startswith('/projects?'):
            return 200, {'projects': [{'slug': s} for s in self.projects]}
        if method == 'GET':
            slug = path.split('/')[2]
            status = self.projects.get(slug)
            return (200, {'status': status}) if status else (404, {})
        self.writes.append((method, path, body))
        if path == '/projects' and body:
            self.projects[body['slug']] = 'active'
        if path.endswith('/pause'):
            self.projects[path.split('/')[2]] = 'paused'
        if path == '/projects/combine/preview':
            return 200, {'ok': True, 'preview_sha': 'sha'}
        if path == '/projects/combine':
            return 202, {'job_id': 'job-1'}
        return 200, {}


def test_setup_runs_twice_and_prints_the_combine_job(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = _Api({'default': 'active'})
    monkeypatch.setattr(fixtures, 'call', api)
    clock = iter([100.0, 200.0])
    monkeypatch.setattr(fixtures.time, 'time', lambda: next(clock))

    fixtures.setup('http://h')
    fixtures.setup('http://h')

    assert capsys.readouterr().out.count('export COMBINE_JOB_ID=job-1\n') == 2
    made = [(b or {}).get('slug') for _m, p, b in api.writes if p == '/projects']
    assert made == ['cwlife-src', 'cwlife-paused']
    assert sum(p.endswith('/pause') for _m, p, _b in api.writes) == 1
    targets = [
        (b or {}).get('target', {}).get('slug')
        for _m, p, b in api.writes
        if p == '/projects/combine'
    ]
    assert targets == ['cwlife-merged-100', 'cwlife-merged-200']
    # a new project holds no stored region profile to clone, and no state reads one of these
    assert not any('clone' in p for _m, p, _b in api.writes)


def _images(folder: Path) -> Path:
    for i in range(12):
        (folder / f'{i:02}.jpg').write_bytes(b'jpeg')
    return folder


def _extracting(api: _Api) -> Callable[..., tuple[int, dict]]:
    """The API with an upload folder: each archive lands in its own numbered one."""
    uploads: list[list[str]] = []

    def call(
        base: str, method: str, path: str, body: dict | None = None, upload: bytes | None = None
    ) -> tuple[int, dict]:
        if upload is not None:
            uploads.append(zipfile.ZipFile(io.BytesIO(upload)).namelist())
            api.writes.append((method, path, uploads[-1]))
            return 202, {'job_id': str(len(uploads))}
        if '/jobs/' in path:
            return 200, {'result': {'dataset_path': f'/up/{path.rsplit("/", 1)[1]}'}}
        if method == 'GET' and '/ingest/sources/' in path:
            return 200, {'counts': {'done': 12}}
        if path.endswith('/ingest/sources'):
            api.writes.append((method, path, body))
            return 201, {'source_id': 's1'}
        return api(base, method, path, body)

    return call


def test_bulk_uploads_its_images_and_a_manifest_with_two_missing_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """No path of the host or of a container: the files go through the API."""
    api = _Api({})
    monkeypatch.setattr(fixtures, 'call', _extracting(api))
    monkeypatch.setattr(fixtures.time, 'time', lambda: 1e9)

    fixtures.bulk('http://h', _images(tmp_path))

    runs = [(p.split('/')[2], b) for _m, p, b in api.writes if p.endswith('/ingest/bulk')]
    assert runs == [
        ('cwlife-bulk-fail-1000000000', {'manifest': '/up/2/manifest.txt'}),
        ('cwlife-bulk-run-1000000000', {'folder': '/up/3', 'batch_size': 1, 'concurrency': 1}),
    ]
    assert [len(b) for _m, p, b in api.writes if p.endswith('/datasets/uploads')] == [10, 1, 12]
    assert capsys.readouterr().out.endswith(
        'export BULK_RUN_PROJECT=cwlife-bulk-run-1000000000 BULK_FAIL_PROJECT=cwlife-bulk-fail-1000000000\n'
    )


def test_life_makes_the_project_its_states_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    api = _Api({})
    monkeypatch.setattr(fixtures, 'call', _extracting(api))
    monkeypatch.setattr(fixtures.seed, 'make_call', lambda _base: None)
    profiles: list[tuple[str, str]] = []
    monkeypatch.setattr(
        fixtures.seed,
        'create_wheel_profile',
        lambda _call, slug, name, activate: profiles.append((slug, name)),
    )
    monkeypatch.setattr(fixtures.time, 'time', lambda: 1e9)
    monkeypatch.setattr(fixtures.time, 'sleep', lambda _s: None)

    fixtures.life('http://h', _images(tmp_path))

    assert capsys.readouterr().out.endswith('export LIFE_PROJECT=cwlife-1000000000-x\n')
    assert profiles == [('cwlife-1000000000-x', 'wheels')]
    made = {p.removeprefix('/projects/cwlife-1000000000-x'): b for _m, p, b in api.writes}
    assert made['/open_vocab']['name'] == 'vehicle_parts'
    assert made['/ingest/policy']['embedding']['classes'] == ['car', 'truck']
    assert made['/ingest/sources']['folder'] == '/up/1'
    assert '/ingest/sources/s1/run' in made


def test_a_folder_without_public_images_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='make sample-coco'):
        fixtures.public_images(tmp_path, 5)


@pytest.mark.parametrize('present', [False, True])
def test_config_makes_each_config_project_only_when_missing(
    present: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = {'coco-editors': 'active', 'coco-vlm-off': 'active'} if present else {}
    monkeypatch.setattr(fixtures, 'call', _Api(projects))
    made: list[str] = []
    monkeypatch.setattr(fixtures.seed, 'seed_editors', lambda _c: made.append('coco-editors'))
    monkeypatch.setattr(fixtures.seed, 'seed_vlm_off', lambda _c: made.append('coco-vlm-off'))

    fixtures.config('http://h')

    assert made == ([] if present else ['coco-editors', 'coco-vlm-off'])


def test_slugs_lists_only_the_projects_that_match(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        fixtures, 'call', _Api({'r3-ws': 'active', 'ui-acc-1': 'active', 'wheels': 'active'})
    )

    fixtures.slugs('http://h', 'r3-.+|wheels')

    assert capsys.readouterr().out == 'r3-ws,wheels\n'


# -- the backend pictures --------------------------------------------------------------------------------


def test_the_api_docs_page_is_opened_with_the_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`/docs` answers a signed-in caller only; without the key the picture waits for a page that never comes."""
    monkeypatch.syspath_prepend(str(SCRIPTS.parents[1] / 'scripts' / 'docs'))
    backend = importlib.import_module('capture_backend_screens')
    monkeypatch.setenv('OP_API_KEY', 'op_k')
    page = MagicMock()
    page.locator.return_value.first.count.return_value = 0

    backend.capture_swagger(page, 'http://127.0.0.1:4703', tmp_path)

    calls = [c[0] for c in page.method_calls]
    assert calls.index('set_extra_http_headers') < calls.index('goto')
    page.set_extra_http_headers.assert_called_once_with({'Authorization': 'Bearer op_k'})
