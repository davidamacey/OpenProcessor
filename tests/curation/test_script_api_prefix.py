"""Scripts and side-car containers build API URLs from ``CURATION_PREFIX``, never a hardcoded
``/curation`` (the prefix is a constant; a script that takes a prefix argument is handed it)."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from _scan import parsed, spelling


if TYPE_CHECKING:
    from scripts.curation.worker.state import _ItemTask


REPO_ROOT = Path(__file__).resolve().parents[2]
_SCANNED = [REPO_ROOT / 'scripts', REPO_ROOT / 'docker']


def _url_literals_with_prefix(path: Path) -> list[str]:
    """f-strings, and plain strings that look like URLs, embedding
    ``/curation/`` — i.e. URL construction, not help text or docstrings."""
    tree = parsed(path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = ''.join(
                v.value
                for v in node.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if '/curation/' in text or text.endswith('/curation'):
                hits.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}')
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(('http://', 'https://'))
            and '/curation' in node.value
        ):
            hits.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}')
    return hits


def test_no_hardcoded_curation_prefix_in_script_urls() -> None:
    hits: list[str] = []
    for path in spelling('/curation', *_SCANNED):  # both shapes spell the prefix
        hits.extend(_url_literals_with_prefix(path))
    assert hits == []


class _RecordingClient:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def post(self, url: str, **_: Any) -> Any:
        self.urls.append(url)

        class _Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {'job_id': 'j1', 'status': 'completed', 'id': 'j1', 'result': {}}

        return _Resp()

    async def get(self, url: str, **kwargs: Any) -> Any:
        return await self.post(url, **kwargs)


@pytest.fixture
def beta_bound() -> Any:
    """A process-wide bind to project ``beta`` -- what bulk_writer's
    background publisher runs under (script/worker entry point, not a
    request)."""
    from datetime import UTC, datetime

    from src.config.curation_accessors import base_curation_config
    from src.config.project_context import bind_process_project
    from src.config.projects import ProjectRecord, resources_for_new

    now = datetime.now(UTC).isoformat()
    record = ProjectRecord(
        slug='beta',
        display_name='Beta',
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new('beta', base_curation_config()),
    )
    bind_process_project(record)
    yield record
    bind_process_project(None)


@pytest.mark.unbound
@pytest.mark.asyncio
async def test_vlm_worker_uses_configured_prefix() -> None:
    mod = importlib.import_module('scripts.curation.vlm_worker')
    client = _RecordingClient()
    await mod.label_batch(
        client, api='http://api', api_prefix='/custom-mount', slug='alpha', crop_ids=['c1']
    )
    assert client.urls == [
        'http://api/custom-mount/projects/alpha/vlm/label_batch',
        'http://api/custom-mount/projects/alpha/jobs/j1',
    ]


@pytest.mark.unbound
@pytest.mark.asyncio
@pytest.mark.usefixtures('beta_bound', 'reference_region_profile')
async def test_worker_event_publisher_posts_to_the_bound_project(
    monkeypatch: pytest.MonkeyPatch, beta_bound: Any
) -> None:
    """The detection worker's region events go to its own project's
    ``/events/publish``, never an unscoped path."""
    from scripts.curation.worker import bulk_writer

    posted: list[str] = []

    class _Client:
        async def post(self, url: str, **_: Any) -> None:
            posted.append(url)

    class _Task:
        crop_id = 'beta-item-1'
        update_doc = {'region_status': 'detected'}

    monkeypatch.setattr(bulk_writer, '_EVENT_API_URL', 'http://api')
    monkeypatch.setattr(bulk_writer, 'event_client', lambda: _Client())
    await bulk_writer._publish_region_events(cast('list[_ItemTask]', [_Task()]))
    assert posted == ['http://api/curation/projects/beta/events/publish']


@pytest.mark.parametrize(
    ('module', 'argv'),
    [
        ('scripts.curation.ingest_upload', ['--root', '/tmp']),
        ('scripts.curation.import_labeled_dataset', ['--dataset', '/tmp']),
    ],
)
def test_ingest_tools_default_api_base_is_the_curation_mount(module: str, argv: list[str]) -> None:
    mod = importlib.import_module(module)
    args = mod.build_parser().parse_args(argv)
    assert args.api_base == 'http://localhost:4603/curation'


@pytest.mark.parametrize(
    ('in_container', 'expected'),
    [(False, 'http://localhost:4603/curation'), (True, 'http://api:8000/curation')],
)
def test_bulk_ingest_default_api_base_works_in_the_container_and_on_the_host(
    monkeypatch: pytest.MonkeyPatch, in_container: bool, expected: str
) -> None:
    """Inside the Python API container nothing listens on 8000 (uvicorn is on 4613); the product's
    API is the front, reached as ``api:8000``. The published 4603 is the host's view (#288)."""
    mod = importlib.import_module('scripts.curation.bulk_ingest')
    monkeypatch.setattr(mod, '_in_container', lambda: in_container)
    assert mod.build_parser().parse_args(['--folder', '/tmp']).api_base == expected
