"""A library is refused on every workspace route (``409 project_is_library``), and the table that says
which routes a library may use is checked against the real route table.

A library hides trashed and hidden photos (and, later, exclusion rules) on its own ``/library/...``
routes only. A workspace route reads the same photos with none of that, so each one refuses a library
unless it is listed in ``LIBRARY_OPEN_ROUTES`` with a reason. The walks here fail when a route is added
under a group nobody has decided on.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
from _route_helpers import api_routes
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from src.config.project_context import set_bound_project
from src.core.exceptions import RequestRejectedError
from src.main import app as full_app
from src.routers.curation._library_routes import (
    LIBRARY_OPEN_ROUTES,
    LIBRARY_REFUSED_WITHIN_OPEN,
    library_may_use,
)
from src.routers.curation._mounting import curation_scoped_routers, mount_curation
from src.routers.curation._project_deps import bind_path_project, install_project_exception_handlers
from src.services.library.scope import require_workspace


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

PROJECTS = '/curation/projects/{project}'
# Routes on the global router: they carry the project in their path, bind it themselves and are the
# project's own lifecycle and counts (not a read of its photos), so the scoped guard never sees them.
GLOBAL_PROJECT_ROUTES = frozenset(
    {('POST', '/archive'), ('POST', '/unarchive'), ('POST', '/clone_settings'), ('GET', '/stats')}
)
# The decision for every group of workspace routes a library does not use: the reason it is refused.
WORKSPACE_ONLY: dict[str, str] = {
    '/images': 'lists, serves and reprocesses the project photos through the workspace filter',
    '/crops': 'reads and labels the project photos as crops',
    '/search': 'visual and text search over the project photos',
    '/map': 'the workspace map of the project photos (a library has its own /library/map)',
    '/table': 'the workspace table of the project photos',
    '/clusters': 'clusters of the project photos',
    '/cluster': 'rebuilds the project clustering projection',
    '/viz': 'the embedding projection of the project photos',
    '/review': 'the review tabs read the project photos',
    '/regions': 'region boxes of the project photos',
    '/reprocess': 're-runs the detectors on project photos',
    '/stats': 'counts over the project photos',
    '/detections': 'detection counts over the project photos',
    '/export': 'writes the project photos into datasets',
    '/training_set': 'builds a training set from the project photos',
    '/training_cohorts': 'training cohorts of the project photos',
    '/select': 'picks project photos for labeling',
    '/selection': 'summary of a selection of project photos',
    '/scores': 'scores the project photos',
    '/quality': 'training readiness of the project photos',
    '/audit': 'audits the labels of the project photos',
    '/label_ops': 'label operations on the project photos',
    '/datasets': 'dataset import into the project',
    '/test_holdout': 'the frozen holdout of the project photos',
    '/train': 'training on the project photos',
    '/bakeoff': 'bake-off on the project photos',
    '/probe': 'probe runs on the project photos',
    '/assist': 'assist runs and loops on the project photos',
    '/pipeline': 'the auto-label pipeline over the project photos',
    '/vlm': 'VLM labeling of the project photos',
    '/next_steps': 'the labeling loop of a workspace',
    '/exclude_reasons': 'the vocabulary of workspace crop exclusion',
    '/plate_text': 'the groups of the text read on the objects of the project photos (its policy and words routes are open to a library)',
    '/region_text': 'the text readings (reread, vote, runs) of the objects of the project photos',
}


def _groups(path: str, table: dict[str, Any]) -> bool:
    return any(path == p or path.startswith(p + '/') for p in table)


def _scoped(routes: Any) -> list[tuple[str, str, str]]:
    """``(method, path relative to the project, full path)`` of every route under a project."""
    return [
        (method, ctx.path[len(PROJECTS) :], ctx.path)
        for ctx in routes
        if ctx.path.startswith(PROJECTS + '/')
        for method in sorted(ctx.original_route.methods)
    ]


def test_require_workspace_refuses_a_library_with_409_project_is_library(bound_library) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        require_workspace()
    assert caught.value.status_code == 409
    assert caught.value.detail['error'] == 'project_is_library'
    assert caught.value.detail['project'] == 'memories'


def test_require_workspace_lets_a_workspace_through(
    bound_workspace,
) -> None:  # smoke: require workspace lets a workspace through
    require_workspace()


@pytest.fixture
def library_app(library_record: ProjectRecord) -> FastAPI:
    """Every scoped curation router mounted as in production, the bound project being a library."""
    app = FastAPI()
    mount_curation(
        app,
        api_prefix='/curation',
        global_router=APIRouter(),
        scoped_routers=curation_scoped_routers(),
    )
    install_project_exception_handlers(app)

    async def bind_library() -> ProjectRecord:
        set_bound_project(library_record, read_only=False)
        return library_record

    app.dependency_overrides[bind_path_project] = bind_library
    return app


def _url(rel: str) -> str:
    return '/curation/projects/memories' + re.sub(r'\{[^}]+\}', 'x1', rel)


def test_every_workspace_route_refuses_a_library(library_app: FastAPI) -> None:
    client = TestClient(library_app, raise_server_exceptions=False)
    wrong = []
    asked = 0
    for method, rel, _full in _scoped(api_routes(library_app)):
        if library_may_use(rel):
            continue
        asked += 1
        answer = client.request(method, _url(rel))
        detail = answer.json().get('detail') if answer.status_code < 500 else None
        code = detail.get('error') if isinstance(detail, dict) else None
        if (answer.status_code, code) != (409, 'project_is_library'):
            wrong.append(f'{method} {rel}: {answer.status_code} {code}')
    assert asked > 150  # a walk that asked few routes proved little
    assert not wrong, '\n'.join(wrong)


def test_every_project_route_is_decided() -> None:
    undecided = []
    for method, rel, _full in _scoped(api_routes(full_app)):
        if (method, rel) in GLOBAL_PROJECT_ROUTES or rel.startswith('/library'):
            continue
        if library_may_use(rel) or _groups(rel, WORKSPACE_ONLY | LIBRARY_REFUSED_WITHIN_OPEN):
            continue
        undecided.append(f'{method} {rel}')
    assert not undecided, (
        'a route under a project that a library may use (add it to LIBRARY_OPEN_ROUTES with a reason) '
        'or may not (add its group to WORKSPACE_ONLY here):\n' + '\n'.join(undecided)
    )


def test_every_open_entry_has_a_reason_and_names_a_real_route() -> None:
    rels = [rel for _m, rel, _f in _scoped(api_routes(full_app))]
    for table in (LIBRARY_OPEN_ROUTES, LIBRARY_REFUSED_WITHIN_OPEN):
        for path, reason in table.items():
            assert reason.strip(), path
            assert any(rel == path or rel.startswith(path + '/') for rel in rels), (
                f'{path} names no route'
            )
    for path in LIBRARY_REFUSED_WITHIN_OPEN:
        assert any(path.startswith(open_ + '/') for open_ in LIBRARY_OPEN_ROUTES), path


def test_a_refusal_inside_an_open_group_wins() -> None:
    assert library_may_use('/classes')
    assert library_may_use('/classes/{class_id}')
    assert not library_may_use('/classes/{class_id}/crops')
    assert library_may_use('/images/{image_id}/thumbnail')
    assert not library_may_use('/images/{image_id}')
    assert not library_may_use('/images')
    assert library_may_use('/library/timeline/photos')
    assert not library_may_use('/librarian')


def test_a_library_reads_the_plate_text_words_and_privacy_but_not_the_groups() -> None:
    assert library_may_use('/plate_text/words')
    assert library_may_use('/privacy')
    assert not library_may_use('/plate_text/policy')
    assert not library_may_use('/plate_text/groups')


def test_every_workspace_only_group_names_a_real_route() -> None:
    rels = [rel for _m, rel, _f in _scoped(api_routes(full_app))]
    for group in WORKSPACE_ONLY:
        assert any(_groups(rel, {group: 1}) for rel in rels), f'{group} names no route'
