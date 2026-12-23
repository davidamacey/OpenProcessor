"""Route mounting (projects_plan.md §3.2, owner decision "no backwards
compatibility", review delta 1): every curation route is scoped under
``/curation/projects/{project}`` or is one of the global routes; there is
no unscoped alias, so an unscoped curation path is a 404, and the global
routes answer with nothing bound."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _route_helpers import api_routes, router_routes
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.routing import RouteContext


API = '/curation'
SCOPED = f'{API}/projects/{{project}}'

# Unscoped curation paths that are global by nature (served in OpenAPI).
# The P3 lifecycle mutations (create/patch/archive/unarchive/
# clone_settings/delete) act *on* a project, not *within* one, so they
# stay on global_router like the P1 reads. ``/stats`` is conceptually
# scoped (delta 9c: it reads the bound project's own counts) but is
# registered directly on global_router with its own `bind_path_project`
# dependency rather than through the `{SCOPED}` double-mount, since
# lifecycle routes never go through the scoped/alias split.
GLOBAL_ROUTES = frozenset(
    {
        ('GET', f'{API}/projects'),
        ('POST', f'{API}/projects'),
        ('GET', f'{API}/projects/{{project}}'),
        ('PATCH', f'{API}/projects/{{project}}'),
        ('DELETE', f'{API}/projects/{{project}}'),
        ('POST', f'{API}/projects/{{project}}/archive'),
        ('POST', f'{API}/projects/{{project}}/unarchive'),
        ('POST', f'{API}/projects/{{project}}/clone_settings'),
        ('GET', f'{API}/projects/{{project}}/stats'),
        ('POST', f'{API}/projects/combine/preview'),
        ('POST', f'{API}/projects/combine'),
        ('GET', f'{API}/projects/combine/{{job_id}}'),
        ('POST', f'{API}/projects/combine/{{job_id}}/cancel'),
        ('POST', f'{API}/projects/combine/{{job_id}}/resume'),
        ('GET', f'{API}/health'),
        # what is running, the licence and the notices belong to the deployment, not a project
        ('GET', f'{API}/about'),
        ('GET', f'{API}/about/license'),
        ('GET', f'{API}/about/notices'),
        ('GET', f'{API}/system/status'),
        # what this deployment can do (GPU, models, services) is not a project's
        ('GET', f'{API}/system/capabilities'),
        ('GET', f'{API}/events'),
        # a project create or delete belongs to no project, so its job is read here
        ('GET', f'{API}/jobs/{{job_id}}'),
        # the VLM endpoint registry and local model catalog are
        # deployment-wide; only the per-project activation is scoped.
        ('GET', f'{API}/vlm/catalog'),
        ('GET', f'{API}/vlm/local'),
        ('POST', f'{API}/vlm/local/select'),
        ('DELETE', f'{API}/vlm/local/select'),
        ('GET', f'{API}/vlm/endpoints'),
        ('GET', f'{API}/vlm/endpoints/schema'),
        ('POST', f'{API}/vlm/endpoints/validate'),
        ('GET', f'{API}/vlm/endpoints/{{name}}'),
        ('GET', f'{API}/vlm/endpoints/{{name}}/revisions'),
        ('GET', f'{API}/vlm/endpoints/{{name}}/revisions/{{revision}}'),
        ('POST', f'{API}/vlm/endpoints'),
        ('POST', f'{API}/vlm/endpoints/{{name}}/clone'),
        ('PUT', f'{API}/vlm/endpoints/{{name}}'),
        ('DELETE', f'{API}/vlm/endpoints/{{name}}'),
        ('POST', f'{API}/vlm/endpoints/{{name}}/probe'),
        # the embedding model catalog is deployment-wide (ES-B); the spaces built from
        # it are scoped under the project.
        ('GET', f'{API}/embedding/models'),
        ('GET', f'{API}/serving_profiles'),
        ('GET', f'{API}/serving_profiles/schema'),
        ('GET', f'{API}/serving_profiles/active'),
        ('GET', f'{API}/serving_profiles/{{name}}'),
        ('PUT', f'{API}/serving_profiles/{{name}}'),
        ('DELETE', f'{API}/serving_profiles/{{name}}'),
        ('POST', f'{API}/serving_profiles/{{name}}/activate'),
        # chapter 13: accounts are deployment-wide, not inside one project
        # sign-in, sessions, setup links, passkeys and single sign-on belong to no project
        ('GET', f'{API}/auth/status'),
        ('POST', f'{API}/auth/login'),
        ('POST', f'{API}/auth/logout'),
        ('GET', f'{API}/auth/session'),
        ('POST', f'{API}/auth/reauth'),
        ('GET', f'{API}/auth/admin_check'),
        ('GET', f'{API}/auth/setup/{{token}}'),
        ('POST', f'{API}/auth/setup/{{token}}/password'),
        ('POST', f'{API}/auth/setup/{{token}}/passkey/options'),
        ('POST', f'{API}/auth/setup/{{token}}/passkey/verify'),
        ('POST', f'{API}/auth/passkey/sign_in/options'),
        ('POST', f'{API}/auth/passkey/sign_in/verify'),
        ('POST', f'{API}/auth/reauth/passkey/options'),
        ('POST', f'{API}/auth/reauth/passkey/verify'),
        ('GET', f'{API}/auth/oidc/start'),
        ('GET', f'{API}/auth/oidc/callback'),
        ('GET', f'{API}/auth/oidc/reauth'),
        # a person's own account
        ('GET', f'{API}/account'),
        ('PATCH', f'{API}/account'),
        ('POST', f'{API}/account/password'),
        ('GET', f'{API}/account/sessions'),
        ('POST', f'{API}/account/sessions/revoke_others'),
        ('DELETE', f'{API}/account/sessions/{{session_id}}'),
        ('GET', f'{API}/account/activity'),
        # a person's own keys
        ('GET', f'{API}/account/api_keys'),
        ('POST', f'{API}/account/api_keys'),
        ('DELETE', f'{API}/account/api_keys/{{key_id}}'),
        # a person's own passkeys
        ('POST', f'{API}/account/passkeys/options'),
        ('POST', f'{API}/account/passkeys'),
        ('GET', f'{API}/account/passkeys'),
        ('PATCH', f'{API}/account/passkeys/{{passkey_id}}'),
        ('DELETE', f'{API}/account/passkeys/{{passkey_id}}'),
        # a person's own usage, PIN and locked-folder elevation (chapter 13 INTERFACE: "GET /account/usage",
        # "PUT /account/pin; POST /account/locked/unlock, /account/locked/lock")
        ('GET', f'{API}/account/usage'),
        ('GET', f'{API}/account/ui_preferences'),
        ('PATCH', f'{API}/account/ui_preferences'),
        ('PUT', f'{API}/account/pin'),
        ('POST', f'{API}/account/locked/unlock'),
        ('POST', f'{API}/account/locked/lock'),
        # the phone's connect code, asked by the signed-in web page; its token exchange has no session yet
        ('POST', f'{API}/account/devices/connect'),
        ('POST', f'{API}/auth/device/token'),
        # the phone's own key ends itself at sign-out; it names no project
        ('DELETE', f'{API}/auth/device/key'),
        # approving a phone on the signed-in computer (RFC 8628 shape): the computer makes, reads and decides a
        # pairing for the person's own library; the phone has no session yet, so it previews, claims and collects
        ('POST', f'{API}/account/devices/pairings'),
        ('GET', f'{API}/account/devices/pairings/{{pairing_id}}'),
        ('POST', f'{API}/account/devices/pairings/{{pairing_id}}/approve'),
        ('POST', f'{API}/account/devices/pairings/{{pairing_id}}/deny'),
        ('POST', f'{API}/auth/device/pairing/preview'),
        ('POST', f'{API}/auth/device/pairing/claim'),
        ('POST', f'{API}/auth/device/pairing/token'),
        # the install's remote-access checks (chapter 15 INTERFACE: "GET /curation/server/remote_access (admin)")
        ('GET', f'{API}/server/remote_access'),
        # chapter 15 INTERFACE (``mount_sharing``): a share is found by its own id and binds its project itself
        # (``sharing/scopes.py``), so a recipient or a link visitor names no project. The owner's side of a share
        # is scoped and not listed here. A recipient's album and partner:
        ('GET', f'{API}/shared'),
        ('GET', f'{API}/shared/albums/{{share_id}}'),
        ('PATCH', f'{API}/shared/albums/{{share_id}}'),
        ('DELETE', f'{API}/shared/albums/{{share_id}}/membership'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos'),
        ('POST', f'{API}/shared/albums/{{share_id}}/copy'),
        ('GET', f'{API}/shared/albums/{{share_id}}/copy/{{job_id}}'),
        ('DELETE', f'{API}/shared/albums/{{share_id}}/photos'),
        ('PUT', f'{API}/shared/albums/{{share_id}}/order'),
        ('GET', f'{API}/shared/albums/{{share_id}}/activity'),
        ('POST', f'{API}/shared/albums/{{share_id}}/activity'),
        ('DELETE', f'{API}/shared/albums/{{share_id}}/activity/{{activity_id}}'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos/{{image_id}}'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos/{{image_id}}/download'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos/{{image_id}}/full'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos/{{image_id}}/preview'),
        ('GET', f'{API}/shared/albums/{{share_id}}/photos/{{image_id}}/thumbnail'),
        ('GET', f'{API}/shared/albums/{{share_id}}/videos/{{image_id}}/download'),
        ('GET', f'{API}/shared/albums/{{share_id}}/videos/{{image_id}}/file'),
        ('GET', f'{API}/shared/albums/{{share_id}}/videos/{{image_id}}/playback'),
        ('GET', f'{API}/shared/partners'),
        ('GET', f'{API}/shared/partners/{{partner_id}}'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos/{{image_id}}'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos/{{image_id}}/download'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos/{{image_id}}/full'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos/{{image_id}}/preview'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/photos/{{image_id}}/thumbnail'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/videos/{{image_id}}/download'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/videos/{{image_id}}/file'),
        ('GET', f'{API}/shared/partners/{{partner_id}}/videos/{{image_id}}/playback'),
        # a link visitor's page, photos and zip
        ('POST', f'{API}/s/open'),
        ('GET', f'{API}/s/{{link_id}}'),
        ('POST', f'{API}/s/{{link_id}}/password'),
        ('PUT', f'{API}/s/{{link_id}}/me'),
        ('GET', f'{API}/s/{{link_id}}/photos'),
        ('GET', f'{API}/s/{{link_id}}/photos/{{image_id}}'),
        ('GET', f'{API}/s/{{link_id}}/photos/{{image_id}}/download'),
        ('GET', f'{API}/s/{{link_id}}/photos/{{image_id}}/full'),
        ('GET', f'{API}/s/{{link_id}}/photos/{{image_id}}/preview'),
        ('GET', f'{API}/s/{{link_id}}/photos/{{image_id}}/thumbnail'),
        ('GET', f'{API}/s/{{link_id}}/videos/{{image_id}}/download'),
        ('GET', f'{API}/s/{{link_id}}/videos/{{image_id}}/file'),
        ('GET', f'{API}/s/{{link_id}}/videos/{{image_id}}/playback'),
        ('POST', f'{API}/s/{{link_id}}/zip'),
        ('GET', f'{API}/s/{{link_id}}/zip/{{export_id}}'),
        ('GET', f'{API}/s/{{link_id}}/zip/{{export_id}}/file'),
        # a person's own groups, people to share with and notification settings; an unsubscribe link of a mail
        ('GET', f'{API}/account/groups'),
        ('POST', f'{API}/account/groups'),
        ('PATCH', f'{API}/account/groups/{{group_id}}'),
        ('DELETE', f'{API}/account/groups/{{group_id}}'),
        ('PUT', f'{API}/account/groups/{{group_id}}/members'),
        ('GET', f'{API}/account/people'),
        ('GET', f'{API}/account/notifications'),
        ('PUT', f'{API}/account/notifications'),
        ('GET', f'{API}/notifications/unsubscribe/{{token}}'),
        ('POST', f'{API}/notifications/unsubscribe/{{token}}'),
        # the deployment-wide server settings (sign-in, email, phones, videos, exports)
        ('GET', f'{API}/admin/settings'),
        ('PATCH', f'{API}/admin/settings'),
        # the server folders an admin lets people ingest from
        ('GET', f'{API}/admin/source_roots'),
        ('PUT', f'{API}/admin/users/{{user_id}}/source_roots'),
        # people, their sessions and the audit log are deployment-wide
        ('GET', f'{API}/admin/users'),
        ('POST', f'{API}/admin/users'),
        ('GET', f'{API}/admin/users/{{user_id}}'),
        ('PATCH', f'{API}/admin/users/{{user_id}}'),
        ('POST', f'{API}/admin/users/{{user_id}}/setup_link'),
        ('DELETE', f'{API}/admin/users/{{user_id}}'),
        ('POST', f'{API}/admin/users/{{user_id}}/restore'),
        ('GET', f'{API}/admin/users/{{user_id}}/sessions'),
        ('POST', f'{API}/admin/users/{{user_id}}/sessions/revoke'),
        ('GET', f'{API}/admin/audit'),
        # one install has one maintenance state and one set of backup targets (chapter 11
        # INTERFACE section 7: "all on the global curation router, prefix /curation, no project")
        ('GET', f'{API}/maintenance'),
        ('GET', f'{API}/backup'),
        ('PATCH', f'{API}/backup/targets/{{target_id}}'),
        ('GET', f'{API}/backup/targets/{{target_id}}/runs'),
        ('GET', f'{API}/backup/targets/{{target_id}}/restore_points'),
        ('POST', f'{API}/backup/targets/{{target_id}}/run'),
        ('POST', f'{API}/backup/targets/{{target_id}}/verify'),
        ('POST', f'{API}/backup/restore'),
        ('POST', f'{API}/backup/restore/undo'),
        ('POST', f'{API}/backup/restore/discard_previous'),
    }
)


def _curation_routes() -> list[RouteContext]:
    from src.main import app

    return [r for r in api_routes(app) if r.path.startswith(f'{API}')]


def test_every_curation_route_is_scoped_or_global() -> None:
    from src.main import app  # noqa: F401 - assembling the app registers the global routes
    from src.routers.curation.projects import global_router
    from src.routers.curation.sharing import account as sharing_account, link, recipient

    global_endpoints = {r.endpoint for r in global_router.routes if isinstance(r, APIRoute)}
    # chapter 15 INTERFACE: the sharing routers outside a project are mounted on the curation prefix
    # (``mount_sharing``), so their endpoints are global ones too
    for router in (
        recipient.router,
        link.router,
        sharing_account.router,
        sharing_account.notifications_router,
        sharing_account.server_router,
    ):
        global_endpoints |= {r.endpoint for r in router_routes(router)}
    unexpected = []
    for route in _curation_routes():
        assert route.path is not None
        assert route.methods is not None
        if route.path.startswith(f'{SCOPED}/'):
            continue
        pairs = {(m, route.path) for m in route.methods}
        if route.endpoint in global_endpoints and pairs <= GLOBAL_ROUTES:
            continue
        unexpected.append(f'{sorted(route.methods)} {route.path}')
    assert unexpected == []


def test_no_route_is_hidden_from_openapi() -> None:
    hidden = [
        f'{sorted(r.methods or ())} {r.path}' for r in _curation_routes() if not r.include_in_schema
    ]
    assert hidden == []


def test_openapi_documents_only_scoped_or_global_paths() -> None:
    from _full_app import full_openapi

    paths = full_openapi()['paths']
    for path, ops in paths.items():
        if not path.startswith(f'{API}/'):
            continue
        if path.startswith(f'{SCOPED}/'):
            for method, op in ops.items():
                params = {p['name']: p for p in op.get('parameters', []) if p['in'] == 'path'}
                assert 'project' in params, f'{method.upper()} {path} lacks the project param'
                assert params['project']['required'] is True
            continue
        documented = {(m.upper(), path) for m in ops}
        assert documented <= GLOBAL_ROUTES, f'unscoped path in OpenAPI: {path}'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.core.dependencies import get_async_frame_engine
    from src.main import app
    from src.routers.curation import global_status, health

    async def _down(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {'reachable': False}

    monkeypatch.setattr(health, 'frame_engine_status', _down)
    monkeypatch.setattr(global_status, 'frame_engine_status', _down)
    monkeypatch.setattr(health, 'vlm_status', _down)
    monkeypatch.setattr(global_status, 'vlm_status', _down)

    async def _database_up() -> bool:
        return True

    monkeypatch.setattr(health, 'database_reachable', _database_up)
    monkeypatch.setattr(global_status, 'database_reachable', _database_up)

    from src.services.projects import registry as registry_mod

    async def _fresh(self: Any) -> None:
        return None

    monkeypatch.setattr(registry_mod.ProjectRegistry, 'ensure_fresh', _fresh)

    # GET /projects pages from Postgres; the listing itself is tested in test_projects_list_bounds.

    from src.core.db_session import get_db
    from src.routers.curation import projects as projects_router

    async def _empty_page(_session: Any, **_k: Any) -> tuple[list[Any], None, int]:
        return [], None, 0

    async def _no_database() -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(projects_router.projects_listing, 'fetch_page', _empty_page)
    app.dependency_overrides[get_db] = _no_database
    app.dependency_overrides[get_async_frame_engine] = lambda: (
        object()
    )  # FastAPI parses a class here as a dependency with parameters
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_async_frame_engine, None)
        app.dependency_overrides.pop(get_db, None)


def test_global_health_is_deployment_only(client: TestClient) -> None:
    body = client.get(f'{API}/health').json()
    assert set(body) == {
        'status',
        'frame_engine',
        'vlm',
        'mlflow_public_url',
        'version',
        'api_version',
    }
    assert 'project' not in body


def test_scoped_health_carries_the_bound_project(client: TestClient) -> None:
    body = client.get(f'{API}/projects/default/health').json()
    assert body['project'] == 'default'
    assert {'region_profile', 'registry'} <= set(body)


def test_unknown_or_reserved_slug_is_404_not_a_scoped_route(client: TestClient) -> None:
    for slug, error in (('combine', 'combine_not_found'), ('no-such-project', 'project_not_found')):
        response = client.get(f'{API}/projects/{slug}/health')
        assert response.status_code == 404
        # `combine` is reserved: `/projects/combine/<x>` is the combine job
        # lookup (an unknown id), never a scoped route of a project.
        assert response.json()['detail']['error'] == error


def test_unscoped_curation_path_is_404(client: TestClient) -> None:
    """No alias: the old unscoped form of a scoped route does not exist."""
    for path in ('/crops', '/classes', '/methods', '/train/runs', '/settings'):
        assert client.get(f'{API}{path}').status_code == 404, path


def test_global_routes_answer_with_nothing_bound(client: TestClient) -> None:
    """Requests start unbound (tests/conftest.py runs each in a fresh
    context, as uvicorn does); the global routes must not need a binding."""
    from src.config.project_context import try_current_project

    assert client.get(f'{API}/projects').status_code == 200
    assert client.get(f'{API}/health').status_code == 200
    from src.main import app

    events = next(r for r in api_routes(app) if r.path == f'{API}/events')
    assert 'project' not in {p.name for p in events.original_route.dependant.path_params}
    assert try_current_project() is not None  # the test's own binding is untouched


def test_request_does_not_inherit_the_test_binding() -> None:
    """A route that forgets to bind must fail in tests the way it fails
    under uvicorn: the test's autouse binding never reaches the app."""
    from fastapi import FastAPI

    from src.config.project_context import try_current_project

    app = FastAPI()

    @app.get('/probe')
    async def _probe_async() -> dict[str, bool]:
        return {'bound': (try_current_project() is not None)}

    @app.get('/probe_sync')
    def _probe_sync() -> dict[str, bool]:
        return {'bound': (try_current_project() is not None)}

    assert try_current_project() is not None
    client = TestClient(app)
    assert client.get('/probe').json() == {'bound': False}
    assert client.get('/probe_sync').json() == {'bound': False}
    with TestClient(app) as managed:
        assert managed.get('/probe').json() == {'bound': False}


def test_a_failed_project_does_not_bind(client: TestClient) -> None:
    """A ``failed`` project's index set may be half-created: 409, never a
    (writable) binding."""
    import dataclasses

    from src.config.curation_accessors import base_curation_config, base_curation_config as _base
    from src.config.projects import new_project_record, resources_for_new
    from src.services.projects import registry as registry_mod

    failed = dataclasses.replace(
        new_project_record('default', _base()),
        slug='broken',
        status='failed',
        resources=resources_for_new('broken', base_curation_config()),
    )
    registry_mod.get_project_registry()._by_slug['broken'] = failed
    response = client.get(f'{API}/projects/broken/classes')
    assert response.status_code == 409
    assert response.json()['detail']['error'] == 'project_failed'


def test_shell_and_cli_callers_use_scoped_curation_paths() -> None:
    """Re-review R4: the installer, deploy CLI, model-setup lib and the
    Makefile call only global or project-scoped curation paths."""
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    files = [
        *sorted((repo / 'scripts' / 'lib').glob('*.sh')),
        *sorted((repo / 'scripts').glob('*.sh')),
        repo / 'openprocessor',
        repo / 'setup-openprocessor.sh',
        repo / 'Makefile',
    ]
    allowed = re.compile(
        r'/curation/(projects(/|\b)|health\b|events\b|auth/status\b|vlm/(endpoints/[^/]+/probe|local)\b)'
    )
    offenders = [
        f'{path.relative_to(repo)}:{lineno}: {line.strip()}'
        for path in files
        if path.is_file()
        for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1)
        for match in re.finditer(r'/curation/[A-Za-z_]', line)
        if not allowed.match(line[match.start() :])
        and 'scripts/curation/' not in line[max(0, match.start() - 8) : match.end() + 1]
    ]
    assert offenders == []
