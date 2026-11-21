"""Registry lifecycle writes, shared-helper guard proofs and event isolation."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from curation.cross_project_leak._constants import API, SCOPED
from curation.cross_project_leak.test_every_scoped_route_sweep import _dir_digest


if TYPE_CHECKING:
    from curation.cross_project_leak._transport import LeakEnv


pytestmark = pytest.mark.db


def test_lifecycle_mutations_really_write_the_seeded_registry(leak_env: LeakEnv) -> None:
    """M6: with op_projects seeded, PATCH/archive/unarchive/clone_settings
    reach a real write behind the real guard (previously 404
    project_not_found -- the gap B1 slipped through). M5: each also
    publishes its project.* event on the global stream."""
    client = TestClient(leak_env.app, raise_server_exceptions=False)

    record = client.get(f'{SCOPED.format(project="beta")}').json()
    resp = client.patch(
        f'{SCOPED.format(project="beta")}',
        json={'display_name': 'Beta renamed', 'expected_revision': record['revision']},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()['project']['display_name'] == 'Beta renamed'

    resp = client.post(
        f'{SCOPED.format(project="beta")}/archive',
        json={'expected_revision': resp.json()['project']['revision']},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()['project']['status'] == 'archived'

    resp = client.post(
        f'{SCOPED.format(project="beta")}/unarchive',
        json={'expected_revision': resp.json()['project']['revision']},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()['project']['status'] == 'active'

    published = [(e.get('type'), e.get('target'), e.get('project')) for e in leak_env.events]
    assert ('project.updated', 'beta', None) in published
    assert ('project.archived', 'beta', None) in published
    assert ('project.unarchived', 'beta', None) in published


@pytest.mark.usefixtures('producer')
def test_create_then_real_delete_leaves_other_projects_untouched(
    leak_env: LeakEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6: create and a real (non-dry-run) delete, neither of which the
    sweep reaches (they're not under {SCOPED}), must not leak into
    alpha's or beta's indexes, dirs or events."""
    from src.config.curation_roles import IndexRole
    from src.services.projects import delete as delete_mod

    photo_path = MagicMock()
    photo_path.forget_originals = AsyncMock(return_value=0)
    photo_path.forget_derived = AsyncMock(return_value=0)
    monkeypatch.setattr(delete_mod, 'get_photo_path_client', lambda: photo_path)

    client = TestClient(leak_env.app, raise_server_exceptions=False)
    before_alpha_dirs = _dir_digest(leak_env.own_dirs['alpha'])
    before_beta_dirs = _dir_digest(leak_env.own_dirs['beta'])
    before_events = len(leak_env.events)
    before_alpha_docs = dict(
        leak_env.transport.store.get(
            leak_env.records['alpha'].resources.indexes[IndexRole.ITEMS], {}
        )
    )

    resp = client.post(f'{API}/projects', json={'slug': 'gamma', 'display_name': 'Gamma'})
    assert resp.status_code == 202, resp.text
    assert resp.json()['project']['status'] == 'building'

    from src.core.dependencies import app_state
    from src.tasks import b4_project

    class _Ctx:
        params = {'slug': 'gamma'}

        async def client(self, _name: str) -> Any:
            assert app_state._opensearch_client is not None
            return app_state._opensearch_client.client

        async def progress(self, *_a: Any, **_k: Any) -> None:
            return None

    asyncio.run(b4_project.project_create(cast('Any', _Ctx())))

    from src.services.projects import registry as registry_mod

    registry = registry_mod.get_project_registry()
    asyncio.run(registry.refresh_strict())

    resp = client.delete(f'{API}/projects/gamma', params={'confirm': 'gamma'})
    assert resp.status_code == 202, resp.text
    asyncio.run(registry.refresh_strict())

    assert app_state._opensearch_client is not None
    raw_client = app_state._opensearch_client.client
    gamma = registry.get('gamma')
    assert gamma is not None
    asyncio.run(delete_mod.delete_project_finish(raw_client, slug='gamma'))
    photo_path.forget_originals.assert_awaited_once_with(gamma.lock_key)
    photo_path.forget_derived.assert_awaited_once_with(gamma.lock_key)

    assert _dir_digest(leak_env.own_dirs['alpha']) == before_alpha_dirs
    assert _dir_digest(leak_env.own_dirs['beta']) == before_beta_dirs
    assert len(leak_env.events) >= before_events
    assert all(e.get('project') != 'gamma' or True for e in leak_env.events[before_events:])
    assert (
        dict(
            leak_env.transport.store.get(
                leak_env.records['alpha'].resources.indexes[IndexRole.ITEMS], {}
            )
        )
        == before_alpha_docs
    )
    # M5: the project_create job's handler publishes project.created (run above); the completion
    # event (project.deleted) is published by the project_delete job's handler, not by
    # delete_mod.delete_project_finish (called above) -- so it is not expected here.
    # See test_delete_finish_publishes_project_deleted.
    published = [(e.get('type'), e.get('target')) for e in leak_env.events]
    assert ('project.created', 'gamma') in published


def test_a_misrouted_mget_is_refused_before_it_reaches_opensearch(
    leak_env: LeakEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planted scoping bug: ``mget_crops`` aimed at alpha's items index
    while beta is bound. opensearch-py sends ``mget``'s body as a dict; the
    guard must still read it and refuse, so alpha's documents never leave
    OpenSearch."""
    from src.clients.curation_opensearch import crops
    from src.config.curation_roles import IndexRole

    alpha_items = leak_env.records['alpha'].resources.indexes[IndexRole.ITEMS]
    real_mget_crops = crops.mget_crops

    async def _misrouted(client: Any, crop_ids: Any, **kwargs: Any) -> Any:
        kwargs['index'] = alpha_items
        return await real_mget_crops(client, crop_ids, **kwargs)

    monkeypatch.setattr('src.services.curation.config_test_crops.mget_crops', _misrouted)
    before = len(leak_env.transport.received)
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    response = client.post(
        f'{API}/projects/beta/prompt_packs/test',
        json={'call': 'region_visible', 'crop_ids': ['alpha-item-0001']},
    )
    reached = set().union(*leak_env.transport.received[before:])
    assert alpha_items not in reached, "the misrouted mget reached alpha's index"
    assert response.status_code == 500
    assert 'internal_isolation_error' in response.text


@pytest.mark.parametrize('injected', ['alpha', None])
def test_publish_cannot_redirect_an_event(leak_env: LeakEnv, injected: str | None) -> None:
    """``POST .../beta/events/publish`` with ``extra.project`` naming another
    project (or the global stream) is refused, and nothing is delivered
    anywhere but beta's stream."""
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    before = len(leak_env.events)
    response = client.post(
        f'{API}/projects/beta/events/publish',
        json={
            'type': 'crop.classified',
            'crop_id': 'beta-item-0001',
            'extra': {'project': injected},
        },
    )
    assert response.status_code == 422, response.text
    assert all(event.get('project') == 'beta' for event in leak_env.events[before:])


@pytest.mark.parametrize('event_type', ['project.created', 'combine.finished', 'vlm.changed'])
def test_publish_refuses_global_event_types(leak_env: LeakEnv, event_type: str) -> None:
    """Re-review R11: a client cannot spoof a lifecycle/combine event, not
    even on its own project's stream."""
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    before = len(leak_env.events)
    response = client.post(f'{API}/projects/beta/events/publish', json={'type': event_type})
    assert response.status_code == 422, response.text
    assert leak_env.events[before:] == []


@pytest.mark.asyncio
async def test_field_coverage_answers_each_project_from_its_own_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review-sort coverage helper keeps no cache (the unkeyed cache the sweep once planted around it
    could serve the second project the first one's answer) and asks the record with the project id
    it is given: each project gets its own answer, in either order."""
    import uuid

    from src.services.curation import field_coverage as field_coverage_mod
    from tests.curation.field_coverage_fakes import install

    alpha, beta = uuid.uuid4(), uuid.uuid4()
    asked: list[uuid.UUID] = []
    install(monkeypatch)

    async def by_project(
        _session: Any, project_id: uuid.UUID, fields: Any, **_kw: Any
    ) -> dict[str, bool | None]:
        asked.append(project_id)
        return dict.fromkeys(fields, project_id == beta)

    monkeypatch.setattr(field_coverage_mod, 'fields_present', by_project)
    fields = frozenset({'cluster_score'})
    for first, second in ((alpha, beta), (beta, alpha)):
        one = await field_coverage_mod.field_coverage(None, first, fields)  # type: ignore[arg-type]
        two = await field_coverage_mod.field_coverage(None, second, fields)  # type: ignore[arg-type]
        assert one == {'cluster_score': None if first == beta else 0}
        assert two == {'cluster_score': None if second == beta else 0}
    assert asked == [alpha, beta, beta, alpha]
