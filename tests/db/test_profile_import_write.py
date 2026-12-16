"""The upgrade's write of the 0.7.0 region profile, item text and prompt packs into real projects (plan 25 card E9a; needs
PostgreSQL 18, pending the wave run).

Four projects stand for what a 0.7.0 install held: one that never activated anything, one with its own active profile
(no item text keys) and its own active pack, one whose pack axis was switched off, and one whose profile axis was
switched off. The test reads each project, writes, and reads again: the activations, the documents and their bodies are
what the rules say, a second run writes nothing, and the snapshot a worker loads names the imported profile with no
environment value set (the activation is the whole of it)."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest
from _site_plan import bulk_projects, connect

from src.db.engine import run_with_engine
from src.db.repos import config as config_repo, config_activations
from src.db.session import async_session_factory, project_tx
from src.services.config_store.snapshot_load import load_snapshot
from src.services.detection.profile_registry import region_profile_from_dict
from src.services.settings_import import profile_documents as pd, project_documents as pjd


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROOT = Path(__file__).resolve().parents[2]
VALUES = {
    'OP_REGION_PROFILE_PATH': str(ROOT / 'examples' / 'region_profiles' / 'license_plate.json'),
    'OP_ITEM_TEXT_ENABLED': 'false',
    'OP_ITEM_TEXT_MIN_CONFIDENCE': '0.8',
    'OP_PROMPT_PACK_PATH': str(ROOT / 'data' / 'prompt_pack.example.json'),
    'OP_PROMPT_PACK_PATHS': str(ROOT / 'examples' / 'prompt_packs' / 'vehicle_wheel.json'),
}
OWN_PROFILE = {'detector_model': 'own_detector', 'text_reader': 'none'}
OWN_PACK = {'prompt': 'my own pack'}
PROFILE_AXIS = 'detection_profile'
PACK_AXIS = 'prompt_pack'


def _run(coro: Any) -> Any:
    return asyncio.run(run_with_engine(coro, 'op-test-profile-import', one_shot=True))


async def _seed(project: uuid.UUID, kind: str, axis: str, name: str, body: dict[str, Any]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        doc = await config_repo.save_config(
            session, project_id=project, kind=kind, name=name, body=body, expected_revision=None,
            by='test',
        )  # fmt: skip
        await config_repo.activate(
            session, project_id=project, axis=axis, config_id=doc.id, revision=doc.revision,
            expected_active=None, by='test',
        )  # fmt: skip


async def _switch_off(project: uuid.UUID, kind: str, axis: str) -> None:
    await _seed(
        project,
        kind,
        axis,
        'tmp_before_off',
        {'prompt': 'x'} if kind == 'prompt_pack' else OWN_PROFILE,
    )
    async with async_session_factory()() as session, project_tx(session, project):
        await config_repo.activate(
            session, project_id=project, axis=axis, config_id=None, revision=None,
            expected_active={'name': 'tmp_before_off', 'revision': 1}, by='test',
        )  # fmt: skip


async def _state(project: uuid.UUID) -> dict[str, Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        refs = await config_activations.get_activations(session, project)
        docs = await config_repo.list_configs(session, project_id=project)
    return {
        'active': {a: (r.state, r.name, r.revision) for a, r in refs.items()},
        'docs': {(d.kind, d.name): (d.current_revision, d.body) for d in docs},
    }


@pytest.fixture
def world(pg: Any) -> Any:
    tag = f'pi{uuid.uuid4().hex[:6]}'
    with connect(pg) as conn:
        projects = bulk_projects(conn, 4, tag)
    _never, own, pack_off, profile_off = projects
    _run(_seed(own, 'region_profile', PROFILE_AXIS, 'mine', OWN_PROFILE))
    _run(_seed(own, 'prompt_pack', PACK_AXIS, 'mine_pack', OWN_PACK))
    _run(_switch_off(pack_off, 'prompt_pack', PACK_AXIS))
    _run(_switch_off(profile_off, 'region_profile', PROFILE_AXIS))
    return projects


def _import(projects: list[uuid.UUID]) -> bool:
    documents = pd.documents_of(VALUES)
    plans, problems = pjd.plan_projects(projects, documents)
    assert problems == []
    return pjd.write_plans(plans)


def test_each_project_takes_what_the_rules_say_and_a_rerun_writes_nothing(world: Any) -> None:
    never, own, pack_off, profile_off = world
    documents = pd.documents_of(VALUES)
    imported = documents.profile
    assert imported is not None
    name = documents.profile_name
    assert name == 'license_plate'
    before = {p: _run(_state(p)) for p in world}

    assert _import(world) is True
    after = {p: _run(_state(p)) for p in world}

    # never activated: the profile document is activated at revision 1, and the default pack too
    assert after[never]['active'][PROFILE_AXIS] == ('active', name, 1)
    assert after[never]['docs'][('region_profile', name)] == (1, imported)
    assert after[never]['active'][PACK_AXIS] == ('active', 'warehouse_pallet_v1', 1)
    assert ('prompt_pack', 'vehicle_wheel') in after[never]['docs']
    assert after[never]['docs'][('prompt_pack', 'vehicle_wheel')][0] == 1

    # own profile and pack: still active under their own names; the profile gained the item text values in
    # a new revision and nothing else; the pack axis was not touched but the pack documents exist
    assert after[own]['active'][PROFILE_AXIS] == ('active', 'mine', 2)
    revision, body = after[own]['docs'][('region_profile', 'mine')]
    assert revision == 2
    assert body == {**OWN_PROFILE, 'item_text_enabled': False, 'item_text_min_confidence': 0.8}
    assert after[own]['active'][PACK_AXIS] == before[own]['active'][PACK_AXIS]
    assert ('region_profile', name) not in after[own]['docs']
    assert ('prompt_pack', 'warehouse_pallet_v1') in after[own]['docs']

    # pack axis off: 0.7.0 read it like never activated, so the default pack is active now
    assert after[pack_off]['active'][PACK_AXIS] == ('active', 'warehouse_pallet_v1', 1)
    assert after[pack_off]['active'][PROFILE_AXIS] == ('active', name, 1)

    # profile axis off: left off; the pack still arrives
    assert after[profile_off]['active'][PROFILE_AXIS] == before[profile_off]['active'][PROFILE_AXIS]
    assert ('region_profile', name) not in after[profile_off]['docs']
    assert after[profile_off]['active'][PACK_AXIS] == ('active', 'warehouse_pallet_v1', 1)

    assert _import(world) is False
    assert {p: _run(_state(p)) for p in world} == after


def test_the_worker_snapshot_of_an_imported_project_carries_the_profile_with_no_environment(
    world: Any,
) -> None:
    never, own, _pack_off, _profile_off = world
    _import(world)
    for project, name in ((never, 'license_plate'), (own, 'mine')):
        snapshot = _run(load_snapshot(project))
        assert isinstance(snapshot.active_profile, tuple)
        assert snapshot.active_profile[0] == name
        pinned = snapshot.active_profile_body
        assert pinned is not None
        profile = region_profile_from_dict({**pinned.body, 'name': name}, source=name)
        assert (profile.item_text_enabled, profile.item_text_min_confidence) == (False, 0.8)
    assert _run(load_snapshot(never)).active_pack is not None


def test_a_document_of_the_chosen_name_with_other_values_is_not_overwritten(world: Any) -> None:
    never = world[0]

    async def hold() -> None:
        async with async_session_factory()() as session, project_tx(session, never):
            await config_repo.save_config(
                session, project_id=never, kind='region_profile', name='license_plate',
                body=OWN_PROFILE, expected_revision=None, by='test',
            )  # fmt: skip

    _run(hold())
    assert _import(world) is True
    state = _run(_state(never))
    assert state['docs'][('region_profile', 'license_plate')] == (1, OWN_PROFILE)
    assert state['active'][PROFILE_AXIS] == ('active', 'deployment-default', 1)
